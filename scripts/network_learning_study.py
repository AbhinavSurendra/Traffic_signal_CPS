"""Bounded 2x2 information/reward experiment, learning J1 with fixed J2.

Run: python -m scripts.network_learning_study --output DIR --seed 513
Repeat for 514,515 on the designated machine. Smoke: --episodes 2.
Uses paired generated training episodes and held-out test streams, fixed
physical clock and same QNet capacity. No older checkpoints overwritten.
"""
import argparse
import copy
import csv
import hashlib
import json
import platform
import random
from collections import deque
from pathlib import Path
import numpy as np
import torch
from torch import nn
from traffic_cps.network import Corridor
from traffic_cps.network_learning import observation, step_cost
from traffic_cps.policies import FixedTime
from traffic_cps.rl import QNet, load_dqn
from traffic_cps.arrival_rule import ArrivalCurveRule

FIXED = FixedTime(24)
REGIMES = (.08,.16,.23)
GAMMA = .995
FACTORS = (("local","local"),("both","local"),("local","global"),("both","global"))
ROOT = Path(__file__).resolve().parents[1]


def frozen_policy(path):
    archive = ROOT / "outputs/investigation/network_theory/remote_verification/audit_summary.json"
    reference = json.loads(archive.read_text())["checkpoints"]
    relative = str(path.resolve().relative_to(ROOT))
    expected = next((item for item in reference.values() if item["path"] == relative), None)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected is None or actual != expected["sha256"]:
        raise ValueError(f"Unverified frozen checkpoint: {relative}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    # The archived original predates the config flag; the hash pins its adapter.
    observe_rates = expected["kind"] == "reward"
    if saved["config"].get("observe_rates", observe_rates) != observe_rates:
        raise ValueError(f"Unexpected observation adapter: {relative}")
    return load_dqn(path, Corridor().cfg), observe_rates


def weights_hash(net):
    return hashlib.sha256(b"".join(weights.detach().numpy().tobytes()
                                  for weights in net.parameters())).hexdigest()


def scenario(seed,index,horizon,test=False):
    # Separate random stream from epsilon and weight initialization.
    rng = np.random.default_rng([seed,index,20261207,int(test)])
    rate = REGIMES[index%len(REGIMES)]
    rates = np.full(3,rate)
    offset = int(rng.integers(0,58))
    arrivals = rng.poisson(rates,size=(horizon,3)).astype(float)
    return rates,offset,arrivals


def greedy(net,obs,mask):
    with torch.no_grad():
        q=net(torch.as_tensor(obs,dtype=torch.float32)).numpy()
    return int(np.argmax(np.where(mask,q,-np.inf)))


def learn(seed,mode,objective,episodes,horizon):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dim=len(observation(Corridor(),mode=mode))
    net=QNet(dim); target=copy.deepcopy(net)
    opt=torch.optim.Adam(net.parameters(),lr=7e-4)
    buf=deque(maxlen=40000); logs=[]; clock=0
    updates = 0
    for epi in range(episodes):
        rates,offset,arrivals=scenario(seed,epi,horizon)
        env=Corridor(rates=rates,offset=offset)
        s=observation(env,mode=mode)
        score=0.;local=0.
        for a_mass in arrivals:
            legal=env.signals[0].legal_actions()
            eps=.05+.95*max(0.,1.-clock/max(1,episodes*horizon*.7))
            action=int(random.choice(np.flatnonzero(legal))) if random.random()<eps else greedy(net,s,legal)
            info=env.step([action,FIXED.act(env.view(1))],a_mass)
            sp=observation(env,mode=mode)
            r=-step_cost(info,0,objective,env.cfg.dt)/50.
            # Continuing task: bootstrap across administrative time limits.
            buf.append((s,action,r,sp,env.signals[0].legal_actions().copy()))
            s=sp; score+=r; local+=step_cost(info,0,"local",env.cfg.dt);clock+=1
            if len(buf)>=700 and clock%4==0:
                batch=random.sample(buf,64)
                st=torch.as_tensor(np.asarray([b[0] for b in batch]),dtype=torch.float32)
                ac=torch.as_tensor([b[1] for b in batch],dtype=torch.long)
                rw=torch.as_tensor([b[2] for b in batch],dtype=torch.float32)
                ns=torch.as_tensor(np.asarray([b[3] for b in batch]),dtype=torch.float32)
                mask=torch.as_tensor(np.asarray([b[4] for b in batch]),dtype=torch.bool)
                with torch.no_grad():
                    na=net(ns).masked_fill(~mask,-1e9).argmax(1,keepdim=True)
                    y=rw+GAMMA*target(ns).gather(1,na).squeeze(1)
                loss=nn.functional.smooth_l1_loss(net(st).gather(1,ac[:,None]).squeeze(1),y)
                opt.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
                updates += 1
            if clock%500==0:target.load_state_dict(net.state_dict())
        logs.append(dict(episode=epi,rate=rates[0],offset=offset,reward=score,
                         local_cost=local,network_cost=env.cost,epsilon=eps,updates=updates,
                         arrival_sha256=hashlib.sha256(arrivals.tobytes()).hexdigest()))
    return net.eval(),logs


def evaluate(policy,name,seed,mode=None,horizon=600,observe_rates=True):
    rows=[]
    # 12 held-out streams per regime, shared across all model seeds and methods.
    for i in range(36):
        rates,offset,arrivals=scenario(7101,i,horizon,test=True)
        env=Corridor(rates=rates,offset=offset)
        local=0.;exits=0.;blocked=0
        clearance = 0
        max_mass_error = 0.
        for a_mass in arrivals:
            action=(greedy(policy,observation(env,mode=mode),env.signals[0].legal_actions())
                    if mode is not None else policy.act(env.view(0, observe_rates=observe_rates)))
            info=env.step([action,FIXED.act(env.view(1))],a_mass)
            local+=step_cost(info,0,"local");exits+=info["sink"].sum();blocked+=int(info["blocked"])
            clearance += int(info["served"][0] < 0)
            max_mass_error = max(max_mass_error, abs(info["residual"]))
        rows.append(dict(policy=name,training_seed=seed,case=i,rate=rates[0],offset=offset,
                         arrival_sha256=hashlib.sha256(arrivals.tobytes()).hexdigest(),
                         network_cost=env.cost,local_cost=local,exits=exits,blocked=blocked,
                         residual=env.mass,clearance=clearance,max_mass_error=max_mass_error))
    return rows


def write_csv(path,rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=513)
    p.add_argument("--episodes",type=int,default=180)
    p.add_argument("--horizon",type=int,default=300)
    p.add_argument("--timing-supply",action="store_true",help="optional follow-up global reward ablations")
    p.add_argument("--frozen",type=Path,nargs="*",default=[],help="explicit old checkpoint paths")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    frozen = [(path, *frozen_policy(path)) for path in args.frozen]
    factors=(("timing","global"),("supply","global")) if args.timing_supply else FACTORS
    results=[]
    trained = {}
    for mode,obj in factors:
        name=f"{mode}_{obj}"
        torch.manual_seed(args.seed)
        initial_hash = weights_hash(QNet(len(observation(Corridor(), mode=mode))))
        net,logs=learn(args.seed,mode,obj,args.episodes,args.horizon)
        torch.save(dict(state_dict=net.state_dict(),obs_dim=len(observation(Corridor(),mode=mode)),
                        observation_mode=mode,objective=obj,seed=args.seed,
                        episodes=args.episodes,horizon=args.horizon),args.output/f"{name}.pt")
        write_csv(args.output/f"{name}_training.csv",logs)
        trained[name] = dict(initial_weights_sha256=initial_hash, final_weights_sha256=weights_hash(net),
                             updates=logs[-1]["updates"],
                             file_sha256=hashlib.sha256((args.output/f"{name}.pt").read_bytes()).hexdigest())
        results.extend(evaluate(net,name,args.seed,mode))
    results.extend(evaluate(FIXED,"fixed_j1",-1))
    results.extend(evaluate(ArrivalCurveRule(),"adb_j1",-1))
    for path, policy, observe_rates in frozen:
        results.extend(evaluate(policy,"frozen_"+path.stem,-1,observe_rates=observe_rates))
    write_csv(args.output/"evaluation.csv",results)
    (args.output/"run.json").write_text(json.dumps(dict(seed=args.seed,episodes=args.episodes,
        horizon=args.horizon,test_horizon=600,test_cases=36,factors=factors,gamma=GAMMA,
        fixed_j2_green=24,bootstrap_truncation=True,trained=trained,
        python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
        frozen={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in args.frozen}),indent=2)+"\n")


if __name__=="__main__":main()
