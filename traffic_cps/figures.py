"""Publication-style diagnostic plots without fitting mechanistic surrogate models."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .bellman import BellmanSwitch,ReducedConfig
from .core import CTMIntersection, TrafficConfig,Phase


def make_figures(df,training, outdir, cfg, agent=None, run_bellman=True):
    out=Path(outdir)
    out.mkdir(parents=True,exist_ok=True)
    by=df.groupby('policy')['total_vehicle_seconds']
    names=list(by.mean().sort_values().index)
    means=np.array([by.get_group(n).mean() for n in names]); stds=np.array([by.get_group(n).std() for n in names]);
    fig,ax=plt.subplots(figsize=(7,4))
    ax.bar(names, means, yerr=stds, capsize=4)
    ax.set_ylabel('Total vehicle-seconds (lower is better)')
    ax.set_title('Held-out demand scenarios, same random seeds')
    ax.grid(axis='y',alpha=.25)
    fig.tight_layout();fig.savefig(out/'01_policy_comparison.png',dpi=180);plt.close(fig)
    if training:
        fig,ax=plt.subplots(figsize=(7,4))
        ys=np.asarray([x['reward'] for x in training])
        ax.plot(np.arange(1,len(ys)+1),ys,alpha=.35,label='Episode return')
        if len(ys)>=8:
            kernel=np.ones(8)/8
            ax.plot(np.arange(8,len(ys)+1),np.convolve(ys,kernel,mode='valid'),label='8-episode rolling mean')
        ax.set(xlabel='Training episode',ylabel='Cumulative reward',title='Masked double-DQN training')
        ax.legend();ax.grid(alpha=.25)
        fig.tight_layout();fig.savefig(out/'02_dqn_learning_curve.png',dpi=180);plt.close(fig)
    if run_bellman:
        bell=BellmanSwitch(ReducedConfig(),horizon=11)
        qgrid=np.arange(0,19,2)
        deltas=np.empty((len(qgrid),len(qgrid)))
        for i,qb in enumerate(qgrid):
            for j,qa in enumerate(qgrid):
                deltas[i,j]=bell.delta(float(qa),float(qb),phase=0,age=8)
        fig,ax=plt.subplots(figsize=(6.5,5))
        im=ax.imshow(deltas,origin='lower',extent=[qgrid[0]-1,qgrid[-1]+1,qgrid[0]-1,qgrid[-1]+1],aspect='auto',cmap='coolwarm')
        ax.contour(qgrid,qgrid,deltas,levels=[0],colors='black',linewidths=1.5)
        ax.set(xlabel='Queue A [vehicles], A is green',ylabel='Queue B [vehicles], B is red',title='Reduced finite-horizon Bellman action difference')
        cb=fig.colorbar(im,ax=ax);cb.set_label('Q(switch) − Q(keep) [vehicle-seconds]')
        fig.tight_layout();fig.savefig(out/'03_bellman_switching_map.png',dpi=180);plt.close(fig)
        import pandas as pd
        pd.DataFrame(deltas,index=qgrid,columns=qgrid).to_csv(out/'03_bellman_delta.csv',index_label='queue_B')
        if agent is not None:
            # Projection, not exact state aggregation. Two spatial realizations
            # with equal number of vehicles, distributed near stop line vs upstream.
            qa_grid=np.arange(0,17,4)
            qb_grid=np.arange(0,17,4)
            fields=[]
            for loc in ('downstream','upstream'):
                actions=np.empty((len(qb_grid),len(qa_grid)))
                for i,qb in enumerate(qb_grid):
                    for j,qa in enumerate(qa_grid):
                        env=CTMIntersection(cfg)
                        env.reset(seed=0,demand=[.22,.25],profile='constant')
                        n=cfg.n_cells
                        slots=(list(range(n-1,-1,-1)) if loc=='downstream'
                               else list(range(n)))
                        for approach,Q in enumerate((qa,qb)):
                            # Fill physically valid cells up to jam density.
                            # The two cases have the same vehicle counts,
                            # different spatial positions, and no jam violations.
                            remaining=float(Q)
                            for cell in slots:
                                placed=min(remaining,cfg.jam_density*cfg.dx)
                                env.density[approach,cell]=placed/cfg.dx
                                remaining-=placed
                                if remaining<=1e-12: break
                            if remaining>1e-8:
                                raise ValueError('Too many vehicles for road cells')
                        env.signal.phase=Phase.A_GREEN
                        env.signal.elapsed=16
                        actions[i,j]=agent.act(env)
                fields.append(actions)
            fig,axes=plt.subplots(1,2,figsize=(8.5,4),sharex=True,sharey=True)
            for ax,field,title in zip(axes,fields,['Vehicles near stop line','Vehicles far upstream']):
                ax.imshow(field,origin='lower',vmin=0,vmax=1,cmap='coolwarm',extent=[-2,18,-2,18],interpolation='nearest')
                ax.set(title=title,xlabel='Total vehicles on road A')
                ax.set_xticks(qa_grid);ax.set_yticks(qb_grid)
            axes[0].set_ylabel('Total vehicles on road B')
            fig.suptitle('DQN policy projections: same aggregate counts, different positions')
            fig.tight_layout();fig.savefig(out/'04_rl_spatial_projection.png',dpi=180);plt.close(fig)
            np.savez(out/'04_rl_spatial_projection.npz',upstream=fields[1],downstream=fields[0],qa=qa_grid,qb=qb_grid)
    return out
