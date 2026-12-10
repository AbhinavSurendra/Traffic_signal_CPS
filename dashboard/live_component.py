"""Flicker-free live mode.

The browser draws on a <canvas> and asks a tiny local HTTP endpoint (started inside the Streamlit
process) for the next second of simulation. The policy still decides every step in Python, but
Streamlit is never asked to re-render, so nothing flashes.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from sim_view import PHASE_LABEL, POLICY_NAMES, LiveSession, frame_traces, head_colors

MAX_T = 1200
_SESSIONS: dict[str, tuple[LiveSession, threading.Lock]] = {}
_GUARD = threading.Lock()


def _payload(live: LiveSession, new: list[dict]):
    row = live.rows[-1]
    tr = frame_traces(row)
    ca, cb = head_colors(row["phase"])
    return dict(
        t=row["t"], phase=row["phase"], phase_label=PHASE_LABEL[row["phase"]], elapsed=row["elapsed"],
        queue=[float(x) for x in row["queue"]], in_system=float(row["in_system"]), vs=float(row["vs"]),
        exited=float(row["dep"].sum()), arrived=float(row["arr"].sum()),
        veh=[[[float(v) for v in t["x"]], [float(v) for v in t["y"]]] for t in tr[:4]],
        lights=[ca, cb], decisions=new, done=row["t"] >= MAX_T, policy=live.policy_name)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep the Streamlit console quiet
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj, default=float).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            sid, policy = q["sid"], q.get("policy", POLICY_NAMES[0])
            da, db = float(q.get("da", 0.25)), float(q.get("db", 0.2))
            if policy not in POLICY_NAMES:
                return self._send({"error": "unknown policy"}, 400)
            if u.path == "/reset":
                live = LiveSession(policy, int(q.get("seed", 2101)), (da, db))
                with _GUARD:
                    if len(_SESSIONS) > 40:
                        _SESSIONS.pop(next(iter(_SESSIONS)))
                    _SESSIONS[sid] = (live, threading.Lock())
                return self._send(_payload(live, []))
            if u.path == "/step":
                with _GUARD:
                    entry = _SESSIONS.get(sid)
                if entry is None:
                    return self._send({"error": "no session"}, 404)
                live, lock = entry
                with lock:
                    live.set_policy(policy)
                    live.set_demand(da, db)
                    new = []
                    for _ in range(max(1, min(int(q.get("n", 1)), 30))):
                        if live.env.t >= MAX_T:
                            break
                        live.step(q.get("override", "none"))
                        new.append(live.log[-1])
                    return self._send(_payload(live, new))
            self._send({"error": "not found"}, 404)
        except Exception as e:  # surface problems in the page instead of a silent hang
            self._send({"error": f"{type(e).__name__}: {e}"}, 500)


_SERVER: ThreadingHTTPServer | None = None


def ensure_server() -> int:
    """Start (once per Streamlit process) the local step endpoint and return its port."""
    global _SERVER
    with _GUARD:
        if _SERVER is None:
            _SERVER = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            threading.Thread(target=_SERVER.serve_forever, daemon=True).start()
        return _SERVER.server_address[1]


def page_html(port: int, default_policy: str | None = None, autostart: bool = False) -> str:
    opts = "".join(f'<option value="{p}">{p}</option>' for p in POLICY_NAMES)
    return (_HTML.replace("__API__", f"http://127.0.0.1:{port}").replace("__OPTIONS__", opts)
            .replace("__AUTO__", "true" if autostart else "false"))


_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box} body{margin:0;font:13px system-ui,sans-serif;color:#222;background:#fff}
#wrap{display:flex;gap:12px;padding:6px} #left{flex:0 0 640px} #right{flex:1;min-width:300px}
canvas{display:block;border-radius:6px} .row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:6px}
label{display:flex;flex-direction:column;font-size:11px;color:#555;gap:2px} select,input{font:13px system-ui;padding:3px}
button{font:13px system-ui;padding:6px 10px;border:1px solid #bbb;background:#f6f6f6;border-radius:5px;cursor:pointer}
button:hover{background:#eee} button.primary{background:#2c7be5;color:#fff;border-color:#2c7be5}
.card{border:1px solid #ddd;border-radius:6px;padding:8px;margin-bottom:8px}
.big{font-size:22px;font-weight:600} .muted{color:#666;font-size:12px} table{border-collapse:collapse;width:100%;font-size:11px}
td,th{padding:2px 4px;border-bottom:1px solid #eee;text-align:left} .sw{color:#c0392b;font-weight:600}
#err{color:#c0392b;font-size:12px;min-height:16px}
</style></head><body><div id="wrap"><div id="left">
<div class="row">
 <label>Policy making the decisions<select id="policy">__OPTIONS__</select></label>
 <label>Ticks / second<select id="speed"><option>1</option><option>2</option><option selected>4</option><option>8</option><option>16</option></select></label>
 <label>Seed<input id="seed" type="number" value="2101" style="width:70px"></label>
 <label>Override<select id="override"><option>none</option><option>force switch</option><option>force keep</option></select></label>
</div>
<div class="row">
 <label>Arrival rate A: <b id="dav">0.25</b> veh/s<input id="da" type="range" min="0.02" max="0.56" step="0.01" value="0.25"></label>
 <label>Arrival rate B: <b id="dbv">0.20</b> veh/s<input id="db" type="range" min="0.02" max="0.56" step="0.01" value="0.20"></label>
</div>
<div class="row"><button id="go" class="primary">▶ Start</button><button id="step">⏭ Step 1 s</button><button id="ten">⏩ +10 s</button><button id="reset">↺ Reset</button><span id="err"></span></div>
<canvas id="cv" width="640" height="640"></canvas></div>
<div id="right">
 <div class="card"><div class="muted">Last decision</div><div class="big" id="act">–</div>
  <div id="meta" class="muted"></div><div id="why" class="muted" style="margin-top:4px"></div></div>
 <div class="card"><div class="row" style="margin:0"><div><div class="muted">Q(keep)</div><div class="big" id="qk">–</div></div>
  <div><div class="muted">Q(switch)</div><div class="big" id="qs">–</div></div><div><div class="muted">Q(switch) − Q(keep)</div><div class="big" id="qd">–</div></div></div></div>
 <div class="card"><canvas id="ch" width="360" height="170"></canvas></div>
 <div class="card" style="max-height:230px;overflow:auto"><table><thead><tr><th>t</th><th>phase</th><th>legal</th><th>action</th><th>by</th></tr></thead><tbody id="log"></tbody></table></div>
</div></div>
<script>
const API="__API__", AUTO=__AUTO__;
const $=id=>document.getElementById(id);
let sid=Math.random().toString(36).slice(2), running=false, hist=[], rows=[], last=null;
const L=262, HI=45, SPAN=L+HI;
function qs(extra){return new URLSearchParams(Object.assign({sid,policy:$('policy').value,da:$('da').value,db:$('db').value,override:$('override').value,seed:$('seed').value},extra||{})).toString();}
async function call(path,extra){const r=await fetch(API+path+'?'+qs(extra));const j=await r.json();if(j.error)throw new Error(j.error);return j;}
function err(e){$('err').textContent=e?String(e):'';}
function btn(){$('go').textContent=running?'⏸ Pause':'▶ Start';}
async function reset(){running=false;btn();hist=[];rows=[];try{err();render(await call('/reset'));}catch(e){err(e);}}
async function stepN(n){render(await call('/step',{n}));}
async function loop(){
  while(running){const t0=performance.now();
    try{await stepN(1);}catch(e){err(e);running=false;break;}
    if(last&&last.done){running=false;break;}
    const wait=Math.max(0,1000/Number($('speed').value)-(performance.now()-t0));await new Promise(r=>setTimeout(r,wait));}
  btn();}
$('go').onclick=()=>{running=!running;btn();if(running)loop();};
$('step').onclick=async()=>{running=false;btn();try{await stepN(1);}catch(e){err(e);}};
$('ten').onclick=async()=>{running=false;btn();try{await stepN(10);}catch(e){err(e);}};
$('reset').onclick=reset; $('seed').onchange=reset;
$('da').oninput=()=>$('dav').textContent=(+$('da').value).toFixed(2); $('db').oninput=()=>$('dbv').textContent=(+$('db').value).toFixed(2);
function draw(s){
  const c=$('cv'),g=c.getContext('2d'),W=c.width,sx=x=>(x+L)/SPAN*W,sy=y=>(HI-y)/SPAN*W,k=W/SPAN;
  g.fillStyle='#e9ecef';g.fillRect(0,0,W,W);
  const R=(x0,y0,x1,y1,col)=>{g.fillStyle=col;g.fillRect(sx(x0),sy(y1),(x1-x0)*k,(y1-y0)*k);};
  R(-L,-7,40,7,'#3a3a3a');R(-7,-L,7,40,'#3a3a3a');R(-7,-7,7,7,'#4a4a4a');
  g.strokeStyle='#fff';g.lineWidth=3;
  g.beginPath();g.moveTo(sx(-8),sy(-7));g.lineTo(sx(-8),sy(0));g.moveTo(sx(0),sy(-8));g.lineTo(sx(7),sy(-8));g.stroke();
  const sq=(x,y,col,open)=>{const h=3.6*k;if(open){g.strokeStyle=col;g.lineWidth=2;g.strokeRect(sx(x)-h,sy(y)-h,2*h,2*h);}else{g.fillStyle=col;g.fillRect(sx(x)-h,sy(y)-h,2*h,2*h);}};
  const cols=['#1f77b4','#ff7f0e','#1f77b4','#ff7f0e'];
  s.veh.forEach((v,i)=>{for(let j=0;j<v[0].length;j++)sq(v[0][j],v[1][j],cols[i],i>=2);});
  const lamp=(x,y,col)=>{g.beginPath();g.arc(sx(x),sy(y),10,0,6.283);g.fillStyle=col;g.fill();g.strokeStyle='#fff';g.lineWidth=2;g.stroke();};
  lamp(-12,6,s.lights[0]);lamp(12,-12,s.lights[1]);
  g.fillStyle='rgba(255,255,255,0.8)';g.fillRect(8,W-78,300,70);g.fillStyle='#222';g.font='13px system-ui';
  g.fillText(`t = ${s.t} s · ${s.phase_label} (${s.elapsed} s)`,14,W-58);
  g.fillText(`queue A ${s.queue[0].toFixed(1)} · B ${s.queue[1].toFixed(1)} · in system ${s.in_system.toFixed(1)} veh`,14,W-40);
  g.fillText(`cost so far ${s.vs.toFixed(0)} veh·s · exited ${s.exited.toFixed(0)}`,14,W-22);
  g.font='11px system-ui';g.fillStyle='#1f77b4';g.fillText('A →',sx(-L+10),sy(-3)-12);g.fillStyle='#ff7f0e';g.fillText('B ↑',sx(3)+10,sy(-L+14));
}
function chart(){
  const c=$('ch'),g=c.getContext('2d'),W=c.width,H=c.height;g.clearRect(0,0,W,H);
  const h=hist.slice(-90);if(h.length<2){g.fillStyle='#888';g.fillText('Q-values appear once the policy has acted',10,20);return;}
  const hasQ=h[0].q_keep!==null;const key=hasQ?['q_keep','q_switch']:null;
  if(!hasQ){g.fillStyle='#888';g.fillText('Baseline policy: no Q-values (see "why" above)',10,20);return;}
  const all=h.flatMap(d=>[d.q_keep,d.q_switch]);let lo=Math.min(...all),hi=Math.max(...all);if(hi-lo<1e-6){hi+=1;lo-=1;}
  const x=i=>30+(W-40)*i/(h.length-1),y=v=>H-18-(H-34)*(v-lo)/(hi-lo);
  g.strokeStyle='#ddd';g.beginPath();g.moveTo(30,6);g.lineTo(30,H-18);g.lineTo(W-6,H-18);g.stroke();
  g.fillStyle='#666';g.font='10px system-ui';g.fillText(hi.toFixed(1),0,12);g.fillText(lo.toFixed(1),0,H-14);g.fillText('t = '+h[0].t+' … '+h[h.length-1].t+' s',W/2-40,H-4);
  h.forEach((d,i)=>{if(d.action==='SWITCH'){g.strokeStyle='rgba(192,57,43,.35)';g.beginPath();g.moveTo(x(i),6);g.lineTo(x(i),H-18);g.stroke();}});
  [['q_keep','#2c7be5'],['q_switch','#e67e22']].forEach(([k,col])=>{g.strokeStyle=col;g.lineWidth=2;g.beginPath();h.forEach((d,i)=>{i?g.lineTo(x(i),y(d[k])):g.moveTo(x(i),y(d[k]));});g.stroke();});
  g.fillStyle='#2c7be5';g.fillText('Q(keep)',40,12);g.fillStyle='#e67e22';g.fillText('Q(switch)',90,12);
}
function render(s){
  last=s;draw(s);
  s.decisions.forEach(d=>{hist.push(d);rows.push(d);});
  const d=hist[hist.length-1];
  if(d){$('act').textContent=d.action;$('act').style.color=d.action==='SWITCH'?'#c0392b':'#222';
    $('meta').textContent=`t=${d.t} s · ${d.phase} (clock ${d.clock} s) · legal: ${d.legal} · by ${d.by}`;$('why').textContent=d.why;
    const q=d.q_keep!==null;$('qk').textContent=q?d.q_keep.toFixed(2):'–';$('qs').textContent=q?d.q_switch.toFixed(2):'–';$('qd').textContent=q?(d.q_switch-d.q_keep).toFixed(2):'–';}
  else{$('act').textContent='–';$('meta').textContent='';$('why').textContent='Press Start or Step to let the policy act.';}
  $('log').innerHTML=rows.slice(-40).reverse().map(r=>`<tr><td>${r.t}</td><td>${r.phase}</td><td>${r.legal}</td><td class="${r.action==='SWITCH'?'sw':''}">${r.action}</td><td>${r.by}</td></tr>`).join('');
  chart();
}
reset().then(()=>{if(AUTO){running=true;btn();loop();}});
</script></body></html>"""
