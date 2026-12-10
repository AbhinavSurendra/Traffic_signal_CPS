"""Write the SUMO network that mirrors the CTM intersection.

Two one-lane approaches meet at a signalised junction:
  A: west -> east  (edge ``A_in``, then ``A_out``)
  B: south -> north (edge ``B_in``, then ``B_out``)
Each approach is ``n_cells * dx`` = 150 m long, like the CTM road, and the stop line
is the end of the ``*_in`` edge. Vehicles are tuned to the CTM fundamental diagram:
free speed 15 m/s and jam spacing 1/rho_J = 6.67 m (5 m vehicle + 1.67 m gap).
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from traffic_cps.core import TrafficConfig

EXIT_LENGTH = 100.0


def sumo_home() -> Path:
    if os.environ.get("SUMO_HOME"):
        return Path(os.environ["SUMO_HOME"])
    import sumo  # the eclipse-sumo wheel
    return Path(sumo.SUMO_HOME)


def sumo_binary(name: str) -> str:
    return str(sumo_home() / "bin" / name)


def vtype_xml(cfg: TrafficConfig, tau: float) -> str:
    jam_spacing = 1.0 / cfg.jam_density
    length = 5.0
    return (f'<vType id="car" length="{length}" minGap="{jam_spacing - length:.4f}" maxSpeed="{cfg.free_speed}" '
            f'accel="2.6" decel="4.5" sigma="0" tau="{tau}" speedFactor="1" speedDev="0"/>')


def build(out_dir: Path, cfg: TrafficConfig | None = None, tau: float = 1.3) -> Path:
    """Write nodes/edges, run netconvert, write routes and a .sumocfg. Returns the .sumocfg path."""
    cfg = cfg or TrafficConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    road = cfg.n_cells * cfg.dx
    (out_dir / "cps.nod.xml").write_text(f"""<nodes>
  <node id="A_src" x="{-road}" y="0" type="priority"/>
  <node id="B_src" x="0" y="{-road}" type="priority"/>
  <node id="C" x="0" y="0" type="traffic_light" tl="C"/>
  <node id="A_dst" x="{EXIT_LENGTH}" y="0" type="priority"/>
  <node id="B_dst" x="0" y="{EXIT_LENGTH}" type="priority"/>
</nodes>
""")
    s = cfg.free_speed
    (out_dir / "cps.edg.xml").write_text(f"""<edges>
  <edge id="A_in" from="A_src" to="C" numLanes="1" speed="{s}" length="{road}"/>
  <edge id="A_out" from="C" to="A_dst" numLanes="1" speed="{s}" length="{EXIT_LENGTH}"/>
  <edge id="B_in" from="B_src" to="C" numLanes="1" speed="{s}" length="{road}"/>
  <edge id="B_out" from="C" to="B_dst" numLanes="1" speed="{s}" length="{EXIT_LENGTH}"/>
</edges>
""")
    subprocess.run([sumo_binary("netconvert"), "-n", "cps.nod.xml", "-e", "cps.edg.xml", "-o", "cps.net.xml",
                    "--no-turnarounds", "true", "--junctions.corner-detail", "0", "--no-warnings", "true"],
                   cwd=out_dir, check=True, capture_output=True)
    (out_dir / "cps.rou.xml").write_text(f"""<routes>
  {vtype_xml(cfg, tau)}
  <route id="rA" edges="A_in A_out"/>
  <route id="rB" edges="B_in B_out"/>
</routes>
""")
    (out_dir / "cps.sumocfg").write_text("""<configuration>
  <input>
    <net-file value="cps.net.xml"/>
    <route-files value="cps.rou.xml"/>
  </input>
  <time><step-length value="1"/></time>
  <processing>
    <time-to-teleport value="-1"/>
    <default.speeddev value="0"/>
  </processing>
  <report><no-step-log value="true"/><no-warnings value="true"/></report>
</configuration>
""")
    return out_dir / "cps.sumocfg"
