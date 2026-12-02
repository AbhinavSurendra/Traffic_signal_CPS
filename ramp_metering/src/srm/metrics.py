"""Performance and specification metrics for a simulated trajectory."""
from __future__ import annotations

import numpy as np

from .network import Network
from .specs import recovery_spec, storage_spec


def summarize(net: Network, tr: dict, tau_steps: int) -> dict:
    dt = tr["dt_h"]
    r = net.ramp_cells
    q = tr["q"][:, r]
    Qbar = net.ramp_storage[r]
    spill = np.maximum(q - Qbar[None, :], 0.0)
    rho_storage = float(storage_spec(net).rho(tr)[0])
    rho_rec = float(recovery_spec(net, tau_steps).rho(tr)[0])
    return {
        "TTS_veh_h": float((tr["n"].sum() + tr["q"].sum() + tr["q_up"].sum()) * dt),
        "mainline_TTS_veh_h": float(tr["n"].sum() * dt),
        "ramp_delay_veh_h": float(tr["q"].sum() * dt),
        "upstream_queue_veh_h": float(tr["q_up"].sum() * dt),
        "spillback_veh_h": float(spill.sum() * dt),
        "max_queue_over_storage": float(np.max(q / Qbar[None, :])),
        "served_veh": float(tr["exits"].sum() + tr["discharge"].sum()),
        "rho_storage_veh": rho_storage,
        "rho_recovery_veh": rho_rec if np.isfinite(rho_rec) else float("nan"),
        "storage_spec_met": rho_storage >= 0,
        "recovery_spec_met": bool(rho_rec >= 0) if np.isfinite(rho_rec) else None,
    }
