import gzip

import numpy as np

from srm.pems import fit_triangular_fd, read_station_5min


def test_fit_recovers_synthetic_fd():
    rng = np.random.default_rng(0)
    vf, cap, k_jam = 65.0, 2000.0, 150.0
    k_c = cap / vf
    w = cap / (k_jam - k_c)
    k = rng.uniform(2, 120, 4000)
    q = np.where(k <= k_c, vf * k, w * (k_jam - k)) * (1 + 0.03 * rng.standard_normal(k.size))
    v = q / k
    fd = fit_triangular_fd(q, v)
    assert abs(fd.vf_mph - vf) < 3
    assert abs(fd.capacity_vphpl - cap) / cap < 0.08
    assert abs(fd.jam_vpmpl - k_jam) / k_jam < 0.15


def test_read_station_5min(tmp_path):
    line = "01/15/2026 07:00:00,717490,7,210,E,ML,0.43,40,100,520,0.081,61.2,10,130,0.08,61,1\n"
    p = tmp_path / "d07_text_station_5min_2026_01_15.txt.gz"
    with gzip.open(p, "wt") as f:
        f.write(line * 3)
    df = read_station_5min(p)
    assert len(df) == 3 and df.loc[0, "station"] == 717490 and df.loc[0, "total_flow"] == 520
