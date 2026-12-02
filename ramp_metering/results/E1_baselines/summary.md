# E1 baselines (toy line)

Robustness in vehicles: >= 0 means the spec holds with that margin. Storage spec: every ramp queue <= storage. Recovery spec: all cells back below critical within 15 min of incident clearance.

|   demand_scale | controller                |   TTS_veh_h |   ramp_delay_veh_h |   spillback_veh_h |   max_queue_over_storage |   rho_storage_veh |   rho_recovery_veh |
|---------------:|:--------------------------|------------:|-------------------:|------------------:|-------------------------:|------------------:|-------------------:|
|           0.95 | no-control                |      657.57 |               6.53 |              0    |                     0.03 |             43.68 |               7.39 |
|           0.95 | ALINEA                    |      657.82 |              11.05 |              0    |                     0.67 |             14.63 |               7.3  |
|           0.95 | ALINEA+override           |      657.82 |              11.05 |              0    |                     0.67 |             14.63 |               7.3  |
|           0.95 | ALINEA+queue-mgmt         |      657.82 |              11.05 |              0    |                     0.67 |             14.63 |               7.3  |
|           0.95 | MPC (storage-constrained) |      657.28 |              10.68 |              0    |                     0.63 |             16.51 |               7.4  |
|           1    | no-control                |     1146.63 |               6.88 |              0    |                     0.03 |             43.61 |             -79.65 |
|           1    | ALINEA                    |     1129.44 |             336.32 |            249.31 |                     6.11 |           -229.99 |              -2.11 |
|           1    | ALINEA+override           |     1143.95 |              69.78 |              0    |                     0.82 |              8.32 |             -78.17 |
|           1    | ALINEA+queue-mgmt         |     1143.89 |              71.99 |              0    |                     0.8  |              9    |             -79.65 |
|           1    | MPC (storage-constrained) |     1138.18 |              70.29 |              0    |                     0.98 |              1    |             -79.65 |
|           1.05 | no-control                |     1882.13 |               7.22 |              0    |                     0.03 |             43.54 |             -80.58 |
|           1.05 | ALINEA                    |     1795.15 |             648.15 |            550.41 |                    11.51 |           -472.82 |             -75.18 |
|           1.05 | ALINEA+override           |     1871.99 |             125.93 |              0    |                     0.82 |              8.23 |             -80.55 |
|           1.05 | ALINEA+queue-mgmt         |     1871.66 |             129.67 |              0    |                     0.8  |              9    |             -80.58 |
|           1.05 | MPC (storage-constrained) |     1867.11 |             148.58 |              0    |                     0.98 |              1    |             -80.58 |
