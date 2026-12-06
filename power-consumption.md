# System Power Consumption

Model: Qwen3.6-35B-A3B Q8_0.

| Installed GPUs | Active GPUs | Operating mode | Without monitor, W | With monitor, W | Weight transfer time, s | Energy without monitor, Wh | Energy with monitor, Wh |
|---:|---:|---|---:|---:|---:|---:|---:|
| 12 | 0 | Idle | 170 | 202 | — | — | — |
| 12 | 6 | Standard loading | 256 | 288 | 184.865 | 13.146 | 14.789 |
| 12 | 6 | Parallel loading | 460 | 492 | 41.262 | 5.272 | 5.639 |
| 6 | 0 | Idle | 115 | 147 | — | — | — |
| 6 | 6 | Standard loading | 203 | 235 | 184.865 | 10.424 | 12.068 |
| 6 | 6 | Parallel loading | 410 | 442 | 41.262 | 4.699 | 5.066 |

## Measurement conditions

- System power was measured directly at the AC wall outlet using an external power meter.
- Monitor power: 32 W.
- Loading power with the monitor is calculated by adding 32 W to the measured power without the monitor.
- For the 12-GPU configuration, measured power was the same at GPU power limits of 105 W and 180 W.
- Weight transfer times are taken from the published server logs and used for both hardware configurations.
- Energy is calculated per main GPU weight transfer stage: E (Wh) = P (W) × t (s) / 3600.
