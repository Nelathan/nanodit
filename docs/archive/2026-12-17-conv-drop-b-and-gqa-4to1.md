# Conv mixer: no sender gate, 4:1 shared value groups

*Decided* (2026-12-17). The conv's input Linear gives C (width) and v (width / 4) only; the sender gate B is dropped and v is shared by 4
consecutive output groups of 64 channels (`CONV_KV_RATIO = 4`, 3 value groups at d768, `F.conv2d(..., groups = 3)`), `226.94M` params
(`−18.58M` against the `G = 64` trunk). Reason: at 6k it costs `+0.00166` HO / `+0.00118` LU against the `G = 64` trunk, a difference
single runs barely resolve, at `503.1` against `499.3 img/s`, and removes the `t = 0.85` read spiking (`max/med` `4.08–19.02×` to
`1.25–1.98×` on `drop-b`). `CONV_GROUP = 32` with 4:1 was level in loss and `−5.5%` in speed. Numbers and probes:
`log/2026-12-17-conv-drop-b-and-gqa.md`, `log/2026-12-17-conv-g32-gqa4to1.md`.
