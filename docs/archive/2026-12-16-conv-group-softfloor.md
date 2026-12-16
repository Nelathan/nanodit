# Per-group soft-floor RMSNorm on the conv block's read

*Decided* (2026-12-16). Merged into `main` (`8c8f28d`) and `SPEC §3, §5, §6`. Closes the conv-read norm sub-question of PLAN G10 (`CONV_GROUP` sweep and linear-budget / GQA conv remain open).

## Decision

Every conv block normalizes its grouped 3×3 read per group (`CONV_GROUP = 128`) by soft-floor RMSNorm in fp32 before casting back to model dtype:
$$\text{read\_n}_g = \frac{\text{read}_g}{\sqrt{\text{mean}(\text{read}_g^2) + \varepsilon_g^2 + 10^{-6}}}, \quad \varepsilon_g = \operatorname{softplus}(\text{conv\_sink}_g)$$
with one learned 1-D scalar per group (`conv_sink`, initialized so `ε_g = 0.5`, `+108` parameters at d768×24) routed to `StochasticAdamW` fallback (`weight_decay = 0.0`). Signed linear `b`, `c`, `v`, and full-rank Usui `conv_weight` are unchanged.

## Reason

- **Eliminates the emergent DC sink hack (`log/2026-12-16-conv-group-softfloor.md`):** Under bare global `F.rms_norm(read, (768,))`, late conv blocks (`11–23`) sacrificed 1–4 channels of one group to pump a `90–96%` constant DC spike (`52–98×` max/median, `74–91%` of `read` energy in top-8 channels) and silenced those channels with `c` (`0.03–0.12×` median `c`) to create a denominator floor preserving quiet 3×3 neighborhoods. Hacking that floor through a zero-padded 3×3 conv crushed the other 5 groups (`3.0–3.5×` cross-group imbalance) and inflated late-block border writes by `1.15–1.68×` at `t = 0.85`.
- **Clean geometry and scores at zero speed cost:** Per-group soft-floor RMSNorm removes the outlier channels (`max/med` `2.6–4.7×`, top-8 `4–9%`), restores group balance (`1.06–1.28×` at `t = 0.50`), cuts border distortion, runs at identical throughput (`485.5` vs `483.9 img/s` at 220 W, `nonfinite_grads = 0`), lands level on annealed 128 px held-out (`1.22371` vs `1.22368`, `R² 0.63485` `+0.00010`, ahead at 5/5 constant-LR checkpoints), and wins on 256 px Lunara (`1.26730` vs `1.26760`, `−0.00030`, `R² 0.61669` `+0.00038`, `−0.00320` at `t = 0.9–1.0`) and all three spatial-frequency bands on both sets. All 108 `ε_g` grew to `0.60–0.82` (`r / ε_g = 0.08–0.43`), operating in the amplitude-preserving near-linear soft-capped regime.
