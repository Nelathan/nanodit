# UsuiTrack without `eigh` (PLAN A3)

*Decided* (2026-11-27): closed. `torch.linalg.eigh` is no longer used anywhere in `usuitrack`.

- First-frame initialization uses either random orthonormal frames (`frame_init="random"`, the trunk default) or
  `usuitrack`'s closed-form random range finder (`frame_init="range_finder"`).
- Per-step frame follow (`usuitrack/frame.py:follow`) computes the polar factor of `Q + Y` with Newton-Schulz plus one
  Polar Express retraction, with no `eigh` and no per-step host sync (`frame.tangent_spectra` is gone).
