# The downsampler: Lanczos from the 512 crops, at both resolutions

*Decided* (2026-11-05): the 128 px and 256 px latents are encoded from a Lanczos resize of the 512 px crops, in the
precompute that makes them (SPEC §1, `scripts/precompute.py`); the fused dataset was encoded so
(`topics/datasets-and-encode.md`).

Reason: Lanczos keeps more of the top two frequency bands than the torch bicubic antialiased resize the first 128 px
latents used (log 2026-11-20-measurements-from-facts, Downsampler; `scripts/probe_resize.py`). Whether Lanczos latents
also train or sample better than bicubic ones at equal steps was not run; the bicubic latents are gone.
