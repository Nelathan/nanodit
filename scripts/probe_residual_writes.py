"""Where in the network the prediction forms: the image channels of the residual stream read after every sublayer's
write, as a partial prediction F_k (the read-out applied early).

Two reads of a run's checkpoint:
- On the eval set, at the score's 10 t, per write: the loss of F_k, the RMS of the write on the image channels, and
  the energy of the clean estimate's error x0_k - x = t·(F_k - T) in three bands of spatial frequency on the 64 x 64
  latent (`objective.BAND_EDGES`): more than three tokens (period > 24 latent px), one to three tokens (8 to 24 px), and
  inside one token (< 8 px), with the clean latents' energy in each band, so error over energy is the share of a band not recovered.
- On the eval prompts, sampled as the training eval samples them (Euler, CFG, the prompts' fixed noise): at four
  steps of the trajectory, the clean estimate x0_k = (1 - t)·x_t + t·F_k decoded after every write, one PNG per
  step and prompt. Rows are the attention periods, columns the writes in order (each block: its mixer, then its MLP). And per prompt the clean
  estimate of the whole network at every sampler step, to see at which t the forms are fixed.

The writes are taken by hooks on the mixer's `out` (no branch norm follows it) and the MLP's branch norm, applied with their post-tanh gates via `block.write` (additive on both slice and held meta) in bf16 in the model's order;
the result is checked against each block's output.

usage: probe_residual_writes.py RUN_DIR STEP OUT_DIR [ROWS]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nanodit.data import read_rows
from nanodit.model import GATE_ROWS, TOKEN_DIM, Prompt, c_in, linear_skip, unpatchify
from nanodit.objective import BAND_NAMES, band_energy, noisy, per_sample_loss, t_uniform, target
from nanodit.sampler import euler_sample
from train import Config, embed_prompts, load_decoder, load_run

PROBE_TS = 10  # the probe's t: the midpoints of equal bins of t

BATCH = 16
SAMPLE_STEPS = (3, 6, 8, 15)  # of the 30 Euler steps: t = 0.9, 0.8, 0.73, 0.5
SAMPLE_PROMPTS = (1, 6, 9, 10, 14)  # eval prompt indices: landscape, chess, beach, cabin, sign


class WriteCapture:
    """Hooks that record, per block, the residual after each write as the model adds it."""

    def __init__(self, model):
        self.model, self.blocks = model, []
        for b, block in enumerate(model.blocks):
            block.register_forward_pre_hook(lambda m, args, b=b: self._start(b, args[0], args[1]))
            for name in ("out", "mlp_norm"):
                getattr(block, name).register_forward_hook(lambda m, i, out, b=b, name=name: self._write(b, name, out))
            block.register_forward_hook(lambda m, args, out, b=b: self._check(b, out))

    def reset(self) -> None:
        self.blocks = []

    def _start(self, b: int, x, mod) -> None:
        if b == 0:
            self._s0 = x[..., :TOKEN_DIM]
        self.blocks.append(dict(x=x, mod=mod, writes=[]))

    def _write(self, b: int, name: str, out) -> None:
        block, record = self.model.blocks[b], self.blocks[-1]
        write = torch.tanh(record["mod"][:, GATE_ROWS[0 if name == "out" else 1], None]) * out
        record["x"] = block.write(record["x"], write)
        label = ("conv" if block.is_conv else "attn") if name == "out" else "mlp"
        record["writes"].append((label, (record["x"][..., :TOKEN_DIM] - self._s0).float(), write[..., :TOKEN_DIM].float()))

    def _check(self, b: int, out) -> None:
        assert torch.equal(self.blocks[-1]["x"], out), f"block {b}: the re-added writes do not give the block's output"

    def partials(self, x_t: torch.Tensor, t: torch.Tensor, h: int, w: int) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
        """(label, F_k [B, 2, H, W], write on the image channels [B, 2, H, W]) after every write, in order."""
        base = linear_skip(t)[:, None, None, None] * x_t
        scale = c_in(t)[:, None, None, None]
        return [(f"{b}.{name}", base + scale * unpatchify(res, h, w), unpatchify(write, h, w))
                for b, record in enumerate(self.blocks) for name, res, write in record["writes"]]


@torch.no_grad()
def eval_reads(model, capture, x, prompt, noise, ts, device) -> list[dict]:
    reads = []
    for t_value in ts.tolist():
        sums = {}
        for i in range(0, len(x), BATCH):
            xb, eb = x[i : i + BATCH].to(device, torch.float32), noise[i : i + BATCH].to(device)
            t = torch.full((len(xb),), t_value, device=device)
            x_t = noisy(xb, eb, t)
            capture.reset()
            model(x_t, t, prompt.rows(i, i + BATCH).to(device, torch.float32))
            T = target(xb, eb, x_t)
            rows = [("input", linear_skip(t)[:, None, None, None] * x_t, torch.zeros_like(x_t))] + capture.partials(x_t, t, x.shape[-2] // 8, x.shape[-1] // 8)
            for label, Fk, write in rows:
                s = sums.setdefault(label, dict(loss=0.0, write_rms=0.0, error_bands=torch.zeros(len(BAND_NAMES), device=device)))
                s["loss"] += per_sample_loss(Fk, xb, eb, x_t).sum().item()
                s["write_rms"] += write.square().flatten(1).mean(1).sqrt().sum().item()
                s["error_bands"] += band_energy(t_value * (Fk - T)).sum(0)
            clean = sums.setdefault("clean", dict(bands=torch.zeros(len(BAND_NAMES), device=device)))
            clean["bands"] += band_energy(xb).sum(0)
        n = len(x)
        reads.append(dict(t=t_value, clean_bands=(sums.pop("clean")["bands"] / n).tolist(),
                          writes=[dict(label=k, loss=v["loss"] / n, write_rms=v["write_rms"] / n, error_bands=(v["error_bands"] / n).tolist())
                                  for k, v in sums.items()]))
    return reads


@torch.no_grad()
def sample_reads(model, capture, decoder, prompt: Prompt, cfg: Config, out_dir: Path, device) -> None:
    """The eval sampler run as is; a pre-hook on the model catches x_t and t at every step, the writes at the chosen ones."""
    side, steps = cfg.resolution // 2, cfg.sampler_steps
    noise = torch.cat([torch.randn(1, 2, side, side, generator=torch.Generator().manual_seed(cfg.eval_seed + i)) for i in SAMPLE_PROMPTS])
    calls, trajectory = [], []

    def grab(module, args):
        if len(calls) in SAMPLE_STEPS:
            capture.reset()
        calls.append(args[1][0].item())

    def keep(module, args, out):
        step, x_t, t = len(calls) - 1, args[0].float(), calls[-1]
        conditional = cfg.guidance == 1.0
        n = len(x_t) if conditional else len(x_t) // 2

        def combine(v: torch.Tensor) -> torch.Tensor:
            return v if conditional else v[n:] + cfg.guidance * (v[:n] - v[n:])

        trajectory.append((1 - t) * x_t[:n] + t * combine(out))
        if step in SAMPLE_STEPS:
            t_vec = args[1].float()
            init_slice = linear_skip(t_vec)[:, None, None, None] * x_t
            partials = [("input", init_slice, None)] + capture.partials(x_t, t_vec, side // 8, side // 8)
            x0 = [(label, (1 - t) * x_t[:n] + t * combine(Fk)) for label, Fk, _ in partials]
            save_strips(decoder, x0, t, step, out_dir)

    hooks = [model.register_forward_pre_hook(grab), model.register_forward_hook(keep)]
    rows = Prompt(*(a[list(SAMPLE_PROMPTS)] for a in prompt))
    euler_sample(model, noise.to(device), rows.to(device, torch.float32), steps, cfg.guidance)
    for hook in hooks:
        hook.remove()
    save_trajectory(decoder, trajectory, out_dir)


def save_trajectory(decoder, trajectory: list, out_dir: Path) -> None:
    """One PNG per prompt: the clean estimate at each sampler step, row-major, 10 steps to a row."""
    images = torch.stack([decoder.decode(z.float()).clamp(-1, 1) for z in trajectory], 1)  # [P, steps, 3, res, res]
    images = ((images + 1) * 127.5).round().byte().cpu().numpy()
    steps, res = images.shape[1], images.shape[-1]
    for p, prompt_index in enumerate(SAMPLE_PROMPTS):
        grid = images[p].reshape(steps // 10, 10, 3, res, res).transpose(0, 3, 1, 4, 2).reshape(steps // 10 * res, 10 * res, 3)
        Image.fromarray(grid).save(out_dir / f"prompt{prompt_index:02d}_trajectory.png")


def save_strips(decoder, x0: list, t: float, step: int, out_dir: Path) -> None:
    """One PNG per prompt: the input's estimate, then one row per attention period, the writes of its blocks in order."""
    labels = [label for label, _ in x0]
    images = torch.stack([decoder.decode(z.float()).clamp(-1, 1) for _, z in x0], 1)  # [P, K, 3, res, res]
    images = ((images + 1) * 127.5).round().byte().cpu().numpy()
    res = images.shape[-1]
    per_row = sum(1 for label in labels if label.startswith(("0.", "1.", "2.", "3.")))
    for p, prompt_index in enumerate(SAMPLE_PROMPTS):
        cells = images[p, 1:]
        rows = len(cells) // per_row
        grid = cells.reshape(rows, per_row, 3, res, res).transpose(0, 3, 1, 4, 2).reshape(rows * res, per_row * res, 3)
        head = np.zeros((res, per_row * res, 3), np.uint8)
        head[:, :res] = images[p, 0].transpose(1, 2, 0)
        Image.fromarray(np.concatenate([head, grid])).save(out_dir / f"prompt{prompt_index:02d}_step{step:02d}_t{t:.3f}.png")
    (out_dir / "columns.txt").write_text("first row: the linear skip c(t)·x_t estimate; then per attention period:\n" + " ".join(labels[1 : 1 + per_row]) + "\n")


def main(run_dir: str, step: int, out_dir: str, rows: int = 256) -> None:
    run, out = Path(run_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    cfg, model = load_run(run, step, device, torch.bfloat16)
    model.eval()
    capture = WriteCapture(model)

    x, prompt = read_rows(cfg.eval_set, cfg.resolution)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(cfg.eval_seed))  # the score's noise
    x, prompt, noise = x[:rows], prompt.rows(0, rows), noise[:rows]
    reads = eval_reads(model, capture, x, prompt, noise, t_uniform(PROBE_TS), device)
    (out / "eval_reads.json").write_text(json.dumps(dict(run=run.name, step=step, rows=rows, bands=BAND_NAMES, reads=reads)))

    prompts = (run / "eval_prompts.txt").read_text().splitlines()
    sample_reads(model, capture, load_decoder(device), embed_prompts(prompts), cfg, out, device)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], *map(int, sys.argv[4:]))
