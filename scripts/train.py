"""Train the DiT on a training set of `shuffle.py`: one shuffled Parquet of precomputed rows per aspect bucket.

usage: train.py CONFIG.toml
"""
import json
import math
import shutil
import sys
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import wandb
from PIL import Image
from safetensors.torch import load_file, save_file
from usuitrack.polar import unit_polar

from nanodit.data import Stream, pad_sequences, read_rows
from nanodit.model import DiT, Prompt
from nanodit.objective import BAND_NAMES, band_energy, explained_variance, explained_variance_by_t_bucket, flow_loss, loss_by_t_bucket, noisy, per_sample_loss, target
from nanodit.optim import build_optimizers
from nanodit.sampler import euler_sample

T_BUCKETS = 10
SCORE_DRAWS = 10  # t per score row, uniform on (0, 1), fixed by the eval seed, whatever t the run trains on (SPEC §8)
SCORE_BINS = 10  # the score's loss by t: equal bins of t
WANDB_BUCKETS = 5  # wandb shows 5 buckets: the train.jsonl and score jsonl series have 10


@dataclass(frozen=True)
class Config:
    name: str
    runs_dir: str
    resolution: int
    dataset: str  # a training set directory from scripts/shuffle.py, one Parquet per aspect bucket
    null_embedding: str
    depth: int
    width: int  # the residual stream; heads of HEAD_DIM, the MLP hidden MLP_RATIO times it
    layout: list[str]  # each block's mixer, "conv" or "attn", repeated to the depth (SPEC §3)
    batch: int
    micro_batch: int  # batch is built by accumulating batch / micro_batch of these
    steps: int  # steps this run takes, after init_from's
    seed: int
    usui_lr: float  # Usui's relative step (SPEC §6)
    beta: float
    rank_fraction: float  # Usui's frame size (SPEC §6)
    fallback_lr: float
    warmup: int  # steps of linear lr warmup from lr / warmup, both optimizers
    shift: float  # timestep shift, SPEC §4
    log_every: int  # steps per train.jsonl record, averaged over them on the GPU
    checkpoint_every: int
    eval_every: int
    eval_prompts: str
    eval_seed: int  # prompt i's noise takes seed eval_seed + i
    guidance: float
    sampler_steps: int
    eval_set: str  # the dataset's held-out rows (scripts/holdout.py), out of the stream, scored at every checkpoint into score.jsonl
    lunara_set: str  # another distribution's precomputed rows, scored at lunara_resolution into score_lunara.jsonl
    lunara_resolution: int
    wandb_project: str
    init_from: str | None = None  # a checkpoint directory: its weights and optimizer state, its step count continued
    anneal_to: float | None = None  # cosine lr decay target for Usui (fallback scales by the same factor)
    anneal_steps: int | None = None  # trailing steps over which to decay to anneal_to; None decays over all `steps`


def load_config(path: str | Path) -> Config:
    with open(path, "rb") as f:
        return Config(**tomllib.load(f))


def build_model(cfg: Config, device: torch.device, dtype: torch.dtype) -> DiT:
    """The config's DiT at its init, the null prompt from the precomputed empty caption."""
    null = load_file(cfg.null_embedding)
    return DiT(null["null_tokens"], cfg.depth, cfg.width, tuple(cfg.layout)).to(device, dtype)


def load_run(run: Path, step: int, device: torch.device, dtype: torch.dtype) -> tuple[Config, DiT]:
    """A run directory's config and its model at the checkpoint of `step`."""
    cfg = load_config(run / "config.toml")
    model = build_model(cfg, device, dtype)
    model.load_state_dict(load_file(checkpoint_dir(run, step) / "model.safetensors"))
    return cfg, model


def compile_blocks(model: DiT) -> None:
    """Each block compiled on its own. Call after Molegrad has swapped in its Linears, so the graphs trace them."""
    for block in [*model.refiner, *model.blocks]:
        block.compile()


def load_checkpoint(model, optimizers, path: Path) -> int:
    """Loads a `save_checkpoint` directory into a built model and its optimizers. Saved state and settings (beta,
    rank fraction, AdamW betas) come from the checkpoint, while live `lr` and `UsuiTrack` `max_norm` ceilings stay as
    configured. Returns the step it was saved at."""
    model.load_state_dict(load_file(path / "model.safetensors"))
    for optimizer, state in zip(optimizers, torch.load(path / "optimizer.pt", map_location="cpu"), strict=True):
        configured = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(state)
        for group, lr in zip(optimizer.param_groups, configured, strict=True):
            group["lr"] = lr
            group.pop("initial_lr", None)  # else the schedule built next would take the saved lr as its base
    return int(path.name.removeprefix("step_"))


def embed_prompts(prompts: list[str]) -> Prompt:
    """The prompts as EmbeddingGemma 2 gives them (SPEC §1): the 512-d token states, as in the precomputed rows."""
    from precompute import encode_text, load_text_encoder

    _, sequences = encode_text(load_text_encoder("cpu"), prompts)
    return Prompt(*pad_sequences(sequences))


def load_decoder(device: torch.device):
    from diffusers import AutoModel

    return AutoModel.from_pretrained("ostris/primal_vae", variant="2x2", trust_remote_code=True, torch_dtype=torch.float32).to(device).eval()


@torch.no_grad()
def render_grid(model, decoder, prompt, cfg: Config, guidance: float, device: torch.device) -> Image.Image:
    """Fixed prompts, each with its own fixed noise: one grid of the prompts in file order, row-major, as square as fits."""
    side = cfg.resolution // 2
    n_prompts = len(prompt.mask)
    noise = torch.cat([torch.randn(1, 2, side, side, generator=torch.Generator().manual_seed(cfg.eval_seed + i)) for i in range(n_prompts)])
    latents = euler_sample(model, noise.to(device), prompt.to(device, torch.float32), cfg.sampler_steps, guidance)
    images = decoder.decode(latents.float()).clamp(-1, 1)
    images = ((images + 1) * 127.5).round().byte().cpu().numpy()  # [P, 3, res, res]
    cols = math.ceil(math.sqrt(n_prompts))
    rows = math.ceil(n_prompts / cols)
    cells = np.zeros((rows * cols, 3, cfg.resolution, cfg.resolution), np.uint8)  # black past the last prompt
    cells[:n_prompts] = images
    grid = cells.reshape(rows, cols, 3, cfg.resolution, cfg.resolution).transpose(0, 3, 1, 4, 2)
    return Image.fromarray(grid.reshape(rows * cfg.resolution, cols * cfg.resolution, 3))


def evaluate(model, decoder, prompt, cfg: Config, step: int, run_dir: Path, device: torch.device) -> None:
    """The eval grid at the run's guidance, into the run directory and wandb."""
    path = run_dir / "eval" / f"step_{step:07d}.png"
    path.parent.mkdir(exist_ok=True)
    render_grid(model, decoder, prompt, cfg, cfg.guidance, device).save(path)
    n_prompts = len(prompt.mask)
    append_jsonl(run_dir / "eval.jsonl", dict(step=step, image=str(path), guidance=cfg.guidance, sampler_steps=cfg.sampler_steps, seeds=list(range(cfg.eval_seed, cfg.eval_seed + n_prompts))))
    wandb.log({"eval": wandb.Image(str(path), caption="prompts row-major in eval_prompts.txt order")}, step=step)


def score_rows(path: str, resolution: int, seed: int) -> tuple[torch.Tensor, Prompt, torch.Tensor, torch.Tensor]:
    """A score set's latents, prompts, noise and t, the same every time for a seed: one noise draw per row, shared by
    its SCORE_DRAWS t, drawn uniformly on (0, 1) [rows, SCORE_DRAWS]."""
    x, prompt = read_rows(path, resolution)
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(x.shape, generator=generator)
    return x, prompt, noise, torch.rand(len(x), SCORE_DRAWS, generator=generator, dtype=torch.float64).float()


@torch.no_grad()
def score(model, x, prompt, noise, ts, batch: int, device: torch.device) -> dict:
    """The loss on fixed rows, each with its caption, its fixed noise and its fixed t `ts` [rows, draws]: the mean over
    every row and draw, an estimate at t uniform on (0, 1), as the sampler weighs t, comparable across steps and runs;
    and its mean in each of SCORE_BINS equal bins of t. The same for R² (`explained_variance`), over all and per bin,
    and per band of spatial frequency (`objective.BAND_EDGES`): one minus the band's share of the clean-latent error
    over its share of the latents' energy."""
    losses = torch.zeros(ts.shape)
    band_errors = torch.zeros(*ts.shape, len(BAND_NAMES))
    for k in range(ts.shape[1]):
        for i in range(0, len(x), batch):
            xb, eb = x[i : i + batch].to(device, torch.float32), noise[i : i + batch].to(device)
            pb = prompt.rows(i, i + batch).to(device, torch.float32)
            t = ts[i : i + batch, k].to(device)
            x_t = noisy(xb, eb, t)
            out = model(x_t, t, pb)
            losses[i : i + batch, k] = per_sample_loss(out, xb, eb, x_t).cpu()
            band_errors[i : i + batch, k] = band_energy(t.view(-1, 1, 1, 1) * (out - target(xb, eb, x_t))).cpu()  # the clean estimate's error x0_hat - x
    energy, band_energies = x.float().square().mean().item(), band_energy(x.float()).mean(0)
    errors = losses * ts.square()  # the clean-latent error of each row and draw
    bins = (ts * SCORE_BINS).long().clamp(max=SCORE_BINS - 1)

    def by_bin(values: torch.Tensor) -> list:
        return [values[bins == j].mean(0) for j in range(SCORE_BINS)]

    return dict(
        loss=losses.mean().item(),
        loss_by_t=[v.item() for v in by_bin(losses)],
        r2=1 - errors.mean().item() / energy,
        r2_by_t=[1 - v.item() / energy for v in by_bin(errors)],
        r2_by_band=(1 - band_errors.flatten(0, 1).mean(0) / band_energies).tolist(),
        r2_by_band_by_t=[(1 - v / band_energies).tolist() for v in by_bin(band_errors)],
    )


@torch.no_grad()
def weight_reads(model, matrix) -> dict:
    """The tracked matrices' global Frobenius norm, ratio to `max_norm` ceilings, mean normalized stable rank, and mean
    exact Gram participation ratio; per role `norm_ratio`, `stable_rank`, `participation` via `matrix.weight_reads`;
    and per role, in block order, each matrix's norm of its step before the lift, `||unit_polar(moment)||` (SPEC §8).
    A role is the parameter's name without its block index, prefixed by the block's mixer, since conv and attention
    both have `out`."""
    names = {id(p): n for n, p in model.named_parameters()}
    kinds = {f"blocks.{i}.": "conv." if block.is_conv else "attn." for i, block in enumerate(model.blocks)}
    roles, steps = {}, {}
    for group in matrix.param_groups:
        for param in group["params"]:
            name = names[id(param)].removesuffix(".weight")
            prefix = next((p for p in kinds if name.startswith(p)), "")
            role = kinds[prefix] + name.removeprefix(prefix) if prefix else name
            roles[param] = role
            m_slices = [matrix.state[param]["moment"].float()] if param.ndim == 2 else list(matrix.state[param]["moment"].float().unbind(0))
            for m_slice in m_slices:
                steps.setdefault(role, []).append(torch.linalg.vector_norm(unit_polar(m_slice)).item())
    reads = matrix.weight_reads(roles=roles)
    stable_rank = {k.removeprefix("stable_rank/"): v for k, v in reads.items() if k.startswith("stable_rank/")}
    participation = {k.removeprefix("participation/"): v for k, v in reads.items() if k.startswith("participation/")}
    norm_ratio_by_role = {k.removeprefix("norm_ratio/"): v for k, v in reads.items() if k.startswith("norm_ratio/")}
    return dict(
        norm=reads["weights/norm"],
        norm_ratio=reads["weights/norm_ratio"],
        stable_rank_mean=reads["weights/stable_rank"],
        participation_mean=reads["weights/participation"],
        norm_ratio_by_role=norm_ratio_by_role,
        stable_rank=stable_rank,
        participation=participation,
        step_norm=steps,
    )


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def bucket_label(i: int) -> str:
    return f"{i / WANDB_BUCKETS:.1f}-{(i + 1) / WANDB_BUCKETS:.1f}"


def wandb_scalars(record: dict, by_t: dict) -> dict:
    """A train.jsonl record, flat, under `train/`, with the interval's loss in the wandb buckets under
    `train_by_t/t<lo>-<hi>`, and Usui's reads under `usuitrack/`, as ai-toolkit names them. wandb groups on the first
    slash only, so a group holds its series one level deep. R² by t is left out: at one t it is the loss rescaled."""
    scalars = {f"train/{key}": value for key, value in record.items() if key not in ("step", "loss_by_t", "r2_by_t", "usui")}
    scalars |= {f"train_by_t/t{bucket_label(i)}": v for i, v in enumerate(by_t["loss_by_t"]) if v is not None}
    return scalars | {f"usuitrack/{key}": v for key, v in record["usui"].items()}


def wandb_scores(held_out: dict, lunara: dict) -> dict:
    """The scores' loss and R² under `eval/`, the held-out set's bare and Lunara's as `lunara_<key>`; and the
    held-out loss by t, the means of neighbouring bins, one fifth of t each, under `eval_by_t/t<lo>-<hi>`. The records
    keep the rest."""
    flat = {f"eval/{prefix}{key}": record[key] for prefix, record in (("", held_out), ("lunara_", lunara)) for key in ("loss", "r2")}
    size = SCORE_BINS // WANDB_BUCKETS
    return flat | {f"eval_by_t/t{bucket_label(i)}": sum(held_out["loss_by_t"][i * size : (i + 1) * size]) / size for i in range(WANDB_BUCKETS)}


def wandb_weights(weights: dict) -> dict:
    """The weight reads: all four global `weights/` summaries from `UsuiTrack.weight_reads`, per-role `norm_ratio`,
    `stable_rank`, `participation`, and each role's mean step norm; score.jsonl keeps every matrix's step norm."""
    return ({"weights/norm": weights["norm"], "weights/norm_ratio": weights["norm_ratio"],
             "weights/stable_rank": weights["stable_rank_mean"], "weights/participation": weights["participation_mean"]}
            | {f"norm_ratio/{role}": v for role, v in weights["norm_ratio_by_role"].items()}
            | {f"stable_rank/{role}": v for role, v in weights["stable_rank"].items()}
            | {f"participation/{role}": v for role, v in weights["participation"].items()}
            | {f"step_norm/{role}": sum(v) / len(v) for role, v in weights["step_norm"].items()})


def checkpoint_dir(run_dir: Path, step: int) -> Path:
    return run_dir / "checkpoints" / f"step_{step:07d}"


def save_checkpoint(model, optimizers, step: int, run_dir: Path) -> None:
    path = checkpoint_dir(run_dir, step)
    path.mkdir(parents=True)
    save_file(model.state_dict(), path / "model.safetensors")
    torch.save([o.state_dict() for o in optimizers], path / "optimizer.pt")


class Interval:
    """The training reads of the steps since the last record, kept on the GPU; reading them is the one
    device-to-host transfer per record."""

    def __init__(self):
        self.losses, self.per_samples, self.ts, self.energies, self.grad_norms = [], [], [], [], []
        self.start = time.perf_counter()

    def add(self, loss, per_sample, t, energy, grad_norm) -> None:
        self.losses.append(loss), self.per_samples.append(per_sample), self.ts.append(t), self.energies.append(energy), self.grad_norms.append(grad_norm)

    def by_t(self, buckets: int) -> dict:
        """The interval's loss and R² in `buckets` equal-width t bins; None where a bin is empty."""
        per_sample, t, energy = torch.cat(self.per_samples), torch.cat(self.ts), torch.cat(self.energies)
        return dict(
            loss_by_t=[None if v != v else v for v in loss_by_t_bucket(per_sample, t, buckets).tolist()],
            r2_by_t=[None if v != v else v for v in explained_variance_by_t_bucket(per_sample, t, energy, buckets).tolist()],
        )

    def report(self, step: int, batch: int) -> dict:
        """Means over the interval. A non-finite step stops the run here: UsuiTrack zeroes non-finite
        gradients, but the AdamW fallback has stepped on them since."""
        losses, grad_norms = torch.stack(self.losses).tolist(), torch.stack(self.grad_norms).tolist()
        first = step - len(losses) + 1
        for i, (loss, grad_norm) in enumerate(zip(losses, grad_norms)):
            if not (math.isfinite(loss) and math.isfinite(grad_norm)):
                raise RuntimeError(f"non-finite loss {loss} or fallback gradient norm {grad_norm} at step {first + i}")
        per_sample, t, energy = torch.cat(self.per_samples), torch.cat(self.ts), torch.cat(self.energies)
        return dict(
            step=step,
            loss=sum(losses) / len(losses),
            r2=explained_variance(per_sample, t, energy).item(),
            **self.by_t(T_BUCKETS),
            fallback_grad_norm=sum(grad_norms) / len(grad_norms),
            imgs_per_s=batch * len(losses) / (time.perf_counter() - self.start),
        )


def accumulate_gradients(model, stream: Stream, micro_batches: int, shift: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward over `micro_batches` micro-batches without stepping, each micro-batch's loss weighted by its share of
    the batch's tokens, so the fallback parameters end with the gradient of the mean over every latent element of the
    batch (UsuiTrack ignores gradient scale). Returns the batch's mean flow loss and the per-sample losses, t and
    clean-latent energy (mean square) of every sample."""
    buckets = stream.draw(micro_batches)
    sizes = [math.prod(b.shape) for b in buckets]  # latent elements per sample, proportional to its tokens
    weights = [size / sum(sizes) for size in sizes]
    losses, per_samples, ts, energies = [], [], [], []
    for bucket, weight in zip(buckets, weights):
        x, prompt = bucket.next()
        loss, per_sample, t = flow_loss(model, x, prompt, shift)
        (loss * weight).backward()
        losses.append(per_sample.mean() * weight), per_samples.append(per_sample.detach()), ts.append(t), energies.append(x.square().flatten(1).mean(1))
    return torch.stack(losses).sum(), torch.cat(per_samples), torch.cat(ts), torch.cat(energies)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.runs_dir) / cfg.name
    if run_dir.exists():
        raise FileExistsError(run_dir)  # never overwrite an earlier run

    if cfg.batch % cfg.micro_batch:
        raise ValueError(f"batch {cfg.batch} is not a multiple of micro_batch {cfg.micro_batch}")
    # a record checks for non-finite steps, so nothing is evaluated or saved past an unchecked one
    if cfg.eval_every % cfg.log_every or cfg.checkpoint_every % cfg.log_every:
        raise ValueError(f"eval_every {cfg.eval_every} and checkpoint_every {cfg.checkpoint_every} must be multiples of log_every {cfg.log_every}")
    if cfg.anneal_steps is not None:
        if cfg.anneal_to is None:
            raise ValueError("anneal_steps requires anneal_to")
        if not (0 < cfg.anneal_steps <= cfg.steps):
            raise ValueError(f"anneal_steps {cfg.anneal_steps} must be in (0, steps={cfg.steps}]")
    # Pure bf16: the fp32 init is rounded once, and the optimizers update with stochastic rounding.
    model = build_model(cfg, device, torch.bfloat16)
    stream = Stream(cfg.dataset, cfg.resolution, cfg.micro_batch, device, torch.float32, cfg.seed)
    optimizers = build_optimizers(model, cfg.usui_lr, cfg.beta, cfg.rank_fraction, cfg.fallback_lr)
    start = load_checkpoint(model, optimizers, Path(cfg.init_from)) if cfg.init_from else 0
    compile_blocks(model)

    end = 1.0 if cfg.anneal_to is None else cfg.anneal_to / cfg.usui_lr  # the fallback falls by the same factor
    anneal_len = cfg.steps if cfg.anneal_steps is None else cfg.anneal_steps
    anneal_start = cfg.steps - anneal_len

    def lr_factor(done: int) -> float:
        warmup = min(1.0, (done + 1) / max(1, cfg.warmup))
        if cfg.anneal_to is None or done < anneal_start:
            return warmup
        return warmup * (end + (1 - end) * (1 + math.cos(math.pi * (done - anneal_start) / anneal_len)) / 2)

    schedules = [torch.optim.lr_scheduler.LambdaLR(o, lr_factor) for o in optimizers]
    prompts_path = Path(config_path).parent / cfg.eval_prompts
    eval_prompt, decoder = embed_prompts(prompts_path.read_text().splitlines()), load_decoder(device)
    eval_keys = pq.read_table(cfg.eval_set, columns=["key"])["key"].to_pylist()
    assert stream.excluded.issuperset(eval_keys), "the eval rows are in the training stream"
    eval_rows = score_rows(cfg.eval_set, cfg.resolution, cfg.eval_seed)
    lunara_rows = score_rows(cfg.lunara_set, cfg.lunara_resolution, cfg.eval_seed)

    run_dir.mkdir(parents=True)
    shutil.copy(config_path, run_dir / "config.toml")
    shutil.copy(prompts_path, run_dir / "eval_prompts.txt")
    # Entity and key come from $WANDB_ENTITY and $WANDB_API_KEY.
    wandb.init(project=cfg.wandb_project, name=cfg.name, config=asdict(cfg), dir=run_dir)

    accumulate = cfg.batch // cfg.micro_batch
    interval = Interval()
    last = start + cfg.steps
    for step in range(start + 1, last + 1):
        loss, per_sample, t, energy = accumulate_gradients(model, stream, accumulate, cfg.shift)
        # Tracked matrices have no .grad under Molegrad: this is the fallback parameters' norm.
        fallback_grads = [p.grad for group in optimizers[1].param_groups for p in group["params"] if p.grad is not None]
        interval.add(loss, per_sample, t, energy, torch.nn.utils.get_total_norm(fallback_grads))
        lr_usui, lr_fallback = (o.param_groups[0]["lr"] for o in optimizers)
        for optimizer, schedule in zip(optimizers, schedules):
            optimizer.step()
            optimizer.zero_grad()
            schedule.step()
        if step % cfg.log_every == 0 or step == last:
            lr_eff = lr_usui * math.sqrt((1.0 + cfg.beta) / (1.0 - cfg.beta))
            record = interval.report(step, cfg.batch) | dict(lr_usui=lr_usui, lr_eff=lr_eff, lr_fallback=lr_fallback, usui=optimizers[0].pop_diagnostics())
            append_jsonl(run_dir / "train.jsonl", record)
            wandb.log(wandb_scalars(record, interval.by_t(WANDB_BUCKETS)), step=step)
            interval = Interval()
        paused = time.perf_counter()
        if step % cfg.eval_every == 0 or step == last:
            evaluate(model, decoder, eval_prompt, cfg, step, run_dir, device)
            scores = score(model, *eval_rows, cfg.micro_batch, device)
            lunara = score(model, *lunara_rows, cfg.micro_batch, device)
            weights = weight_reads(model, optimizers[0])
            append_jsonl(run_dir / "score.jsonl", dict(step=step) | scores | dict(weights=weights))
            append_jsonl(run_dir / "score_lunara.jsonl", dict(step=step) | lunara)
            wandb.log(wandb_scores(scores, lunara) | wandb_weights(weights), step=step)
        if step % cfg.checkpoint_every == 0 or step == last:
            save_checkpoint(model, optimizers, step, run_dir)
        interval.start += time.perf_counter() - paused  # img/s counts training time only
    wandb.finish()


if __name__ == "__main__":
    main(sys.argv[1])
