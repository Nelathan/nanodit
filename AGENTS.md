# AGENTS.md

Operating contract for agents working in the nanodit repo.

## What this repo is

A from-scratch text-to-image DiT on one consumer GPU. `docs/SPEC.md` is the design, `docs/HANDOVER.md` says where
things stand, `docs/FACTS.md` what has to be kept in mind, `README.md` has the layout and how to run it. A session
starts by reading HANDOVER and FACTS.

## Who decides what

The maintainer decides the design: anything SPEC states, which questions are open or closed, what gets merged into
the design. Agents write the code, run the experiments, keep the record and commit.

Agents also take part in the design, as peers. Read the results for what they say about the model, form a view of
what would improve it, and bring it: a candidate with its reason and the run that would settle it, a ranking of what
to try next, a disagreement with the evidence behind it. Propose the next arm before being asked for it. The
maintainer decides; the proposals are part of the work.

- **One topic at a time.** Work strictly one topic at a time until closed; park new ideas in `docs/PLAN.md` instead
  of splitting attention across parallel quests.
- Implement what SPEC says. A deviation, however small, is a design change: stop and bring it with the facts that
  decide it. Do not improve the design silently, and do not write an experiment's winner into SPEC yourself.
- **Argue design by mechanism first.** Before defending or rejecting any piece by a loss delta or last-gen precedent
  (DiT, PixArt, SD3, Flux — none of which share Usui norm bounds, sandwich norms, or the held meta stream), explain
  what it does inside *this* model. Treat the agent's own prior design choices with extra skepticism, never inertia.
  When a cheap CPU checkpoint read answers a mechanism question, run it before speculating or queuing a GPU arm.
- **Verify before asserting, building, or reporting.** Never claim a mechanism, cost estimate, profiler figure, or
  negative result without checking the code, math, and tables first. Recompute every table cell and verify every bullet
  of a log's Read against its tables before sending it to the maintainer. Never report a run as training until its
  first log line or step is confirmed.
- **Prioritize structural work over arm churn.** Do not queue speculative micro-arms ahead of agreed structural
  upgrades or unresolved blockers. Before queuing an arm, state the exact question it settles, any confound (such as
  optimizer step scale across shapes, coupled code changes, or RNG drift from added parameters), and what decision
  changes on each outcome.
- An observation is not a fix request. Report it; change nothing until asked.
- Verify the risky assumption before building on it, with a small script, and report the numbers.
- Never discard a working state without isolating the cause of a problem.
- Measurement beats the docs. When a finding contradicts something written, correct it where the wrong claim lives.
- **Use judgment on rules and exceptions.** The rules here serve the work; where one does not fit a case, do what it is
  for and say so. A line elsewhere that breaks a rule is a defect to fix, not a precedent for breaking more. An
  exception covers *only* what it names (never generalize a one-off hold on one run's checkpoints into keeping failed
  arms), and never mechanically delete a reference checkpoint while active questions still need to probe it.

## Communication

The maintainer often works from a phone without the repo open and does not read `docs/HANDOVER.md`.

- **Self-contained, no bare IDs.** Every chat report carries everything needed to decide: the numbers, the mechanism,
  what changed, what is open, and your recommendation. Never refer to PLAN or FACTS entries only by ID (`A2`, `G11`,
  `D6`) — state what the question is, what changed or was decided, and why; IDs may follow in parentheses as pointers,
  never as the content. Put questions for the maintainer at the end on their own, each with your recommendation.
- **Plain prose, no hedging rituals.** State directions, signs, and comparisons plainly (e.g. "raise depthwise LR 5.7×",
  not tangled relative-step phrasing). Report Δ, the curve over steps, and where in `t` it sits; mention seed noise
  only where a decision actually hangs on a difference that small, once, plainly.
- **Full disclosure.** When implementing a design piece, state its exact parameterization, optimizer group, and bounds
  (e.g. "12 × 640 unbounded per-channel fallback weights", never just "long skips"). Follow explicit maintainer specs
  (metric names, wandb prefixes, eval subsets, interrupts) literally or push back *before* running — never substitute
  silently. Any rule break (such as touching the GPU during training) or known design defect must be disclosed in the
  next message to the maintainer and never dropped across compactions.

## Documentation

Each fact has one home. Before writing, find where it belongs; if it is already written, change it there.

| File | Holds | Rule |
|---|---|---|
| `README.md` | what the project is, layout, how to run | for a reader who has never seen the repo |
| `docs/SPEC.md` | the settled design, present tense | no history, no reasons, no numbers from runs |
| `docs/PLAN.md` | open questions, grouped | a question, how it would be settled, the state in a few lines; nothing closed, no diary |
| `docs/FACTS.md` | principles and gotchas: what has to be in mind before designing, running or reading anything | statements that hold until the code or data changes, each pointing to its evidence; no measurements, no history |
| `docs/log/` | one note per run or read, `YYYY-MM-DD-title.md` | full tables; written once (factual/numeric errors corrected in place) |
| `docs/topics/` | one doc per side quest: its question, design, reads and numbers | PLAN keeps the heading, one line of state and the link |
| `docs/archive/` | closed questions, one note per closure, `YYYY-MM-DD-title.md` | read for the reasons; never edited |
| `docs/HANDOVER.md` | for the next agent session, starting cold: where things stand, the runs, what waits, what is next | rewritten whenever the trunk, queue, or blockers change — never appended to or deferred across turns |
| `docs/REFERENCES.md`, `docs/references/` | sources and what each establishes; verbatim source material | |

How a question moves: found, it goes into PLAN. Measured, the numbers go to a log note, and PLAN's state cites it; a
principle or a gotcha the measurement teaches goes to FACTS, without the number. Grown past a screen, it becomes a
topic. Closed by the maintainer, it leaves PLAN in the same session, its conclusion and reason go into a new archive
note, and SPEC gets the result and only the result.

How to write them:

- Impersonal and in the present tense. No names, no "I", no account of who said what or when a session happened.
  What matters about a statement is its status, so mark that: *Decided*, *Measured*, *Hypothesis*, *Not wanted*.
  A date belongs on a measurement and on a decision, nowhere else.
- A number cites a script in `scripts/` or a run directory. Reusable probes live in `scripts/`; one-off checkpoint
  reads cite the checkpoint and exact formula, or commit a script when reused.
- One seed is one seed. Say how large a difference the comparison can resolve when a decision hangs on it.
- Do not narrate. A log note has what ran, the table and the read; it does not have the order things were tried in.
- When code or a config is removed, fix the references to it in the same commit.

## Code

- Every line earns its place against the task. No flags, branches, adapters, warnings or "just in case" scaffolding.
  When the shape is wrong, prefer deletion or a sharper boundary over accommodation.
- A switch exists for an open question in PLAN. When the question closes, the losing branch of the switch is deleted
  in the same change, and every caller is audited so no dead compute (such as unused FFTs or masks) stays in the hot
  path. The trunk carries the design plus the switches of questions still open, nothing else.
- One implementation of each thing. No parallel compiled and uncompiled paths, no second copy of a model
  construction or an encoder call in another script.
- No redundancy. A parameter another one absorbs (a bias beside a per-block offset), a norm on what is already
  normed, a script that repeats another, a dependency nothing imports, a type or config layer for a single choice:
  each is slop and is deleted, not tolerated. When a change makes something redundant, remove it in the same change.
- When a model invariant changes (stream scaling, skip shape, modulation rows, guidance path), update every probe and
  helper script that reads it in the same change.
- When a data layout changes, the data is migrated and the old layout is removed from the code. No side files, no
  reader that accepts both.
- Code holds no machine paths; scripts take them as arguments. Configs may hold them.
- Pure PyTorch. No HF Trainer, no Accelerate, no ai-toolkit.
- Boring and clear over clever; explicit domain concepts over generic plumbing. Comments for non-obvious maths,
  tensor-shape invariants and performance traps, never to narrate an operation.
- EmbeddingGemma 2 runs in bf16 or fp32, never fp16.
- Tests test behaviour, and assertions must be non-vacuous (e.g. a skip test must span at least one block, not an
  adjacent no-op). Change a test when the design changes, not to get back to green. Test what could break unnoticed,
  not every line: a test earns its place as code does.

## Experiments

- `main` is the trunk: what SPEC describes, and where every run that counts starts from.
- No confirmation runs. An arm level within the seed spread is decided on what it shows (cost, simplicity, a prior)
  or waits for a run that answers more than it; a second seed of the same comparison is not spent to firm it up.
- An arm that changes code lives on a branch `arm/<name>` and is committed *before* it runs so the commit is the run's
  exact record. An arm that is only a config runs from `main`.
- Work in the one checkout. No extra worktrees left behind; if one is needed to run an arm while the trunk moves,
  remove it when the run ends.
- When an arm is read, write its log note, then either bring it to the maintainer for merging or leave the branch as
  the record. Delete its config from `configs/` unless it is a reference other arms compare against; the run directory
  keeps the `config.toml` it ran with.
- `configs/` holds only configs that load on the current code and data.
- Checkpoints: an arm keeps none once it is scored and probed, unless something continues from it or the maintainer
  named it as an exception. A long run keeps its last. A checkpoint that no longer loads into the model is deleted
  (unless explicitly held as an exception, noted in HANDOVER).
- Logs are JSONL in the run directory, one object per line; wandb mirrors them (SPEC §8). The JSONL is the record.

## Commits and reviews

Agents own commits. One commit per coherent change: a design change, a probe and a doc correction are separate commits.
The subject says what changed; a body when intent or impact needs it. Pushing stays with the maintainer.

Match review weight to the risk instead of running a heavy subagent on every commit:
- **Trivial / mechanical changes** (dependency bumps, config edits, routine doc syncs, already-reviewed merges):
  self-verify with `git diff`, `git grep`, and `pytest` — no subagent.
- **Routine checks** (standard code diffs, probes, log tables): use a lighter subagent (`flash` / `flash_lite`).
- **In-depth / critical work** (new model math, optimizer or training-loop invariants, subtle mechanism reads, or design
  brainstorming): use `claude -p` via bash for cross-model review or collaboration.

## Running things

`uv sync` from the repo root. torch 2.15 comes from the PyTorch cu134 index. `usuitrack` is installed from PyPI
(`pyproject.toml`, `>=0.3.0`).

Scripts run from the repo root as `uv run python scripts/<name>.py ARGS`; the usage is in each docstring. They import
each other by module name (`from train import Config`).

A run streams to wandb (`wandb_project` in its config) with the entity and key from `$WANDB_ENTITY` and
`$WANDB_API_KEY`; `WANDB_MODE=offline` runs without the network. A run directory that exists is refused; one whose
`wandb.init` failed has to be deleted before rerunning.

The data lives outside the repo, in the directories the configs name. On the development machine these still carry
the project's first name, `tiny-dit` (archive, 2026-11-11).

The GPU (RTX 4070 Super, 12 GB) is shared with other jobs. Check `nvidia-smi` before launching, launch training in the
background under `systemd-inhibit --what=sleep:idle`, never in the foreground, and never run GPU tests, probes, or
benchmarks alongside an active training job (use `CUDA_VISIBLE_DEVICES=""` for CPU work, and instruct subagents not
to touch the GPU).

## Validation

```bash
uv run python -m pytest tests/
```

Tests marked `cuda` take gradients through flex_attention and need the GPU; without one they are skipped, and the
report says so. Keep pure-CPU tests (config parsing, scoring, optimizer routing/init-norm checks, model forward) out
of `cuda` markers so they always run even when the GPU is busy, and never treat a CPU-only pass as verification for
optimizer steps, CUDA backward, or compiled `no_grad` paths.

Work is not done because imports resolve or a smoke run descends. If validation could not run, say exactly what is
unverified. A report says what was verified, what was assumed, and what is still open.
