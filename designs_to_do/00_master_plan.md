# 00 — Master Plan: Structure, Dependencies, Owners, Schedule

**Project:** Learning When and Where to Think: RL for Adaptive Latent Computation in Looped LM Agents
**Team:** Umit Azirakhmet · Vlad Pavlovich · Akash Chowdhury
**Repo:** `Umit-Azirakhmet/adaptive-latent-compute` (package `alc`)
**Window:** ~4 weeks (Nov 12 – Dec 9, 2026). Shift the dates to match the report deadline.
**Models:** Ouro-1.4B (looped) and Qwen3-1.7B (dense) only.
**Hardware:** 1× A100 **and** up to 2× RTX 3090 (24 GB, shared machine; never more than 2 at once). See §5.

---

## 1. Current status (Nov 12)

Umit's Task A work (3 commits, Nov 8–10) covers most of the Ouro side of Stage 0. Details are in `01_common_setup.md` §0.

| Stage 0 item | Status |
|---|---|
| Ouro fixed-depth inference (`OuroEngine`, `set_depth`, verified by layer-forward counts) | ✅ done |
| Sokoban (RAGEN, verl-free import) | ✅ easy level only; medium/hard + frozen splits missing |
| NESTful official (single-shot) + interactive (multi-turn, real execution) | ✅ done |
| JSONL turn logging | ✅ done; a few fields to add |
| Constrained decoding (optional) | ✅ done; policy decided in `01` §4.3 |
| FLOPs accounting | 🔴 formula is 4× too low; must fix |
| Known bugs (array stopper, config override, SIGALRM) | 🔴 to fix |
| Exit-gate mode, per-loop log-probs, first-loop state | ⚪ to build |
| Qwen engine (same interface) | ⚪ to build |
| Per-turn checker, reference paths, perturbed states, turn-type labeler | ⚪ to build |
| SFT expert data + SFT script | ⚪ to build |
| GRPO trainer | ⚪ to build (Vlad, in parallel) |

**Nothing needs to be redone.** We build on the existing repo. The pilot results (n = 3–10) are sanity checks only: base Ouro is near 0% on NESTful and latches onto one direction in Sokoban. That confirms the **SFT warm-up is required** before RL.

---

## 2. Repository and folder structure (everyone follows this)

```
adaptive-latent-compute/
├── alc/                         SHARED LIBRARY (Stage 0). The only code studies may import.
│   ├── ouro/                    OuroEngine (depth, gate mode, per-loop log-probs, first-loop state), flops.py
│   ├── qwen/                    QwenEngine (same interface; depth ignored)          [new]
│   ├── nestful/                 official + interactive pipelines, executor
│   ├── sokoban/                 RAGEN import, rollout, difficulty levels             [extend]
│   ├── checker/                 per-turn correctness, reference paths, perturbed states [new]
│   ├── turns/                   turn-type labeler                                    [new]
│   ├── constrained/             lm-format-enforcer glue (optional)
│   ├── jsonlog/                 TurnRecord / EpisodeRecord logging                   [extend]
│   ├── sft/                     SFT data builders + SFT trainer                      [new]
│   ├── rl/                      GRPO trainer, losses/{grpo,rltt}.py                  [new: Vlad + Akash]
│   ├── controller/              depth controller (RQ3/RQ4)                            [new: Akash]
│   ├── multiagent/              planner/executor/validator loop + shared budget      [new: Akash]
│   └── interfaces/              Protocols / ABCs (existing stubs, filled in)
├── configs/common/              shared configs (eval splits, grpo_config.yaml, sft.yaml)
├── docs/plans/                  THE 7 PLAN FILES (this file and the six others)
├── tex/refs.bib                 one shared bibliography for all reports and the paper
├── artifacts/registry.yaml      cross-study hand-offs (checkpoints, label files, configs) + status (Appendix A.7)
├── experiments/
│   ├── common_setup/            Stage 0–1 report: infrastructure, verification, SFT    (Akash)
│   ├── rq1_depth_sweep/         RQ1                                                    (Umit)
│   ├── rq2_1_qwen_grpo/         RQ2.1                                                  (Vlad)
│   ├── rq2_2_ouro_grpo_rltt/    RQ2.2                                                  (Akash)
│   ├── rq3_depth_controller/    RQ3                                                    (Akash)
│   └── rq4_multiagent_budget/   RQ4                                                    (Akash)
├── paper/                       final paper; reuses figures from experiments/*/report/figures
└── outputs/                     GITIGNORED: raw logs, checkpoints, SFT data (shared disk)
```

**Inside every study folder:**
```
experiments/<study>/
├── README.md       owner, inputs (from registry), outputs, exact commands
├── configs/        one YAML per run
├── scripts/        run_*.py entry points
├── analysis/       make_figures.py, make_tables.py → report/figures, report/tables
├── results/        small committed outputs (summaries, label files, hand-offs)
└── report/         this study's own LaTeX report → <study>_report.pdf
    ├── main.tex    uses the shared preamble (Appendix A.3)
    ├── sections/   00_summary … 08_reproducibility, A_appendix (edit these)
    ├── figures/    generated only by analysis/ (PDF + PNG)
    └── tables/     generated only by analysis/ (bare booktabs tabulars)
```

**Rules**
1. **Study folders never import from each other.** Shared code goes in `alc/`. Hand-offs go through files listed in `artifacts/registry.yaml`. Mark an item `status: ready` when it's done.
2. **One config file per run**, run id `rq{n}_{model}_{method}_{env}_{difficulty}_s{seed}`.
3. **Raw logs and checkpoints go in `outputs/`** (gitignored). Only small summaries go in `results/`.
4. **Figures and tables are generated, never hand-made**, by `analysis/` scripts. Use the colour table in Appendix A.4 so every report matches: Ouro depths use one blue ramp, Qwen is always grey, GRPO orange, RLTT aqua, and the RL controller violet.
5. **Each owner keeps their own report compiling at all times**, and commits the compiled `<study>_report.pdf` so everyone can read it.

---

## 3. LaTeX research reports (one per study, per owner)

| Report | Folder | Owner | PDF |
|---|---|---|---|
| Common setup + SFT | `experiments/common_setup/report` | Akash | `common_setup_report.pdf` |
| RQ1 | `experiments/rq1_depth_sweep/report` | Umit | `rq1_depth_sweep_report.pdf` |
| RQ2.1 | `experiments/rq2_1_qwen_grpo/report` | Vlad | `rq2_1_qwen_grpo_report.pdf` |
| RQ2.2 | `experiments/rq2_2_ouro_grpo_rltt/report` | Akash | `rq2_2_ouro_grpo_rltt_report.pdf` |
| RQ3 | `experiments/rq3_depth_controller/report` | Akash | `rq3_depth_controller_report.pdf` |
| RQ4 | `experiments/rq4_multiagent_budget/report` | Akash | `rq4_multiagent_budget_report.pdf` |
| Paper | `paper/` | All | `alc_paper.pdf` |

**Every report has the same sections**, so they merge into the paper easily:
`Summary · Question & hypothesis · Setup · Data & eval sets · Method & training details (hyperparameter tables, compute used) · Results (figures + tables) · Analysis · Deviations from plan · Reproducibility (commit, configs, seeds, GPU-hours) · Appendix (extra plots, prompts, dated run log)`.

**How to write the report and make figures:** see the **Appendix** at the end of this file.

**Build:** `cd experiments/<study>/report && latexmk -pdf main.tex` (or Overleaf). All citations come from `tex/refs.bib` (add new ones there, not in per-report files).

**Write as you go:** update the report after each run (at minimum, the run log in the appendix and the deviations table). Don't save it all for week 4.

---

## 4. Dependency map

```
STAGE 0 — Shared infrastructure, in alc/ (Akash leads; builds on Umit's Task A)
  0a Sokoban difficulty levels + frozen splits; NESTful splits
  0b Per-turn checker, reference paths, perturbed states, turn-type labeler
  0c GRPO trainer, model-agnostic (Vlad — IN PARALLEL, against the agreed interface)
  0d OuroEngine extensions: gate mode, per-loop log-probs, first-loop state; QwenEngine
  0e FLOPs fix + compute counter; logging fields
  0f SFT expert data (solver trajectories + NESTful gold replays) + SFT script
        │
STAGE 1 — SFT warm-up (same data and recipe for both models)
  1a Qwen SFT [Vlad, 3090 #1]       1b Ouro SFT @ d=4 [Akash, A100]
        │
        ├────────────────────────────────┐
STAGE 2 — RQ1 sweep on SFT models        STAGE 3 — RQ2 RL training
  [Umit, 3090 #2]                          3a Qwen GRPO [Vlad, 3090 #1]   ← pilot validates the trainer
  → oracle labels v1, gate curves          3b Ouro GRPO [Akash, A100]  ┐ start after
                                           3c Ouro RLTT [Akash, A100]  ┘ 3a's pilot passes
        │                                         │
        │                        pick best Ouro checkpoint [Akash]
        │                                         │
        │                   STAGE 4 — RQ1 re-sweep on best_ouro
        │                     [Akash, using the RQ1 scripts] → oracle labels v2
        └──────────────────┬──────────────────────┘
STAGE 5 — RQ3 depth controller [Akash, A100]  (labels v2; fall back to v1)
        │
STAGE 6 — RQ4 multi-agent budget [Akash, A100 or a free 3090]
```

### Interfaces to agree on by day 2 (Gate G0)

| Interface | Used by | Shape |
|---|---|---|
| Policy engine | everyone | `generate(context, depth=None, gen_cfg) → InferenceResult`; `logprobs(context, action, depth=None, per_loop=False)`; `first_loop_state(context)` (Ouro only) |
| Environment | everyone | `reset(seed, difficulty) → obs`; `step(action_text) → obs, reward, done, info{valid, success, turn_type}` |
| Checker | RQ1, RQ3, RQ4 | `is_correct(state, action)`, `reference_path(instance)`, `perturbed_states(instance)` |
| Trainer | RQ2.1, RQ2.2, RQ3 | Takes a policy engine + env + reward fn + a **pluggable loss** (GRPO default; RLTT plug-in) |
| Logging | everyone | `TurnRecord` / `EpisodeRecord` schema in `01` §9 |

**Fairness rule:** Qwen GRPO and Ouro GRPO use the **same trainer code, rewards, data and hyperparameters**. RLTT changes only the loss plug-in.

---

## 5. Hardware and GPU plan

| GPU | Main use | Owner |
|---|---|---|
| **A100 ×1** | Ouro SFT, Ouro GRPO + RLTT (depth-4 rollouts are the heaviest jobs), RQ3 λ sweep, RQ4 | Akash |
| **RTX 3090 #1** | Qwen SFT + Qwen GRPO | Vlad |
| **RTX 3090 #2** | RQ1 sweeps (inference), RQ1 re-sweep, then spare capacity for RQ3/RQ4 runs | Umit, then Akash |

- A 1.4–1.7B model with LoRA RL fits in 24 GB with bf16 and gradient checkpointing (RTX 3090 supports bf16).
- **Matched comparisons are matched on rollout count, not wall-clock**, so different GPUs don't bias RQ2.
- **Latency is only compared within one GPU type.** Log the `gpu` field on every record. The final latency/compute table is re-measured on the A100 for every model.
- **Fallback:** if the 3090s aren't free, run everything on the A100 in this priority order: SFT → RQ1 → Qwen GRPO pilot → Ouro/Qwen GRPO + RLTT → RQ1 re-sweep → RQ3 → RQ4.

---

## 6. What can run in parallel

| Week | Umit | Vlad | Akash |
|---|---|---|---|
| 1 (Nov 12–18) | Help on 0a/0b (splits, checker, turn labels) if available; RQ1 scripts on `ouro_base` | GRPO trainer against the interface; Qwen engine checks; Qwen SFT | **Stage 0** (fixes, engine extensions, FLOPs, SFT data + script); Ouro SFT; common-setup report |
| 2 (Nov 19–25) | RQ1 sweeps on SFT models; RQ1 report | Qwen GRPO pilot (G2) → full runs; RQ2.1 report | RLTT plug-in; Ouro GRPO + RLTT runs; RQ3 controller code |
| 3 (Nov 26–Dec 2) | RQ1 analysis + figures; per-turn analyses | Qwen eval, stability analysis | Pick `best_ouro`, re-sweep (labels v2), RQ3 runs |
| 4 (Dec 3–9) | Report polish; paper RQ1 section | Paper RQ2.1 section, dense comparison | RQ3 finish, RQ4 runs; paper RQ2.2/3/4 sections |

---

## 7. How results feed each other

| Result | Feeds into | Decision it drives |
|---|---|---|
| SFT success (Stage 1) | Everything | If ≈0% on easy tasks: more SFT data or easier settings before any RL |
| RQ1 depth curves | RQ3 | If depth makes no difference anywhere, RQ3 has nothing to learn, so report RQ1/RQ2 only |
| RQ1 gate results | RQ3 baselines | Reused directly if the RQ3 backbone is `ouro_sft` |
| RQ1 oracle labels v1 | RQ3 (fallback) | Supervised baseline and evaluation if v2 isn't ready |
| Qwen GRPO pilot | RQ2.2 | Ouro runs start only after the trainer improves Qwen on easy Sokoban |
| RQ2.2 GRPO vs RLTT | RQ3, RQ4 | Best checkpoint becomes the frozen backbone |
| RQ2.2 post-RL depth sweep | RQ3 | Shows whether RL changed which depths are needed |
| Oracle labels v2 | RQ3 | Main labels for the supervised baseline and depth-correlation eval |
| RQ3 controller | RQ4 | Same MLP with a role embedding added |

---

## 8. Decision gates

| Gate | When | Pass condition | If it fails |
|---|---|---|---|
| **G0** Interfaces | Nov 13 | §4 interfaces written down in `alc/interfaces/` | Fix before further coding |
| **G1** SFT works | ~Nov 18 | Both SFT models > 5–10% success on easy Sokoban and 2-call NESTful, at d=4 for Ouro | More SFT data/epochs, or easier settings |
| **G2** Trainer works | ~Nov 21 | Qwen GRPO pilot: reward rises within ~50 steps on easy Sokoban | Debug before spending Ouro GPU time |
| **G3** Depth matters | ~Nov 24 | RQ1 shows a clear d=1 vs d=4 gap on some turn types | Keep RQ3 short, as a negative result |
| **G4** Ouro RL stable | ~Nov 30 | GRPO or RLTT improves over `ouro_sft` | Report the instability analysis; RQ3 uses `ouro_sft` |
| **G5** RQ3 on time | ~Dec 4 | Controller curves for ≥ 3 λ values | Per-episode depth fallback; RQ4 becomes future work |

---

## 9. Cross-study comparisons for the paper

| Comparison | Uses | Question answered |
|---|---|---|
| Ouro d=1..4 vs Qwen (SFT, frozen) | RQ1 | Where does depth help? Looped vs dense before RL |
| Qwen GRPO vs Ouro GRPO | RQ2.1 vs RQ2.2 | Does the same RL recipe help looped and dense models equally? |
| Ouro GRPO vs Ouro RLTT | RQ2.2 | Does loop-aware credit matter in multi-turn settings? |
| Depth curves before vs after RL | RQ1 vs RQ2.2 | Does RL change which depths are needed? |
| Learned controller vs fixed / gate / uncertainty / supervised / oracle | RQ3 (+ RQ1 gate) | Does reward-trained allocation beat heuristics at matched compute? |
| Single agent vs 3-role team at matched compute | RQ3 vs RQ4 | Is splitting into roles worth it, and who gets the compute? |
| All results on one success-vs-FLOPs plot | All | Summary figure, with Qwen as a reference point |

---

## 10. Shared conventions

- **Logging:** one W&B project (or similar), run names as in §2.
- **Results schema:** `01_common_setup.md` §9.
- **Splits:** frozen in Stage 0 (`configs/common/eval_splits.yaml`); never changed afterwards.
- **Seeds:** 3 training seeds for headline RL results if GPU allows; otherwise 1 seed plus bootstrap CIs over test instances, stated as a limitation.
- **Test set:** final numbers only. All tuning uses val.

---

## Appendix — Writing your LaTeX report and figures

### A.1 Report folder

Each owner keeps one report in their own study folder:
```
experiments/<study>/report/
├── main.tex
├── sections/     one .tex file per section (below)
├── figures/      PDF figures made by your analysis scripts
└── tables/       .tex tables made by your analysis scripts
```
Build with `latexmk -pdf main.tex` (or upload the folder to Overleaf). Commit the compiled PDF as `<study>_report.pdf` so everyone can read it.

### A.2 Sections (same order in every report)

1. **Summary:** what was run, the headline numbers, whether the hypothesis holds (write last)
2. **Question and hypothesis:** copied from the plan
3. **Setup:** models, environments, depth settings, GPU (only what differs from the common setup)
4. **Data:** splits, seeds, instance counts
5. **Method and training details:** hyperparameter table with the values *actually used*, rewards, compute used (GPU type, GPU-hours)
6. **Results:** the figures and tables from your plan file's *Report checklist*, each with 2–3 sentences
7. **Analysis:** is the hypothesis supported? Effect sizes with 95% CIs; surprises
8. **Deviations from the plan:** planned / done / why
9. **Reproducibility:** git commit, config files, commands, seeds
10. **Appendix:** extra plots, prompt examples, a dated run log

### A.3 Minimal template

Use the same preamble everywhere so the reports merge into the paper cleanly:
```latex
\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,xcolor,caption,subcaption}
\usepackage[numbers]{natbib}
\usepackage[colorlinks=true,citecolor=blue,linkcolor=blue]{hyperref}
\newcommand{\Ccomp}{C_{\text{compute}}}
\newcommand{\Rtask}{R_{\text{task}}}
\title{RQ1: Where does extra recurrent depth help?}   % your study
\author{Umit Azirakhmet}                              % owner
\begin{document}
\maketitle
\input{sections/00_summary}   % … one \input per section
\bibliographystyle{plainnat}
\bibliography{refs}           % one shared refs.bib in the repo's tex/ folder
\end{document}
```

### A.4 Figures and plots

- **Make every figure with a script** (`experiments/<study>/analysis/make_figures.py`) from the logged results. Never edit figures by hand, so they can be regenerated when results change.
- **Save as PDF** to `report/figures/<name>.pdf` (vector, sharp in the paper), plus a PNG for slides. Use the figure names listed in your plan's Report checklist.
- **Size for the paper:** about 3.4 × 2.4 in for one column, 7 × 2.6 in for full width; font size about 8–9 pt.
- **Same colours in every report** (colour follows the model/method, never its position):

| Entity | Colour |
|---|---|
| Ouro d=1 / 2 / 3 / 4 | `#86B6EF` / `#3987E5` / `#256ABF` / `#104281` (light → dark blue) |
| Qwen3-1.7B | `#52514E` grey, dashed line |
| GRPO | `#EB6834` orange |
| RLTT | `#1BAF7A` aqua |
| Ouro exit gate | `#EDA100` yellow |
| Uncertainty rule | `#008300` green |
| Supervised controller | `#E34948` red |
| RL controller (ours) | `#6250D6` violet |
| Oracle | black, dotted |

- **One y-axis per plot.** Different quantities (e.g. reward and entropy) go in separate panels.
- **Always label axes with units** (e.g. "Success rate", "C_compute", "FLOPs per episode"). Add a legend when there are ≥ 2 lines, and show error bars or shaded 95% CIs where you have them.

### A.5 Which plots each study needs

| Study | Must-have figures |
|---|---|
| Common setup | Depth verification (layer passes / latency vs d); SFT loss; success before vs after SFT |
| RQ1 | Success vs depth (+ Qwen line); per-turn accuracy by turn type vs depth; valid-format rate vs depth; gate success vs compute |
| RQ2.1 | Learning curve (success vs episodes); stability panels (reward variance, entropy, grad norm, KL) |
| RQ2.2 | GRPO vs RLTT vs Qwen learning curves; per-loop accuracy; success vs depth before/after RL |
| RQ3 | **Success vs compute curves** (all depth policies); chosen depth by turn type; chosen vs oracle depth |
| RQ4 | Team success vs compute per condition; budget share per role; validator confusion matrix |

### A.6 Tables

Generate tables from results too (e.g. pandas `df.to_latex(index=False)`), save them to `report/tables/<name>.tex`, and include them with `\input{tables/<name>}`. Use `booktabs` rules (`\toprule`, `\midrule`, `\bottomrule`). Report means with 95% CIs, and keep 3 significant digits.

### A.7 Hand-off registry (`artifacts/registry.yaml`)

A plain list of everything one study gives another. Add an entry when you plan an artifact, and set `status: ready` when it's done:
```yaml
ouro_sft:          {owner: Akash, path: outputs/checkpoints/ouro_sft, status: planned}
qwen_sft:          {owner: Vlad,  path: outputs/checkpoints/qwen_sft, status: planned}
grpo_config:       {owner: Vlad,  path: configs/common/grpo_config.yaml, status: planned}
oracle_labels_v1:  {owner: Umit,  path: experiments/rq1_depth_sweep/results/oracle_labels_v1.jsonl, status: planned}
best_ouro:         {owner: Akash, path: null, status: planned}
oracle_labels_v2:  {owner: Akash, path: experiments/rq2_2_ouro_grpo_rltt/results/oracle_labels_v2.jsonl, status: planned}
controller_rq3:    {owner: Akash, path: experiments/rq3_depth_controller/results/controller_rq3.pt, status: planned}
```

