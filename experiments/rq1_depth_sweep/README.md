# RQ1 fixed-depth sweep — what was done and how

**Branch:** `rq1-fixed-depth` (same tip as `stage0-common-setup`; no rename)  
**Spec:** `designs_to_do/RQ1_depth_sweep.md`  
**Shared protocol:** `designs_to_do/01_common_setup.md` §1–9, decisions D0–D20 (+ D21–D23 for RQ1)  
---

## 1. Question

**RQ1:** Where along multi-turn agent trajectories does extra recurrent depth help?

**H1:** Gains concentrate on a minority of turn types (planning / dependency / recovery); routine turns are already correct at low depth.

**Refuted if** the accuracy gain \(d=1\to 4\) is roughly the same across all turn types.

---

## 2. Models and paths

| Role | Name | Path |
|------|------|------|
| Looped base | Ouro-1.4B | `/backup/users/achowd10/models/base/Ouro-1.4B` |
| Dense base | Qwen3-1.7B-Base | `/backup/users/achowd10/models/base/Qwen3-1.7B-Base` |
| LoRA SFT | `ouro_sft` | `/backup/users/achowd10/models/adapters/ouro_sft` |
| LoRA SFT | `qwen_sft` | `/backup/users/achowd10/models/adapters/qwen_sft` |

Loaded only via `alc.models.load_policy(name, depth=…, exit_threshold=…)`.  
Machine override: gitignored `configs/common/paths_3090.yaml` (`ALC_MODEL_ROOT=/backup/users/achowd10/models`).  
`HF_HUB_OFFLINE=1`, bf16, **HF only** (no vLLM). Adapters are read-only.

---

## 3. Conditions (§2)

| Condition name | Policy | Setting |
|----------------|--------|---------|
| `ouro_d1` … `ouro_d4` | `ouro_sft` | `set_depth(d)`, gate off (`exit_threshold=1.0`) |
| `ouro_gate_{0.3,0.5,0.7,0.9}` | `ouro_sft` | `set_depth(4, exit_threshold=τ)` |
| `qwen` | `qwen_sft` | dense (depth ignored) |
| `*_constrained` | same | Eval A secondary view only |

Decoding: **greedy**, same prompts/stoppers/max tokens as G1  
(Sokoban: 16 tokens + `<answer>` prefill; NESTful interactive: 128 + first complete JSON / `<|im_end|>`).

**Compute (Stage 0 D3):** under the HF gate, all loops still execute → FLOPs use *executed* loops; \(C_{\mathrm{compute}}\) uses *realized* loops/token.

---

## 4. Eval sets (test split)

Frozen `configs/common/eval_splits.yaml`:

| Env | Instances |
|-----|-----------|
| Sokoban | First **300** test seeds per difficulty (easy / medium / hard) |
| NESTful interactive | Full test split, buckets **2 / 3 / 4+** |

Written to `results/rq1_eval_sets.csv`.

---

## 5. What was run (pipeline order)

### 5.1 Evaluation B — per-turn, identical states (core of RQ1)

**Build once** (`run_eval_b.py --build-states`):

1. Walk each instance’s **reference path** (Sokoban BFS solver / NESTful gold sequence).
2. Add **§5 perturbations** for recovery turns (Sokoban: valid non-optimal still-solvable move; NESTful: gold call with one wrong arg + real feedback).
3. Label turn type; bucket position early/middle/late by thirds of reference length.
4. Save prompts + checker snapshots → `outputs/rq1_depth_sweep/eval_b_states.jsonl`.

**Built set:** 10 248 states (Sokoban recovery 867, NESTful recovery 370; both ≥ 300).

**Score** (one greedy action per state per condition):  
`ouro_d1..4`, `qwen`, `ouro_gate_*` → `outputs/rq1_depth_sweep/rq1_turns.jsonl`  
Summary → `results/turn_type_summary.csv`  
Prompt hashes asserted from the saved message lists (byte-identical prompts across conditions).

**Status:** Eval B **complete** for all nine conditions above.

### 5.2 Oracle labels (§5)

`build_oracle_labels.py` over Eval B `ouro_d1..4` turns:

- `oracle_depth` = smallest \(d\in\{1..4\}\) correct, else `"none"`
- Full `correct_at_depth: [b1,b2,b3,b4]`
- Non-monotonic rates → `results/rq1_nonmonotonic.csv`

**Status:** `results/oracle_labels_v1.jsonl` written (~10 225 labels).

### 5.3 Evaluation A — full episodes

`run_eval_a.py` (thin generalization of `eval_g1.py` + `alc.rollout.run_episode`):

- Main: unconstrained `ouro_d*` / gate / `qwen` on all eval-set env×difficulty cells  
- Secondary: `--constrained` (NESTful JSON schema; Sokoban `Up|Down|Left|Right` regex via D21)  
- Official: `--official-nestful` (`alc.nestful.official_eval`, separate metric family)

Raw → `outputs/rq1_depth_sweep/rq1_episodes.jsonl`  
Summaries → `results/episode_summary.csv` (+ per-cell `eval_a_*.json`)

**Status (as of last check):** unconstrained **`ouro_d1` and `ouro_d2` full**; **`ouro_d3` Sokoban done**, then the pipeline **crashed** starting NESTful for `ouro_d3` (`TypeError: keys must be str… not tuple` while JSON-logging a turn). So:

- No `ouro_d4` / `qwen` / gate / constrained / official Eval A yet in the summary CSV  
- Constrained “valid-format vs depth” panel is empty because those runs never started  

Bootstrap CIs: reused G1 `bootstrap_ci` (**n = 2000**, seed 0).

---

## 6. Analysis and report

| Piece | Path |
|-------|------|
| Tables | `analysis/make_tables.py` → `report/tables/rq1_*.tex` |
| Figures | `analysis/make_figures.py` → `report/figures/rq1_*.{pdf,png}` (§9 stems) |
| Notebook | `analysis/rq1_results.ipynb` (reads `results/`; H1/G3 verdict cell) |
| Report | `report/rq1_depth_sweep_report.tex` → `rq1_depth_sweep_report.pdf` |
| Deviations | `results/deviations.yaml` (+ D21–D23 in common-setup `DECISIONS.md`) |

§6.1 gate-loops-by-turn-type figure is wired; §6.2 logit-lens was **deferred**.

---

## 7. Layout (§8)

```
experiments/rq1_depth_sweep/
  configs/          # eval_a_*, eval_b_*, constrained_*
  scripts/          # run_eval_a.py, run_eval_b.py, build_oracle_labels.py
  analysis/         # make_tables.py, make_figures.py, rq1_results.ipynb
  results/          # summaries + oracle (committed-friendly)
  report/           # TeX + figures/tables PDF
outputs/rq1_depth_sweep/   # raw JSONL (gitignored)
```

---

## 8. How to (re)run

```bash
export ALC_PATHS=configs/common/paths_3090.yaml
export HF_HUB_OFFLINE=1
export PYTHONPATH=.
# PYTHON: env with torch/transformers/peft/gym (e.g. conda fdb) + pip install -e .

# Eval B states (once)
python experiments/rq1_depth_sweep/scripts/run_eval_b.py --build-states

# Eval B conditions
for d in 1 2 3 4; do
  python experiments/rq1_depth_sweep/scripts/run_eval_b.py --policy ouro_sft --depth $d
done
python experiments/rq1_depth_sweep/scripts/run_eval_b.py --policy qwen_sft
for t in 0.3 0.5 0.7 0.9; do
  python experiments/rq1_depth_sweep/scripts/run_eval_b.py --policy ouro_sft --depth 4 --exit-threshold $t
done

python experiments/rq1_depth_sweep/scripts/build_oracle_labels.py

# Eval A (example)
python experiments/rq1_depth_sweep/scripts/run_eval_a.py --policy ouro_sft --depth 4 --env all
python experiments/rq1_depth_sweep/scripts/run_eval_a.py --policy ouro_sft --depth 4 --constrained --env all
python experiments/rq1_depth_sweep/scripts/run_eval_a.py --policy ouro_sft --depth 4 --official-nestful

python experiments/rq1_depth_sweep/analysis/make_tables.py
python experiments/rq1_depth_sweep/analysis/make_figures.py
```

Stage 4 re-use: pass `--policy /path/to/best_ouro` (or registered name) into the same scripts.

---

## 9. Reuse vs new code

**Reused (frozen alc):** `load_policy`, `set_depth` + gate logging, `run_episode` / G1 loop, Sokoban & NESTful envs, checkers + perturbations, turn labeler, FLOPs / \(C_{\mathrm{compute}}\), NESTful constrained + official eval, stoppers/sandbox, frozen splits, G1 `bootstrap_ci`, Stage 0 figure style.

**New:** everything under `experiments/rq1_depth_sweep/`, plus backward-compatible Sokoban constrained schema in `alc/constrained/` (D21). Eval B prompt rebuild helpers live **inside** `run_eval_b.py`.

---

## 10. Notable deviations

See `results/deviations.yaml`. Short list:

- Branch kept as `rq1-fixed-depth`
- HF only (no vLLM)
- No overnight/preflight/manifest harness
- First full sweep ran on **A100** (logged per row), not 3090
- Eval B scoring uses saved messages + cached solvers (same judgments, faster)
- Logit-lens (§6.2) skipped
