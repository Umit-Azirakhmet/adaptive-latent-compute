# Sokoban Integration Diagnosis

**Scope:** Diagnose/fix RAGEN Sokoban before full RQ1 (no NESTful / Ouro-depth changes).  
**Model:** ByteDance/Ouro-1.4B on physical GPU 2 (`CUDA_VISIBLE_DEVICES=2`, logical `cuda:0`).  
**Date:** 2026-11-10  
**Artifacts:** `outputs/smoke/sokoban_diagnosis_final.json`, `outputs/smoke/sokoban.jsonl`, `scripts/diagnose_sokoban.py`

---

## Verdict

**No env / scoring / termination bugs.** Oracle BFS on the same seeds always reaches `info["success"]=True` (`boxes_on_target == num_boxes`).  
Initial **0/3 success** was a mix of (1) **format/prompt issues** (nested tags, example parroting, missing prefill/stop) and (2) **base Ouro planning limits**. After prompt/generation fixes: **valid-action rate = 1.0 at depths ≥ 2**, and **success > 0 on easy fixed puzzles** (best **0.50 at depth 2** on 6 one-/two-step seeds). Remaining misses are wrong-direction policies, not dead wiring.

---

## 1. What was inspected

| Piece | Path | Status vs RAGEN |
| --- | --- | --- |
| Env + reset/step/render | `third_party/RAGEN/ragen/env/sokoban/env.py` | Unmodified; loaded via `alc/sokoban/ragen_import.py` |
| Success flag | `info["success"] = boxes_on_target == num_boxes` | Matches upstream |
| Action IDs | `{1:Up, 2:Down, 3:Left, 4:Right}` | Matches `SokobanEnvConfig.action_lookup` |
| Instruction / `\|\|` / turns | `config/envs.yaml` SimpleSokoban + `agent_proxy` | Same action space & success; prompt lightly adapted for base models |
| Parse protocol | `ragen/llm_agent/ctx_manager.py` | Same tags / `\|\|`; plus nested-tag fallback + turn cap |
| Our rollout | `alc/sokoban/rollout.py` | Fixed (see §4) |

---

## 2. Env / observation / termination / scoring checks

### Oracle BFS (integration ground truth)

For seeds `{15,22,40,46,1,6}` with SimpleSokoban settings `(6×6, 1 box, search_depth=10)`:

| Seed | BFS length | Oracle actions | `oracle_success` |
| ---: | ---: | --- | --- |
| 15 | 1 | Right | True |
| 22 | 1 | Left | True |
| 40 | 1 | Up | True |
| 46 | 1 | Up | True |
| 1 | 2 | Up, Up | True |
| 6 | 2 | Right, Right | True |

Executing oracle actions updates `boxes_on_target` and sets `info["success"]=True`. Episode `done` from gym also fires on solve; rollout now stops on **`done or success`**.

### Observations

Text grid via `render_mode=text`, `observation_format=grid` (SimpleSokoban default). Symbols match `grid_lookup` / `grid_vocab`. Optional `grid_coord` ablation at depth 2 gave the **same** 0.50 success — spatial coords did not fix planning.

### Prior failing trajectories (before fixes)

From `outputs/smoke/sokoban.jsonl` (old runs):

1. **Parser miss on nested tags:** model emitted `<answer>I think… <answer>Right \|\| Right \|\| Up</answer>` and early code treated the turn as invalid → **0 actions**, obs never changed.
2. After nested-tag parse: model **parroted** the upstream example `Right \|\| Right \|\| Up` every turn (seed 0/1), so valid-action rate rose but success stayed 0 unless that sequence happened to solve.
3. Seed 2: prose inside `<answer>` (no action tokens) → format invalid.

Conclusion then: **format + example bias**, not broken `step`/`success`.

---

## 3. Bug vs planning

| Failure mode | Evidence | Class |
| --- | --- | --- |
| Empty / nested / prose answers | Early JSONL; depth-1 still emits `#` / HTML junk | **Integration / format** (fixed for d≥2) |
| Always `Right\|\|Right\|\|Up` | Matches official instruction example | **Prompt bias** (mitigated) |
| Always `Up` or always `Right` after fix | Solves only when oracle matches that latch | **Planning / base-model limit** |
| Seed 22 (`Left`) never solved | Across depths & obs formats | **Planning** |
| Oracle always succeeds | BFS + env step | **Not an env bug** |

---

## 4. Fixes applied (prompt / gen only; benchmark rules unchanged)

In `alc/sokoban/rollout.py` + configs/scripts:

1. **RAGEN-style `<answer>` prefill** + **`stop_strings=["</answer>"]`** (mirrors `ctx_manager` constrained decode).
2. **Nested / unclosed `<answer>` parsing** + strip non-actions; **`max_actions_per_turn`** (default **1** for base Ouro; RAGEN default is 2).
3. **Grid legend** + direction-balanced format demos (avoid single `Right\|\|Right\|\|Up` example).
4. **Stop episode on `success` as well as `done`**.
5. **FORMAT_PROMPT** uses `[your answer]` placeholder like RAGEN (not a concrete move in the format line).
6. Diagnostics: `scripts/diagnose_sokoban.py`.

Not changed: vendor RAGEN, NESTful, Ouro depth/`total_ut_steps` logic, success definition, action IDs, 6×6/1-box SimpleSokoban instance family.

**Recommended smoke/eval knobs:** `depth: 2`, `enable_think: false`, `use_answer_prefill: true`, `max_actions_per_turn: 1`.

---

## 5. Easy fixed-puzzle results (identical seeds, depths 1–4)

Seeds: `15, 22, 40, 46, 1, 6` (BFS length 1–2).  
Final prompt config: answer prefill, `max_actions_per_turn=1`, balanced format demos.

| Depth | Success rate | Valid-action rate | Mean steps | Mean turns | Mean latency (s) | Mean FLOPs (est.) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.00 | 0.00 | 0.00 | 5.00 | ~7.6* | ~1.75e12* |
| **2** | **0.50** | **1.00** | **3.17** | **3.17** | **2.24** | **2.10e12** |
| 3 | 0.00 | 1.00 | 5.00 | 5.00 | 4.30 | 5.28e12 |
| 4 | 0.33 | 1.00 | 3.83 | 3.83 | 3.96 | 5.22e12 |

\*Depth 1 from the same harness earlier in this session (format collapse); depths 2–4 from `sokoban_diagnosis_final.json`.

### Per-seed (final, depth 2)

| Seed | Oracle | Model actions | Success |
| ---: | --- | --- | --- |
| 15 | Right | Up×5 | No |
| 22 | Left | Up×5 | No |
| 40 | Up | Up | **Yes** |
| 46 | Up | Up | **Yes** |
| 1 | Up, Up | Up, Up | **Yes** |
| 6 | Right, Right | Up×5 | No |

Depth 4 instead latches onto **Right**, solving 15 and 6 only. Depth 3 stays format-valid but never matches oracle on this set.

Smoke (`configs/smoke_sokoban.yaml`, seeds `[15,22,1,6]`, depth 2): success on seed 1; valid-action rate 1.0 — see `outputs/smoke/sokoban.summary.json`.

---

## 6. FLOPs note

`flops_kind=estimate` via `alc/ouro/flops.py`:  
\(2 \cdot N \cdot (d/d_{\max}) \cdot T\) with \(N=1.4\times10^9\), \(d_{\max}=4\). Not hardware counters (`docs/FLOPS.md`).

---

## 7. Recommendations for RQ1

1. Treat Sokoban wiring as **ready**: use official success flag; log valid-action rate separately from success.
2. Prefer **depth 2** for base Ouro format+easy-puzzle competence; **do not use depth 1** (format collapse, same pattern as NESTful).
3. Keep **answer prefill + `</answer>` stop + max 1 action/turn** for untuned Ouro.
4. Expect **low success on harder / Left-heavy seeds** until RL or a stronger policy — that is model skill, not a scorer bug.
5. For full RQ1, freeze seeds (include easy + harder), report **success, valid-action rate, steps, latency, FLOPs** as in the table above.

---

## 8. Reproduce

```bash
conda activate alc
cd /path/to/adaptive-latent-compute
CUDA_VISIBLE_DEVICES=2 python -u scripts/diagnose_sokoban.py \
  --device cuda:0 --seeds 15,22,40,46,1,6 --depths 1,2,3,4 \
  --max-actions-per-turn 1 --out outputs/smoke/sokoban_diagnosis.json
CUDA_VISIBLE_DEVICES=2 python -u scripts/smoke_sokoban.py --device cuda:0
```
