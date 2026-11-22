# RQ2.2: Ouro-1.4B, GRPO vs RLTT (starter branch from RQ2.1)

**Owner:** Akash · **Spec:** `designs_to_do/RQ2.2_ouro_grpo_vs_rltt.md` · **Branched from:** `rq2_1-qwen-grpo` (Vlad)

This branch has the shared trainer (`alc/rl/`), RQ2.2 configs, a run script and an RLTT skeleton.
Nothing here has been trained beyond smoke tests.

## Status of what you depend on
| Item | State |
|---|---|
| Shared trainer `alc/rl/` | ✅ built, unit-tested; smoke-tested with **Qwen and Ouro** |
| `configs/common/grpo_config.yaml` | ⚠️ **not frozen**. Changes only in the RQ2.1 G2 pilot; Vlad will mark it `ready` in the registry |
| Curriculum / val / memory knobs | ✅ shared in `configs/common/grpo_{sokoban,nestful}.yaml`; your configs inherit them unchanged |
| GRPO loss | ✅ `alc/rl/losses/grpo.py` |
| RLTT loss | ⬜ **yours**: `alc/rl/losses/rltt.py` is a skeleton (raises `NotImplementedError`); see its docstring |
| Ouro per-loop log-probs | ✅ `alc.rl.scoring.score_sequences(..., per_loop=True)` → `[4, T]`; matches `OuroEngine.logprobs(per_loop=True)`; each loop's loss reaches the LoRA (checked 2026-11-22) |

## Verified on Ouro (2026-11-22, A100)
- `ouro_sft`, d=4, gate off: one GRPO step (B=2, G=4) → rollouts, update (ratio 1, KL 0 at step 0, grad norm 0.85), val, checkpoint. 45 s, 9.3 GB peak.
- The saved Ouro RL checkpoint reloads with `load_policy(<dir>)` (the SFT parent is merged, then the RL adapter is loaded) and runs through RQ1 Eval A.

## Commands
```bash
conda activate alc     # or ~/miniconda3/envs/alc/bin/python; vendors: bash scripts/bootstrap_vendors.sh
# smoke (1 step, B=2, G=4); full-size step: add --set tasks_per_step=16 group_size=8
python experiments/rq2_2_ouro_grpo_rltt/scripts/run_rl.py --config experiments/rq2_2_ouro_grpo_rltt/configs/grpo_sokoban.yaml --smoke
python experiments/rq2_2_ouro_grpo_rltt/scripts/run_rl.py --config experiments/rq2_2_ouro_grpo_rltt/configs/rltt_sokoban.yaml --smoke   # after implementing RLTT
# full runs: drop --smoke; seeds: --seed 1; resume: --resume outputs/checkpoints/<run_id>_steps/step_XXXX
```
Logs go to `outputs/rq2_2_ouro_grpo_rltt/<run_id>/` (`train_log.jsonl`, `val_log.jsonl`, `rollouts.jsonl`), and checkpoints to `outputs/checkpoints/<run_id>`.
RQ2.1's `experiments/rq2_1_qwen_grpo/scripts/collect_results.py` and `analysis/` are templates for yours. Copy them; don't import them.

## Things to know / to do
1. **Ouro rollouts are sequential** (`batched_generation: auto` → off for Ouro), because left-padded batched generation with Ouro's recurrent KV cache hasn't been validated. Rough estimate: about 8 min of rollout per 128-episode step, so 200 steps would take more than a day. To try batching, run `--set batched_generation=true` and check that **greedy** actions match the sequential path on some val states before trusting it.
2. **RQ1 eval naming:** `run_eval_a.py` / `run_eval_b.py` (`canonical_condition`) name *any* Ouro adapter `ouro_d{depth}`. GRPO, RLTT and SFT results would collide in `episode_summary.csv` / `turn_type_summary.csv`. Use a separate `--results-dir` per checkpoint, or add a `--condition` flag with Umit.
3. **Fairness:** keep `grpo_config.yaml` and `grpo_{env}.yaml` unchanged. If memory forces different `rollout_batch_*` / `micro_batch_*` values on the A100, that's fine, since those only affect memory, not the update.
4. **Rollout budget** = steps × 16 × 8 episodes, matched with Qwen. Compare runs by episodes seen, not wall-clock.
5. KL is on the final loop only, for both methods (spec §3.2).
