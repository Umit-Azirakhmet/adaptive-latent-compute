# RQ2.1: Dense baseline, Qwen3-1.7B + GRPO

**Owner:** Vlad · **Spec:** `designs_to_do/RQ2.1_qwen_grpo.md` · **Shared trainer:** `alc/rl/` (also used by RQ2.2)

## Inputs (from `artifacts/registry.yaml`)
- `qwen_sft`: SFT starting point and KL reference
- `eval_splits`: frozen val/test splits
- RQ1 harness (`experiments/rq1_depth_sweep/scripts/run_eval_{a,b}.py`, called as subprocesses) for test evaluation

## Design choices (see `alc/rl/*` docstrings)
| Item | Choice |
|---|---|
| LoRA | **Merged SFT + new adapter.** `qwen_sft` is merged into the base, then a fresh LoRA (r=16, α=32, all attn+MLP proj, B=0) is trained on top. The reference is the same network with the RL adapter disabled, so the reference is exactly SFT and needs no second model copy. |
| Checkpoint | RL adapter + `ALC_CARD.json` with `parent_adapter`; `load_policy(<dir>)` merges the parent first. |
| Advantage | Episode-level `(R − mean)/(std + 1e-6)` (unbiased std), zero-variance groups dropped and logged. |
| Loss | PPO-clip on action tokens only + β·KL (k3 estimator), token mean over the whole step (micro-batching doesn't change the update). |
| On-policy | `ppo_epochs=1`, `num_minibatches=1`: ratio ≡ 1, so the old-policy forward is skipped. Dropout is 0. |
| Sampling | temperature 1, top_k 0, top_p 1, passed explicitly so the model's `generation_config` defaults can't change π. |
| Rollouts | Batched, left-padded `generate` across all live episodes; each row is cut exactly where it would have stopped alone. Ouro defaults to sequential (`batched_generation: auto`). |
| Rewards | `alc/rl/rewards.py`, RQ2.1 §3 values; every component logged. Env-native rewards (RAGEN −1) are not used. |
| Curriculum | `alc/rl/curriculum.py`; Sokoban easy+medium phase is 50/50 (not specified in the plan). |

## Commands
```bash
conda activate alc        # python 3.12 + requirements.txt; vendors: bash scripts/bootstrap_vendors.sh

# smoke test (1 step, B=2, G=4; ~1 min)
python experiments/rq2_1_qwen_grpo/scripts/run_grpo.py --config experiments/rq2_1_qwen_grpo/configs/pilot_sokoban_easy.yaml --smoke

# Gate G2 pilot: easy Sokoban, 50 steps, B=8, G=8
python experiments/rq2_1_qwen_grpo/scripts/run_grpo.py --config experiments/rq2_1_qwen_grpo/configs/pilot_sokoban_easy.yaml

# full runs (add --seed 1 / --seed 2 for extra seeds)
python experiments/rq2_1_qwen_grpo/scripts/run_grpo.py --config experiments/rq2_1_qwen_grpo/configs/grpo_sokoban.yaml
python experiments/rq2_1_qwen_grpo/scripts/run_grpo.py --config experiments/rq2_1_qwen_grpo/configs/grpo_nestful.yaml
#   resume: --resume outputs/checkpoints/<run_id>_steps/step_0050 ; ad-hoc overrides: --set kl_beta=0 lr=5e-6

# test evaluation (RQ1 harness: Eval A full episodes + Eval B per-turn on RQ1's states)
python experiments/rq2_1_qwen_grpo/scripts/eval_checkpoint.py --policy qwen_sft --env all
python experiments/rq2_1_qwen_grpo/scripts/eval_checkpoint.py --policy outputs/checkpoints/rq21_qwen_grpo_sokoban_curriculum_s0 --env sokoban
python experiments/rq2_1_qwen_grpo/scripts/eval_checkpoint.py --policy outputs/checkpoints/rq21_qwen_grpo_nestful_curriculum_s0 --env nestful

# results -> figures/tables -> report
python experiments/rq2_1_qwen_grpo/scripts/collect_results.py
python experiments/rq2_1_qwen_grpo/analysis/make_figures.py
python experiments/rq2_1_qwen_grpo/analysis/make_tables.py
cd experiments/rq2_1_qwen_grpo/report && latexmk -pdf main.tex && cp main.pdf rq2_1_qwen_grpo_report.pdf
```

## Outputs
| Path | Contents |
|---|---|
| `<outputs>/rq2_1_qwen_grpo/<run_id>/` | `train_log.jsonl` (per step), `val_log.jsonl` (step 0 = SFT), `rollouts.jsonl`, `config.json`, `summary.json` (gitignored) |
| `<outputs>/checkpoints/<run_id>` | final RL adapter (`load_policy`-able); intermediate ones in `<run_id>_steps/step_XXXX` |
| `results/` | `train_curves.csv`, `stability_summary.csv`, `compute_used.csv`, `test_summary.csv`, `eval/` |
| `report/figures`, `report/tables` | generated only by `analysis/` |

## Verified (2026-11-22, A100, `ALC_GPU_MEM_GB=24` cap to emulate the 3090)
One full-size step per config (G=8), `--smoke --set tasks_per_step=… group_size=8`:

| Config | Episodes | Step time | Peak memory (rollout / update) |
|---|---|---|---|
| `pilot_sokoban_easy` (B=8) | 64 | 45 s | 10.1 GB |
| `grpo_sokoban` (B=16) | 128 | 96 s | 14.7 / 7.0 GB |
| `grpo_nestful` (B=16) | 128 | 167 s | 15.7 / 8.3 GB |
| Ouro (`ouro_sft`, d=4, B=2, G=4) | 8 | 45 s | 3.6 / 9.3 GB |

Also verified: resume reproduces the uninterrupted step exactly (logs not duplicated); checkpoints
reload through RQ1 Eval A and Eval B; Ouro `per_loop` scoring matches `OuroEngine.logprobs` and each
loop's loss reaches the shared LoRA. Rough budget: Sokoban 200 steps ≈ 5–6 h, NESTful ≈ 9–10 h (A100; the 3090 is slower).

Memory knobs if a 3090 run OOMs (they don't change the update): `rollout_batch_tokens`, `rollout_batch_size`,
`micro_batch_tokens`, `micro_batch_size`.

## Status
- [x] Trainer + pluggable loss (`alc/rl/`), unit tests (`tests/test_rl.py`)
- [x] Full-size single steps on every config; Ouro smoke step; resume; Eval A/B reload
- [ ] Pilot G2 → freeze `configs/common/grpo_config.yaml` → registry `grpo_config: ready` → tell Akash
- [ ] Full Sokoban / NESTful runs, test eval, report

## Known follow-ups
- `alc/rl/scoring.py` / `generation.py` re-implement parts of `HFPolicyEngine.logprobs_batch` /
  `_build_generate_kwargs` (needed for batching + exact action cuts); keep them in sync if those change.
