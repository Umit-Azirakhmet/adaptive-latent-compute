# Phase 1 — Verification of the existing codebase (before any change)

**Date:** 2026-11-11 · **Host:** 1× NVIDIA A100 80GB PCIe (driver 595.99.02, CUDA 13.2) · **Branch:** `stage0-common-setup` (from `main` @ `164afe6`)
**Model weights:** local only, `HF_HUB_OFFLINE=1`, `/backup/users/achowd10/models/base/Ouro-1.4B` (rev `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`).

Everything below was run on the unmodified `main` code. Raw logs: `outputs/verify/` (gitignored).

## 1. Environment

| Check | Result |
|---|---|
| `pip check` | `No broken requirements found.` |
| transformers / torch / huggingface_hub | `4.57.1` / `2.6.0+cu124` / `0.36.2` (matches `requirements.lock.txt`) |
| Python | 3.12.16 (conda env `alc`) |
| Vendor clones | **Missing** at start (only `*.COMMIT` files present). Ran `scripts/bootstrap_vendors.sh` |
| NESTful commit | `f67c814082ff39eae1aa18c35b052eb49d57e968` = `third_party/NESTFUL.COMMIT` ✅ |
| RAGEN commit | `9d021fc782a4a9e8e047f13c1cd706b32f16d8f2` = `third_party/RAGEN.COMMIT` ✅ |
| Missing packages for Stage 0 | `peft`, `pytest` not installed (installed later: `peft==0.17.1`, `pytest==9.2.0`; `pip check` still clean, nothing upgraded) |
| LaTeX | No TeX on the host. Installed `tectonic` in a **separate** conda env `alc_tex` (the `alc` env is untouched) |

## 2. Existing smoke tests (A100, device from config: `cuda:0`)

The smoke scripts were run **unmodified**; only scratch copies of the YAML configs were used to set
`model_id` to the local path and `device: cuda:0` (the committed configs say `ByteDance/Ouro-1.4B` and `cuda:2`).

| Test | Command | Result |
|---|---|---|
| Ouro depth | `python scripts/smoke_ouro.py --config <scratch>/smoke_ouro.yaml` | **PASS** (`RECURRENT_COMPUTE_VERIFIED=True`, `DEPTH_VERIFIED=True`, exit 0) |
| Sokoban | `python scripts/smoke_sokoban.py --config <scratch>/smoke_sokoban.yaml` | **PASS e2e** — n=4, success 0.25 (seed 1 solved), valid-action rate 1.00, mean steps 4.25 — identical to `docs/SOKOBAN_DIAGNOSIS.md` |
| NESTful | `python scripts/smoke_nestful.py --config <scratch>/smoke_nestful.yaml` | **PASS e2e** — official: 3 samples, 0 parsing errors, F1 intent 0.767, win 0.000; interactive: n=3, success 0.000 |

`verify_depth_changes_compute()` (from `smoke_ouro.py`, 8-token instrumented generate):

| depth | observed UT ids | layer forward calls | latency (s, 32-tok gen) |
|---:|---|---:|---:|
| 1 | `[0]` | 192 | 0.602 |
| 2 | `[0, 1]` | 384 | 0.633 |
| 3 | `[0, 1, 2]` | 576 | 0.921 |
| 4 | `[0, 1, 2, 3]` | 768 | 1.237 |

UT ids equal `range(d)` and layer-forward counts are exactly 192/384/576/768 (= 24 layers × 8 forwards × d). ✅

## 3. Review-list issues — all confirmed

A CPU-only reproduction script (`experiments/common_setup/scripts/verify_repro_issues.py`, run on the unmodified code) printed:
```
(a) flops d=1: 77000000000.0  d=4: 308000000000.0  -> d=4 == 2*1.4e9*110 (one pass) = 308000000000.0
(b) closed array, no trailing   : True
(b) closed array + trailing text: False
(c) stop_on_complete_json_array default=True, after override: False
(e) main thread  : 0.25 None
(e) worker thread: None ValueError: signal only works in main thread of the main interpreter
```

| # | Issue | Where | Confirmed |
|---|---|---|---|
| a | FLOPs `2·N·(d/d_max)·T` is 4× too low: `N=1.4e9` is already one pass of the shared block, so `d/d_max` makes d=4 cost one pass and d=1 a quarter pass | `alc/ouro/flops.py:78-79` (`scale = depth/d_max`; `return 2*unique_params*scale*tokens`), constant at `:41` | ✅ d=4 estimate equals exactly one dense pass |
| b | JSON-array stopper misses when text follows `]` | `alc/nestful/stopping.py:59-61` (`return trailing == ""`). Because the criterion only checks every 8 tokens (`:29`), any overshoot past `]` means it never fires | ✅ |
| c | A `GenerationConfig` override replaces **all** defaults (every dataclass field is copied, including untouched defaults) | `alc/nestful/official_eval.py:209`, `alc/nestful/interactive.py:143` (`for k, v in gen_config.__dict__.items(): base[k] = v`) | ✅ passing `GenerationConfig(max_new_tokens=100)` silently turns `stop_on_complete_json_array` off |
| d | `configs/eval_sokoban.yaml` uses depth 4 (diagnosis recommends 2; should be a sweep parameter) | `configs/eval_sokoban.yaml:3` | ✅ |
| e | `SIGALRM` timeouts only work in the main thread | `alc/nestful/executor.py:76-77` | ✅ **worse than a missing timeout**: in a worker thread `signal.signal` raises `ValueError`, which the broad `except` at `:101` turns into a tool error, so **every** call fails |
| f | Stray `requirements.lock.txt.tmp` | repo root (66 bytes, duplicates the last 3 lockfile lines) | ✅ |

## 4. Other findings

1. **The array stopper never fires on the official path (new, more severe than b).** The official path
   prefills `[` into the *prompt*, and the stopper decodes only the *generated* suffix
   (`stopping.py:31-33`), which never contains the opening bracket. Probe (`experiments/common_setup/scripts/verify_probe_gate.py`) output:
   `stopper on suffix w/o nested list: False`, `... w/ nested list: False`. Official generations therefore
   end only on EOS or `max_new_tokens` (smoke: 193–230 generated tokens). Fix: scan `prefill + generated`.
2. **Generation never stops at `<|im_end|>`.** Both tokenizers use ChatML, but `eos_token` is `<|endoftext|>`
   (Ouro id 0, Qwen id 151643), and the engine passes only that id. In the interactive smoke, 14 of 16 turns
   ran to the 192-token cap after the JSON object was already complete (the parser extracts the first object,
   so accuracy is unaffected, but tokens, FLOPs and latency are inflated ~10×). Fix: also stop on `<|im_end|>`.
3. **The Ouro HF exit gate does not skip compute.** `OuroModel.forward` always runs all `total_ut_steps` loops;
   `early_exit_threshold` only selects which loop's (already normed) hidden state feeds the LM head
   (`modeling_ouro.py` `OuroForCausalLM.forward`). Gate-mode "realized depth" is therefore a *selection*, and
   executed FLOPs stay at 4 loops. Also, the gate threshold is read from the `OuroForCausalLM.early_exit_threshold`
   *attribute* (set at init), not from `config`, so `set_depth` writing `config.early_exit_threshold` alone would
   not switch the gate. With threshold 1.0 the last loop is used: a hook on a Sokoban prompt showed exit step
   `d-1` for every token at d=1..4.
4. **`labels=` in `OuroForCausalLM.forward` uses gate-weighted *expected* logits over all loops**, not the final
   loop. SFT/RL losses at "fixed d=4, gate off" must therefore compute logits from the last loop themselves.
5. **Running the vendor scorer modified a tracked vendor file.** `third_party/NESTFUL` tracks
   `src/__pycache__/utils.cpython-312.pyc`; importing the vendor code rewrote it (and added untracked `.pyc`s).
   Restored with `git checkout`; vendor imports must run with bytecode writing disabled.
6. **RAGEN `reset` reseeds non-reproducibly on generation failure.** On a `RuntimeError/RuntimeWarning` it
   retries with `abs(hash(str(seed)))`, and Python string hashing is randomized per process, so such seeds
   give a different puzzle in every process. Those seeds must be excluded from frozen splits.
7. **`.gitignore` would hide study hand-offs:** it ignores `results/`, `*.jsonl` and `models/` everywhere, so
   `experiments/*/results/*.jsonl` (e.g. `oracle_labels_v1.jsonl`) could not be committed.
8. `OuroEngine` defaults to the hub id `ByteDance/Ouro-1.4B` and every config/script defaults to `cuda:2`.
9. `docs/TASK_A_WORK_REPORT.md` is partly stale (FLOPs formula, "push not completed", `cuda:2`, 6× RTX 3090 host).
