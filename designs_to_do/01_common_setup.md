# 01 — Common Setup (Stage 0–1)

Everything shared by RQ1–RQ4. The other plan files refer to this one and don't repeat it.
**Implementation lead:** Akash (building on Umit's Task A code). Vlad builds the GRPO trainer in parallel.
**Report:** `experiments/common_setup/report/` → `common_setup_report.pdf`

---

## 0. What already exists (Umit's Task A) and what's left

| Component | State | Action |
|---|---|---|
| `alc/ouro/inference.py` (`OuroEngine`) | Fixed depth via `total_ut_steps=d` + `early_exit_threshold=1.0`, mirrored to `model.model.total_ut_steps`; `set_depth(d)` without reloading; verified by layer-forward hooks (192/384/576/768 forwards for d=1..4) | **Extend:** gate mode, per-loop log-probs, `first_loop_state`, `logprobs()` |
| `alc/ouro/flops.py` | `2·N·(d/d_max)·T`, **4× too low** | **Fix** (§8) |
| `alc/sokoban/` | RAGEN env via verl-free import; easy 6×6/1 box; `<answer>` prefill + stop | **Extend:** medium/hard levels, frozen seed splits, BFS solver as a library |
| `alc/nestful/` | Official (Hammer template + upstream scorer) and interactive (one call per turn, real execution) | **Fix:** array stopper, config-override bug; replace `SIGALRM` with subprocess timeouts; frozen splits |
| `alc/constrained/` | lm-format-enforcer, off by default | Keep; usage policy in §4.3 |
| `alc/jsonlog/` | `TurnRecord` with depth, tokens, latency, reward, success, compute | **Extend** fields (§9) |
| `alc/interfaces/` | Stubs (`DepthController`, `RolloutCollector`, `Planner`/`Executor`) | Fill in to match the master plan §4 interfaces |
| Qwen engine, checker, turn labeler, SFT, trainer | none | **Build** |

**Housekeeping:** delete `requirements.lock.txt.tmp`; fix `configs/eval_sokoban.yaml` (it uses depth 4 while the diagnosis recommends 2; it should be a sweep parameter anyway); update the stale `TASK_A_WORK_REPORT.md`.

---

## 1. Models and software

| Role | Model | Notes |
|---|---|---|
| Looped | **Ouro-1.4B** (base), commit `574fa66c…` | 24 layers × up to 4 recurrent steps, hidden size 2048. Trained at 4 steps, so **never use depth > 4**. |
| Dense | **Qwen3-1.7B-Base** | Base model so both start pretrained-only and get the **same SFT**. If the post-trained Qwen3-1.7B is used instead, set `enable_thinking=False` and say so in the report. |

**Why not Ouro-Thinking:** it writes long chain-of-thought, which mixes token thinking with latent thinking.

**Pins (from Task A, verified working):** `transformers==4.57.1` (4.54.1 crashes with `UniversalTransformerCache.key_cache`), `torch==2.6.0`, `numpy==1.26.4`, `gym==0.26.2` + `gym_sokoban`, `setuptools<70`, `lm-format-enforcer>=0.10`, `pydantic>=2`. Lockfiles: `requirements.lock.txt`, `environment.lock.yml`. Add `peft` for LoRA and check that Qwen3 loads under the same `transformers` pin.

**Vendors (never modified):** NESTful from fork `aaaallleen/NESTFUL` @ `f67c8140…` (`IBM/NESTFUL` returned 404); RAGEN from `mll-lab-nu/RAGEN` @ `9d021fc7…`.

---

## 2. Depth control

| Mode | Setting | Used in |
|---|---|---|
| Fixed depth *d* | `set_depth(d)` with `early_exit_threshold=1.0` | RQ1, RQ2 (d=4), RQ3/4 baselines |
| Ouro exit gate | `total_ut_steps=4`, `early_exit_threshold ∈ {0.3, 0.5, 0.7, 0.9}` | RQ1, RQ3 baseline. **Must be added**: the engine currently always forces 1.0. Log the realized loops per token. |
| Per-turn depth (controller) | `set_depth(d_t)` before each turn | RQ3, RQ4 |

**Engine extensions to build (Akash):**
1. `logprobs(context, action, depth, per_loop=False)`: log-probs of action tokens. With `per_loop=True`, apply the final norm + LM head after **each** loop and return loops 1…d (RLTT).
2. `first_loop_state(context)`: mean-pooled loop-1 hidden state over the current observation's tokens (RQ3 controller input).
3. Gate mode with realized-depth logging.
4. **Check that `set_depth` sizes the KV cache correctly.** The cache holds one slot per layer per loop. Because the full history is re-encoded each turn (current behaviour), depth changes between turns are safe. Keep that behaviour, and add a unit test that switching depth mid-episode gives the same output as a fresh engine at that depth.

**QwenEngine:** the same `generate` / `logprobs` interface; `depth` is ignored, `per_loop` isn't supported.

**vLLM:** optional for fixed-depth RQ1 speed (`hf_overrides={"total_ut_steps": d}`); it ignores the gate, so gate runs use HF.

---

## 3. Environments

### 3.1 Sokoban (RAGEN, via `alc/sokoban/ragen_import.py`)

Protocol (kept from Task A): text grid observation with a legend; actions `Up/Down/Left/Right`; `<answer>` prefill and stop at `</answer>`; **1 action per turn**; success = upstream `info["success"]`; −1 format penalty for a turn with no valid action (RAGEN convention).

**Difficulty levels (to add):**

| Level | Grid | Boxes | RAGEN `search_depth` | Max turns |
|---|---|---|---|---|
| Easy | 6×6 | 1 | 10 | 10 |
| Medium | 7×7 | 2 | 20 | 15 |
| Hard | 8×8 | 2 | 30 | 20 |

(Tune `search_depth` and max turns so the BFS-optimal solution length fits; filter out puzzles the solver can't solve within the max turns.)

- **Splits (frozen):** train seeds `0–99,999`, val `100,000–100,499`, test `200,000–200,999`, saved to `configs/common/eval_splits.yaml`.
- **Solver:** promote the BFS oracle from `diagnose_sokoban.py` into `alc/checker/sokoban_solver.py`. It provides SFT trajectories, reference paths, and the optimal-move set per state.

### 3.2 NESTful (`alc/nestful/`)

Two **separate** metric families (never mixed):
- **`nestful_official`:** single-shot, upstream Hammer2.0-7b template + unmodified scorer. Reported once per model as the official benchmark number.
- **`nestful_interactive`:** our multi-turn protocol, used for RQ1–RQ4. One JSON tool call per turn, real execution via `executable_functions`, `$var_k.field$` references resolved, then `{"final_answer": …}`. Final answer scored with `answers_match`.

**Fixes before scale-up:**
- The array stopper should accept the first closed top-level array (it currently misses when text follows `]`).
- `GenerationConfig` overrides should merge with defaults, not replace them.
- Use per-call timeouts that are thread-safe (subprocess or worker pool) instead of `SIGALRM`, because RL rollouts may run in parallel.

**Executable subset:** only single-output tools are supported upstream. Count the usable instances and report the number.
**Difficulty:** gold sequence length buckets **2 / 3 / 4+**. **Max turns:** gold length + 3.
**Splits (frozen):** 70/10/20 train/val/test, stratified by difficulty.

---

## 4. Prompting and decoding

### 4.1 Principle
The model outputs **only the action**, with no written reasoning. All thinking happens in latent depth. (Task A saw drift into prose at d ≥ 3; prefill, stop strings and token caps stop it. SFT should remove it.)

### 4.2 Formats (from Task A, keep for all studies)
- **Sokoban:** system prompt + grid legend + direction-balanced format demos (not RAGEN's `Right || Right || Up` example, which the model parroted) + history + current grid. Assistant is prefilled with `<answer>`, stop at `</answer>`, max 16 new tokens.
- **NESTful interactive:** system prompt with the tool catalog + format-only demos (nested ICL examples taught the model to skip tools) + full history replayed as assistant/user turns. Output is one JSON object; max 128 new tokens.
- **Both models get identical prompts.**

### 4.3 Constrained decoding policy
- **Main results: OFF.** Grammar masking helps most at low depth, so it would mix "depth helps" with "the grammar helps". SFT handles the format.
- **RQ1 secondary view: ON**, reported separately to separate format failures from skill failures.
- **RL: OFF.** If it's ever turned on, log-probs must be computed under the same mask at rollout and update time.

---

## 5. Turn-type taxonomy

| Turn type | Sokoban rule | NESTful rule |
|---|---|---|
| **Planning** | First turn, or the first move after a box reaches a target | First call of the episode |
| **Dependency** | An optimal move is a push (especially next to a wall/corner) | The call's arguments use an earlier call's output |
| **Routine** | Walking, with no push among the optimal moves | Independent calls; a final answer that is a direct copy |
| **Recovery** | Turn after an invalid or non-optimal move | Turn after a tool error or wrong output |

**Perturbed states** (recovery turns never occur on expert paths):
- **Sokoban:** apply one valid, non-optimal, non-deadlocking move at a random step of the reference path.
- **NESTful:** insert a wrong call (wrong argument) plus its error or wrong output into the history.

Implemented in `alc/turns/` and `alc/checker/`.

---

## 6. Per-turn correctness checker (`alc/checker/`)

| Env | "Correct action" |
|---|---|
| Sokoban (strict) | The move is on some optimal path (BFS distance-to-solve drops by 1) |
| Sokoban (lenient) | The puzzle stays solvable within the remaining turns |
| NESTful | Matches the gold call: same function, same arguments after resolving references (order-insensitive, numeric tolerance as in `answers_match`) |

Strict is the main metric; lenient goes in the appendix.

---

## 7. SFT warm-up (Stage 1)

**Why:** with zero SFT, nearly every rollout scores 0, so GRPO has no signal. Task A confirmed this (≈0% NESTful wins; Sokoban action latching). Keep the SFT small so the model still explores during RL.

| Item | Setting |
|---|---|
| Sokoban data | ~1,000 BFS solver trajectories from train seeds (easy 50% / medium 35% / hard 15%) |
| NESTful data | All train-split gold sequences, replayed turn by turn with executed outputs |
| Recovery examples | ~15% of trajectories with one injected mistake + the correct recovery (§5) |
| Format | Exactly the §4.2 prompts (multi-turn, action-only) |
| Loss | Cross-entropy on **action tokens only** |
| Method | LoRA r=16, α=32 (attention + MLP), 1 epoch, lr 1e-4, cosine |
| Ouro depth | Fixed d=4, gate off (LoRA sits on the shared block, so it's reused in every loop) |
| Fairness | **Identical data, order, steps and LoRA config** for both models |
| GPUs | Ouro on the A100, Qwen on RTX 3090 #1 |
| Outputs | `outputs/checkpoints/{qwen_sft,ouro_sft}`, registered in `artifacts/registry.yaml` |

**Gate G1:** both > 5–10% success on easy Sokoban and 2-call NESTful (Ouro at d=4). Also report SFT'd Ouro at d=1..4 here; it's the first glimpse of RQ1.

---

## 8. Compute accounting (fixed formula)

**(a) C_compute (normalized, the proposal's metric):**
```
C_compute(τ) = Σ_t d_t · n_t / (d_max · Σ_t n_t),   d_max = 4,  n_t = generated tokens in turn t
```
It ranges from 0.25 (always d=1) to 1.0 (always d=4). It isn't defined for Qwen.

**(b) Approximate FLOPs (comparable across models):**
```
FLOPs ≈ 2 · P_block · d · (prefill_tokens + generated_tokens) + 2 · P_head · generated_tokens
```
- **Ouro:** `P_block` = parameters of the shared 24-layer block, applied **d times**. (The current code divides by d_max, which makes depth 4 cost one pass. That's the bug to fix.)
- **Qwen:** `P_block` = all non-embedding parameters, d = 1.
- Read exact parameter counts from the loaded weights. Prefill counts too: re-encoding the history every turn means it dominates multi-turn cost.
- RQ3/RQ4: add the controller's loop-1 pass.
- Keep `flops_kind="estimate"`. Latency is logged separately as the empirical proxy, and only compared within one GPU type.

Add a unit test: `flops(d=4) == 4 × flops(d=1)` for Ouro, with the same tokens.

---

## 9. Logging schema (`alc/jsonlog/`)

**TurnRecord** (existing fields are kept) **+ new fields:**
`run_id, study, model, method, depth_policy (fixed|gate|controller|oracle), gpu, split, difficulty, seed, role (single|planner|executor|validator), turn_type, correct (checker), C_compute_turn, flops_estimate, valid_format`.

**EpisodeRecord** (new, one per episode):
`run_id, sample_id, solved, turns, invalid_turns, tokens_gen, tokens_prefill, depths_per_turn, C_compute, flops_estimate, latency_s, gpu`.

Raw JSONL goes to `outputs/<study>/`. Summaries (CSV/JSON) go to `experiments/<study>/results/`.

---

## 10. Metrics (used everywhere)

| Metric | Definition |
|---|---|
| Sokoban success rate | % of test puzzles solved within max turns |
| NESTful win rate | Interactive: % with correct executed final answer. Official: upstream scorer, reported separately |
| Valid-format rate | % of turns with a parseable, valid action (separates format failures from skill failures) |
| Per-turn accuracy | % correct (checker), by turn type |
| Mean depth | Token-weighted average depth per turn |
| C_compute, FLOPs, tokens, latency | §8 |
| RL stability | Reward mean/variance, entropy, gradient norm, KL to reference, % zero-variance groups |
| Echo trap | % of episodes repeating one action ≥ 4 times in a row |

**Statistics:** 95% bootstrap CIs over test instances, and paired comparisons on the same instances. Pilot results with n < 50 are never reported as findings.

---

## 11. Stage 0 checklist (in build order)

- [ ] G0: interfaces written in `alc/interfaces/` (with Vlad)
- [ ] Fix FLOPs + unit test; fix array stopper, config merge; thread-safe tool timeouts
- [ ] Extend logging schema
- [ ] Sokoban difficulty levels, solver library, frozen splits; NESTful splits + executable-subset count
- [ ] `OuroEngine`: gate mode, `logprobs(per_loop)`, `first_loop_state`, depth-switch unit test
- [ ] `QwenEngine`
- [ ] Checker, reference paths, perturbed states, turn labeler
- [ ] SFT data builders + SFT script → `ouro_sft`, `qwen_sft` (G1)
- [ ] Common-setup report: versions table, splits table, depth-verification figure, SFT curves and before/after table

---

## 12. Report contents (`experiments/common_setup/report`)

| Figure / table | Content |
|---|---|
| `c0_depth_verification` | Layer forwards and latency vs configured depth (from the existing hooks) |
| `c0_sft_loss` | SFT loss curves, both models |
| `c0_sft_success` | Val success before vs after SFT (Ouro at d=1..4, Qwen) |
| `c0_versions` | Pinned software, model and vendor commits |
| `c0_eval_splits` | Instance counts per env/difficulty/split |
| `c0_sft_hparams`, `c0_sft_results` | SFT config; before/after numbers incl. valid-format rate |
