# Smoke-test report (Task A)

Host: 6× RTX 3090, CUDA driver 13.x, conda env `alc` (Python 3.12).
Device used: `cuda:2` (GPUs 0–1 occupied by unrelated vLLM).
Date: 2026-11-09.

| Test | Command | Result | Notes |
| --- | --- | --- | --- |
| Ouro depth verify | `python scripts/smoke_ouro.py --device cuda:2` | **PASSED** | `RECURRENT_COMPUTE_VERIFIED=True` + `DEPTH_VERIFIED=True`; hooked UT ids `{0..d-1}`; layer forwards 192/384/576/768 |
| NESTful official+interactive | `python scripts/smoke_nestful.py --device cuda:2` | **PASSED (e2e)** | Official scorer ran on 3 samples (low scores expected for untuned 1.4B); interactive adapter logged separate metrics |
| RAGEN Sokoban | `python scripts/smoke_sokoban.py --device cuda:2` | **PASSED (e2e)** | After answer-parse fallback: seeds 0/1 executed 10 actions each; seed 2 still format-invalid (reward −5). Success rate 0 expected for untuned base Ouro |

Artifacts under `outputs/smoke/`.

Blocked / caveats:

- `IBM/NESTFUL` GitHub returned 404; used public fork `aaaallleen/NESTFUL` with official `data_v2` + scorer.
- `Kakitan-saikou/RAGENRL` empty; used `mll-lab-nu/RAGEN`.
- FLOPs are **estimates** (`flops_kind=estimate`); no CUDA FLOP counters available → see `docs/FLOPS.md`.
- Low task success rates are expected; smoke validates integration, not agent competence.
