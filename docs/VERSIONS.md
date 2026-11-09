# Frozen versions (reproducibility)

Generated for Task A infrastructure. Prefer the lockfiles over floating ranges.

## Python / conda

| Item | Value |
| --- | --- |
| Conda env name | `alc` |
| Python | 3.12 |
| Lockfile (pip) | `requirements.lock.txt` |
| Lockfile (conda) | `environment.lock.yml` |
| Declared deps | `requirements.txt` / `environment.yml` |

Recreate:

```bash
conda create -n alc python=3.12 -y
conda activate alc
pip install -r requirements.lock.txt
pip install -e .
bash scripts/bootstrap_vendors.sh
```

## Model

| Item | Value |
| --- | --- |
| Model | `ByteDance/Ouro-1.4B` |
| Revision (git SHA) | `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` |
| Transformers | `4.57.1` (see HF discussion #14; card’s 4.54.1 is stale) |
| Torch | `2.6.0` |

## Datasets / vendors

| Asset | Source | Pin |
| --- | --- | --- |
| NESTful code+data checkout | `aaaallleen/NESTFUL` (IBM/NESTFUL 404) | `third_party/NESTFUL.COMMIT` → `f67c814082ff39eae1aa18c35b052eb49d57e968` |
| NESTful HF dataset | `ibm-research/nestful` | revision `f1ed64619bc1babce637267673937d39c269fa07` |
| RAGEN Sokoban env | `mll-lab-nu/RAGEN` | `third_party/RAGEN.COMMIT` → `9d021fc782a4a9e8e047f13c1cd706b32f16d8f2` |

Local eval data used by default: `third_party/NESTFUL/data_v2/nestful_data.jsonl` from the pinned checkout (1861 lines).
