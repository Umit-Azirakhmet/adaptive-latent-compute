# Third-party checkouts (pinned, unmodified)

| Project | Path | Source | Pinned commit |
| --- | --- | --- | --- |
| NESTful | `NESTFUL/` | https://github.com/aaaallleen/NESTFUL (fork) | see `NESTFUL.COMMIT` |
| RAGEN | `RAGEN/` | https://github.com/mll-lab-nu/RAGEN | see `RAGEN.COMMIT` |

## Notes

- Official `https://github.com/IBM/NESTFUL` returned HTTP 404 from this host on
  2026-11-08. We use a public fork that preserves the official `data_v2` eval
  set, `executable_functions`, `src/eval.py`, and `src/scorer.py`.
- User-linked `https://github.com/Kakitan-saikou/RAGENRL` is empty/unrelated.
  We integrate the official RAGEN repo (`mll-lab-nu/RAGEN`).
- Vendor code is **not modified**. Our wrappers live under `alc/`.
- Sokoban is imported without installing RAGEN's full verl/vLLM training stack.
