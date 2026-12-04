# Status and handoff

Where the work stands and what is next, for whoever picks it up. Last update: 2026-12-03.

This repository is one of three in [GeoReSeT](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos#part-of-georeset). The data flow between them is in the Corpus README. Every open item is a GitHub issue labelled `pending`: start there.

## Ground rules

- **All compute runs on Grid'5000**, in the `abaca` queue. CPU jobs use `-p gpu_count=0`. Laptops are for editing code, deploying, and ssh only.
- Hub writes happen only inside Grid'5000 jobs. The local Hugging Face token is read-only.
- Keep Hub calls few: at most one commit of up to 1,000 files about every ten minutes in normal work, with retries on HTTP 429.
- Code reaches a compute site as a tar stream over ssh, then `scripts/g5k/cpu_job.sh <command>` runs in an OAR job (see the README).
- Three nodes of one Rennes cluster have no AVX2, and Polars exits with code 132 on them. Exclude them from job placement.
- `main` is the only long-lived branch. Work goes on a short-lived branch, merged to `main` and then deleted.
- Commit and push only when the owner asks.

## Next, in order

1. **Card rebuild** on a CPU job. Check the Hub README: four caption configs named after their models, non-zero shape360 counts, no leftover placeholder, and no file in the repository over 50 MB.
2. **Remove or document the remaining one-offs** (see Open decisions and issue #9).

Pending issues, in this repository: PR #2 (package rename), the CRAP refactor, the per-shard merge and v1.0 tag, the iNaturalist shard clash, the `meta/card_cache` move, and the removal of the remaining one-offs.

## Open decisions

- `inat_index.OLD_AND_NEW` still accepts the old platform name `inat_landscape`. Remove it once a read of the index confirms no row uses that name.
- One-off modules kept because they may not be finished: `dedupe`, `inat_dedupe`, `inat_duplicates`, `rewrite` (used by the cap), `index_recovered`.
- Move `meta/card_cache` to a private repository: the owner decides the target.

## Done recently

- Renumber of the shard files and the move to the parts layout done; their one-off modules (`renumber`, `migrate_parts`) removed.
- Maps and caption PCA at H3 resolution 4; card rebuilt.
- Assets renamed to `<kind>_<source>.<ext>`; caption reports carry their metadata.
- Stored LFM caption rows record the LFM sampling.
- Index parts renumbered to `part-00000..00535`. The iNaturalist parts follow the 63 platform parts.
- `audits/`, `card_cache/` and the shape360 flags moved under `meta/`.
- Card: caption configs named after the models; links to the retired Fused repositories removed.
- Code: dead modules and one-offs removed; one retry and one listing helper in `hub.py`; `make check` green (100% coverage, CRAP under 7, `ty` clean).
- License, citation and docs merged (PR #1).
