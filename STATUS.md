# Status and handoff

Where the work stands and what is next, for whoever picks it up. Last update: 2026-12-02.

This repository is one of three in [GeoReSeT](README.md). The data flow between them is in the Corpus README. Every open item is a GitHub issue labelled `pending`: start there.

## Ground rules

- **All compute runs on Grid'5000**, in the `abaca` queue. CPU jobs use `-p gpu_count=0`. Laptops are for editing code, deploying, and ssh only.
- Hub writes happen only inside Grid'5000 jobs. The local Hugging Face token is read-only.
- Keep Hub calls few: at most one commit of up to 1,000 files about every ten minutes in normal work, with retries on HTTP 429.
- Code reaches a compute site as a tar stream over ssh, then `scripts/g5k/cpu_job.sh <command>` runs in an OAR job (see the README).
- Three nodes of one Rennes cluster have no AVX2, and Polars exits with code 132 on them. Exclude them from job placement.
- `main` is the only long-lived branch. Work goes on a short-lived branch, merged to `main` and then deleted.
- Commit and push only when the owner asks.

## In flight

**Renumber of the Hub shard files** (`src/georeset_photos/renumber.py`, run as `renumber <phase|all>`)

- Running on a Grid'5000 site since about 14:30 Paris. Expected to end around 18:45 Paris.
- Aim: in each platform's folders, shard files are numbered 0 to n-1 with no gaps, in their old order. About 167,000 files move, as server-side copies. Nothing is re-uploaded.
- Phases, in order: `copy-tmp`, `copy-new`, `rewrite`, `delete-old`, `delete-tmp`, `verify`.
- The plan is saved on the compute site. A rerun resumes from it. Do not delete the plan before verification, and do not run `rewrite` twice: it makes one commit.
- Done when the run's final summary reports zero for every count.

## Next, in order

1. **Verify the renumber.** If any count is not zero, stop and investigate before anything else.
2. **`python -m georeset_photos migrate-parts`** (one-off, one commit, CPU job). The card fails until it has run, because `main` already reads and writes the parts layout.
3. **Card rebuild** on a CPU job. Check the Hub README: four caption configs named after their models, non-zero shape360 counts, no leftover placeholder, and no file in the repository over 50 MB.
4. **Push** the local commits since `4d5ca1e`. Open a pull request unless the owner asks for a direct push to `main`.
5. **Remove the one-offs** once their results are verified (issue).

Pending issues, in this repository: PR #2 (package rename), the CRAP refactor, the per-shard merge and v1.0 tag, the iNaturalist shard clash, the `meta/card_cache` move, and the one-off removal.

## Open decisions

- `inat_index.OLD_AND_NEW` still accepts the old platform name `inat_landscape`. Remove it once a read of the index confirms no row uses that name.
- One-off modules kept because they may not be finished: `dedupe`, `inat_dedupe`, `inat_duplicates`, `rewrite` (used by the cap), `index_recovered`.
- Move `meta/card_cache` to a private repository: the owner decides the target.

## Done recently

- Maps and caption PCA at H3 resolution 4; card rebuilt.
- Assets renamed to `<kind>_<source>.<ext>`; caption reports carry their metadata.
- Stored LFM caption rows record the LFM sampling.
- Index parts renumbered to `part-00000..00535`. The iNaturalist parts follow the 63 platform parts.
- `audits/`, `card_cache/` and the shape360 flags moved under `meta/`.
- Card: caption configs named after the models; links to the retired Fused repositories removed.
- Code: dead modules and one-offs removed; one retry and one listing helper in `hub.py`; `make check` green (100% coverage, CRAP under 7, `ty` clean).
- License, citation and docs merged (PR #1).
