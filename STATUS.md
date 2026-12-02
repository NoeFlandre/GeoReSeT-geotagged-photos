# Status and handoff

Where the work stands, and what is left, for whoever picks it up next. Update this file as you work.

Last updated: 2026-12-02, 15:30 Paris.

## In flight

**Renumber of the Hub files** (`src/recovery/renumber.py`, `python -m recovery renumber <phase|all>`)

- Grid'5000 job **4357851** on Rennes (Abaca, CPU, walltime 6:00), running `renumber all` since about 14:30.
- Aim: per platform, shard files numbered 0..n-1 with no gaps, in their old order, in every folder that holds them
  (`data/`, `captions/<model>/`, `caption_embeddings/<model>/`, `embeddings/`, `scores/`, `shape360/`). The
  iNaturalist parts of `embeddings/` and `scores/` (`part-NNNNN`, up to 50,607) become `shard-00000..03184`.
- 167,008 files move. Server-side copies only (no bytes are re-uploaded), 1,000 operations a commit, one commit every
  31 s (about 116 an hour, under the Hub's 128). About five hours.
- Phases, in order: `copy-tmp`, `copy-new`, `rewrite` (the `shard` values of the index parts, the shape360 flags and
  the card caches), `delete-old`, `delete-tmp`, `verify`.
- The plan is saved on the Rennes home at `~/georeset-work/renumber/plan.json`. A rerun of any phase reuses it and
  skips what is already done. **Do not delete the plan before the renumber is verified**, and never plan again from
  a listing after `delete-old`. `rewrite` must run only once (one commit; a second run would move the values again).
- Logs: `~/georeset-work/logs/4357851.out` and `.err` on the Rennes frontend. Done when the `.out` ends with
  `{'missing_new': 0, 'old_left': 0, 'dangling_index_values': 0}`.
- A first submission (4357850) failed before any Hub write: the phase list lacked `all`. Fixed.
- Progress at 15:25 Paris: 93 of about 480 commits on the Hub, still in `copy-tmp` (commit titles start with
  `renumber:`). Expected end around 18:45 Paris, within the 6:00 walltime (job started about 14:30).
- The job runs the code synced before the parts layout (commit `2c5368b`-era renumber): its `rewrite` phase targets
  the single file `meta/shape360_flags.parquet` and the single-file caches, which is what the Hub holds now. Correct.
- **If the job dies before the end** (walltime or error): sync the current code, then resubmit
  `bash georeset-card/scripts/g5k/cpu_job.sh renumber all` (same `-p` exclusions, walltime 6:00, name
  `georeset-renumber-rennes`). The saved plan makes it resume. If it died after `rewrite` had committed, run the later
  phases one by one (`delete-old`, `delete-tmp`, `verify`), never `rewrite` again. Note: the current code's `rewrite`
  reads the flags from `meta/shape360_flags/`, so only rerun `rewrite` with the code of the job if it did not commit.

## How to check the renumber (no Hub calls needed)

```bash
ssh nancy "ssh rennes.grid5000.fr 'oarstat -s -j 4357851; oarstat -fj 4357851 | grep exit_code; tail -3 ~/georeset-work/logs/4357851.out'"
```

A session-only cron in the previous agent's session polled this; it is gone with that session.

## Next, in order

1. **Verify the renumber** (above). If a count is not 0, stop and investigate before anything else.
2. **`python -m recovery migrate-parts`** (`src/recovery/migrate_parts.py`, one-off), in a CPU job on Rennes:
   - `meta/shape360_flags.parquet` (66 MB) -> `meta/shape360_flags/part-NNNNN.parquet`
   - `meta/card_cache/<kind>/<source>.parquet` -> `meta/card_cache/<kind>/<source>/part-NNNNN.parquet`
     (`scores/inaturalist` is 555 MB today)
   - `shape360/{flickr,inaturalist}/part-NNNNN.parquet` (4 files, consolidated subsets with no shard number)
     -> `subset-NNNNN.parquet`
   - One commit. The code on `main` already reads and writes this layout, so the card **fails** until this has run.
3. **Card rebuild**: `bash georeset-card/scripts/g5k/cpu_job.sh card` in a CPU job. Then check the README on the
   Hub: the four caption configs are `captions_gemma-4-E4B-it`, `captions_LFM3-VL-2B`,
   `caption_embeddings_gemma-4-E4B-it`, `caption_embeddings_LFM3-VL-2B`; the shape360 numbers are not zero (the card
   read the flags from the old `flags/` folder until this fix); no `{placeholder}` left; no file of the repo over
   50 MB.
4. **Push** the local commits to `main` (everything since `4d5ca1e`: parts layout, renumber, migrate-parts).
5. **Remove the one-offs** once their results are verified: `renumber.py`, `migrate_parts.py`, their tests and CLI
   entries (git keeps them).

## Open decisions

- `inat_index.OLD_AND_NEW` still accepts the old platform name `inat_landscape`. It can go once a read of the index
  confirms no row carries that name (a heavy Hub read: do it in a CPU job).
- One-off modules kept because it is not certain they are finished: `dedupe`, `inat_dedupe`, `inat_duplicates`,
  `rewrite` (used by the cap), `index_recovered`.
- Scratch folders on the Rennes home (`~/georeset`, `~/georeset-dev`, `~/assemble-src`, `~/res4_out`,
  `~/arc-loops`, `~/GeoReSeT-Corpus`, about 30 MB): deletion on hold at the owner's request. `~/gr-eval` (22 GB) is
  not ours: leave it. The home is near its 25 GB soft quota; the owner accepts that for now.

## Rules learned

- All Grid'5000 compute follows the owner's usage-policy cheatsheet: Abaca queue only (`-q abaca -p gpu_count=0` for
  CPU), no default-queue jobs, at most about two waiting jobs per cluster, the role in the job name.
- Nodes **roazhon12-2, -3 and -4** (Rennes) have no AVX2: Polars dies there with exit 132. Exclude them:
  `-p "gpu_count=0 AND host <> 'roazhon12-2.rennes.grid5000.fr' AND host <> 'roazhon12-3...' AND host <> 'roazhon12-4...'"`.
- The local Hugging Face token can only read. Every Hub write runs on Grid'5000, where the jobs read `~/.hf_token`.
- Keep Hub calls few: one commit of up to 1,000 files at most every ~10 minutes in normal work, retries on 429.
- Code reaches Rennes by `tar -cf - src dataset scripts pyproject.toml uv.lock | ssh nancy "ssh rennes.grid5000.fr
  'tar -C ~/georeset-card -xf -'"`, then `bash georeset-card/scripts/g5k/cpu_job.sh <command>` in an OAR job.

## Done recently

- Maps and caption PCA at H3 resolution 4; card rebuilt.
- Assets renamed to `<kind>_<source>.<ext>`; caption reports carry their metadata.
- Stored LFM caption rows record the LFM sampling (23,770 shards rewritten).
- Index parts renumbered to `part-00000..00535` (iNaturalist parts follow the 63 platform parts).
- `audits/`, `card_cache/` and the shape360 flags moved under `meta/`.
- Card: caption configs named after the models; links to the retired GeoReSeT-Corpus-Fused repos removed.
- Code: dead modules and one-offs removed, one retry and one listing helper in `hub.py`, `make check` green (100%
  coverage, CRAP under 7, `ty` clean).
