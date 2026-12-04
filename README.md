# GeoReSeT geotagged photos

[![CI](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/actions/workflows/ci.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/release/NoeFlandre/GeoReSeT-geotagged-photos)](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/releases)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/GeoReSeT-geotagged-photos?color=blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![Dataset on the Hub](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-GeoReSeT--geotagged--photos-yellow)](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/GeoReSeT-geotagged-photos/)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/actions/workflows/ci.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

![How the dataset is made](dataset/assets/pipeline.png)

Recovers the photos behind the public links of the geotagged photo table of the GeoReSeT corpus, stores them as
Parquet on the Hugging Face Hub, and describes each one: a SigLIP2 embedding, a landscape score, two one-paragraph
captions (Gemma 4 E4B-it and LFM3-VL-2B) and their Harrier embeddings. All the heavy work runs on
[Grid'5000](https://www.grid5000.fr).

- Dataset: [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos)
- Source photo table and cluster viewer data (read only): the `NoeFlandre/ananthu-data` bucket on the Hub

What is done and what is next: [docs/status.md](docs/status.md).

## Pipeline

```
# Photos
manifest              every photo with a public https link                        -> manifest.parquet (local)
landscape             the iNaturalist landscape subset, as manifest rows (source inaturalist)
fetch                 download per source, shards of about 40 MB of images        -> data/<source>/shard-NNNNN.parquet
mapillary-fetch       the mapillary:// rows through the Graph API, capped          -> data/mapillary/shard-NNNNN.parquet
platform-density      photos per H3 cell of each platform against the cap of 1,000 (report)
cap                   the photos above the cap of 1,000 per H3 cell, seeded (no change on the Hub)
rewrite-cap           remove those photos from the shards, the index and the flags
index                 status of every photo of the source table                   -> index/part-NNNNN.parquet
shape                 2:1 shape and edge check of the stored images               -> meta/shape360/

# Image embeddings and landscape score
embed                 SigLIP2 embedding of each stored photo                      -> embeddings/<source>/shard-NNNNN.parquet
landscape-embeddings  the subset's embeddings, copied read only                   -> embeddings/inaturalist/part-NNNNN.parquet
inat-port             one iNaturalist embedding file, float16 at unit length
landscape-score       landscape score of each embedded photo (one prompt)         -> scores/<source>/shard-NNNNN.parquet
landscape-mosaic      three thresholds per source, one mosaic each                -> assets/scores_landscape_<source>.jpg

# Captions, by Gemma 4 E4B-it and LFM3-VL-2B
dispatch              caption workers on Grid'5000 GPUs until every shard is done -> captions/<model>/<source>/shard-NNNNN.parquet
caption               one caption worker (run by dispatch, one GPU)
caption-embed         Harrier embedding of each caption                           -> caption_embeddings/<model>/<source>/
caption-embed-queue   the same, for the shards of a site queue (GPU)
caption-pca           PCA maps of the caption embeddings, per platform            -> assets/

# Publication
pack                  fold small per-shard files into packs, on a Hub pull request
reshard               split any Parquet file above 50 MB, same rows               -> replaces the big files, one commit per group
maps                  two maps (counts, PCA) of each subset, landscape and platforms -> assets/*.png
card                  dataset card, statistics computed from the index            -> README.md of the dataset
explorer              the sample of the explorer Space (plan, thumbs, assemble, publish) -> the Space and its data repository
verify                every file under 50 MB, one file per shard number, each photo once -> report, exit status 1 on failure

# Audits and repairs
camera-traps-audit    H3 overlap and duplicates between the camera-trap sources (report)
gaps                  stored photos with no caption, per platform and shard
inat-index            index rows of the iNaturalist photos not stored
inat-gap              the iNaturalist photo ids of the index, the images and the embeddings
inat-duplicates       photos listed twice in the iNaturalist embeddings and scores
inat-dedupe           keep one row per iNaturalist photo in the embeddings and scores
dedupe                keep one copy of each iNaturalist photo stored in several shards
index-recovered       mark the recovered Mapillary photos as stored in the index
drop                  delete one platform: index rows, files and images
purge                 drop the photos whose index row names a missing shard
```

Every step is a command: `python -m georeset_photos <command>`. `python -m georeset_photos` lists them, and
`python -m georeset_photos <command> --help` shows the options of one. Inputs and work files come from the environment:
`AUDIT_ROOT` (folder with `raw/`, `ananthu/`, `data/photos/`), `RECOVERY_ROOT` (work folder), `HF_TOKEN` (write
token, never committed).

Every Parquet file on the Hub stays under 50 MB so the Hub can preview it, and no folder holds more than 10,000
files. The Hub allows 128 commits per hour, so writes are batched: `CommitBuffer` sends about 1 GB per commit, a
re-shard group commits its new files and its deletions together, and the caption dispatcher is the only writer
of the captions, at most one commit of up to 1,000 files every 10 minutes. A rate-limited commit (429) waits and
tries again.

`fetch` resumes: photos already on the Hub with status `ok`, or refused for good (`http_403`, `http_404`,
`http_410`), are skipped. `reshard` is idempotent. The captions resume from the Hub: a shard with a caption file is
never captioned again.

## Grid'5000

### Captions

`python -m georeset_photos dispatch` keeps caption workers running on every suitable GPU of Grid'5000 until every photo
shard has its caption file on the Hub. It runs in an Abaca CPU job on Nancy and reaches the other sites through
their frontends over ssh. Each site has a work folder in its home directory (`georeset-work`):

```
queue/<source>/<shard>        shards waiting for a worker of the site
claimed/<job>/<source>/<shard>  shards a worker took (an atomic rename, so a shard has one worker)
outbox/<source>/<shard>       finished caption files, waiting for the dispatcher
READY                         version of the prepared caption environment of the site
```

Every minute the dispatcher (`src/georeset_photos/g5k/plan.py` decides, `dispatch.py` acts):

- gives the shards of ended workers back to their queue, and keeps a dozen shards queued per running worker,
  taking shards back from sites with no running worker so the end of the run is never stuck on one site;
- collects the outboxes and commits their captions to the Hub every 10 minutes;
- submits one-GPU workers on the Abaca pools of `src/georeset_photos/g5k/policy.py` (NVIDIA, bfloat16, 40 GB or more: 31
  clusters on 4 sites; `--abaca-only`, so no default queue and no besteffort), at most 100 at once, keeping at most 2
  waiting jobs per cluster, and none the work left does not need;
- prepares a site that lacks the caption environment (`scripts/g5k/prepare.sh`: the vLLM virtualenv packed as
  one file and the model files, about 20 GB);
- leaves a cluster alone for 2 hours after two of its workers ended without a shard.

A worker (`scripts/g5k/caption_worker.sh`, then `python -m georeset_photos caption`) unpacks the environment on its
node, copies the model into memory, and sizes vLLM to its GPU: 256 sequences at once on 40-48 GB, 512 on 80-96 GB,
768 on 140 GB, with twice as many photos per call, made of whole shards. The next shards are read from the Hub
and decoded while the GPU works. It stops claiming 20 minutes before its 4-hour walltime, or after 5 minutes
with an empty queue.

The dispatcher job lasts 12 hours and first queues its successor (`oarsub -a`), which starts when it ends for any
reason. It stops, and cancels its successor, once every caption is on the Hub, then submits a CPU job that
rebuilds the dataset card.

### Usage policy

The rules come from the [usage policy](https://www.grid5000.fr/w/Grid5000:UsagePolicy) and the
[Abaca page](https://www.grid5000.fr/w/Production), and are tested in `tests/test_g5k_policy.py`:

- Abaca clusters (Grenoble, Nancy, Rennes, Sophia): the Abaca queue at any time, 4-hour jobs; no advance
  reservations. All caption and embedding work runs here (`dispatch --abaca-only`, `cpu_job.sh embed`).
- Other clusters: the default queue only outside working days 09:00-19:00 (Paris), with a walltime that ends 30
  minutes before the next 09:00; a waiting job that could still cross 09:00 is cancelled. In working hours they are
  used only in the besteffort queue.
- Besteffort: at most 12 jobs at once, as approved by the Grid'5000 staff for this project.
- Nothing runs on a frontend but ssh commands, `oarsub`, and the small work-folder script.

Check any time with `usagepolicycheck -t` on a frontend.

### Start, follow, stop

Copy the code to Nancy (from a laptop, or any machine with the repository):

```bash
rsync -az --delete --exclude .venv -e "ssh -J <login>@access.grid5000.fr" ./ <login>@<site>.grid5000.fr:georeset/
```

Start the dispatcher (does nothing if one is running or waiting):

```bash
ssh -J <login>@access.grid5000.fr <login>@<site>.grid5000.fr bash georeset/scripts/g5k/start.sh
```

Follow progress (refreshes every minute; Ctrl-C to leave, the run goes on):

```bash
ssh -t -J <login>@access.grid5000.fr <login>@<site>.grid5000.fr 'TERM=xterm-256color watch -t -n 60 python3 georeset/src/georeset_photos/g5k/status.py georeset-work/status.json'
```

Stop everything: `oardel` the `gdisp` jobs on Nancy, then the `gcap-*` and `gprep` jobs on each site
(`oarstat -u`). Shards claimed by a stopped worker go back to the queue at the next start.

Logs: `georeset-work/logs/<job id>.{out,err}` on each site.

### Other heavy steps

`scripts/g5k/cpu_job.sh COMMAND [OPTIONS]` runs any pipeline command on a CPU node, with the dependencies in the
node's `/tmp`. Embeddings of new shards run this way, one job per part of a source, on Abaca:

```bash
oarsub -q abaca -p gpu_count=0 -l core=8,walltime=4:00 -O georeset-work/logs/%jobid%.out \
    -E georeset-work/logs/%jobid%.err "bash georeset/scripts/g5k/cpu_job.sh embed --source mapillary --part 0/8 --budget-minutes 200"
```

`scripts/g5k/when_done.sh "JOB IDS" COMMAND` waits until the given jobs have ended, then runs COMMAND. Use it to run
`index-recovered` once a copy job that rewrites the index has finished.

Any other command runs the same way, for example `card`:

```bash
oarsub -q abaca -p gpu_count=0 -l host=1,walltime=1:00 -O georeset-work/logs/%jobid%.out \
    -E georeset-work/logs/%jobid%.err "bash georeset/scripts/g5k/cpu_job.sh card"
```

For example `landscape-score`, `landscape-mosaic preview --out <preview folder>`, `landscape-mosaic publish`,
`card`, `verify`, `index-recovered --expected 2000`, and `mapillary-fetch --limit 2000` (with the Graph API token
in `<token file>`, mode 600).

### The explorer Space

The [explorer Space](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer) shows a sample of about
219,000 openly licensed photos: at most 24 per H3 cell of resolution 3, one of each platform before a second of
any, with a WebP thumbnail, both captions and both caption embeddings each. One CPU job builds it from one commit
of the dataset (about 1 hour: it reads every image shard once) and sends it, with the code of `space/`, to the
Space:

```bash
oarsub -q abaca -p gpu_count=0 -l host=1,walltime=4:00 -O georeset-work/logs/%jobid%.out \
    -E georeset-work/logs/%jobid%.err "bash georeset/scripts/g5k/cpu_job.sh explorer all --revision <commit> --workers 16"
```

`explorer publish --code-only --revision <commit>` updates the code alone. Only openly licensed photos are kept, each
credited with a link to its source page (`src/georeset_photos/attribution.py`); see `space/README.md`.

## Quick start (CPU steps)

```bash
uv sync
export AUDIT_ROOT=/path/to/inputs RECOVERY_ROOT=/path/to/work HF_TOKEN=...
uv run georeset-photos manifest
uv run georeset-photos fetch --source mapillary --workers 16
uv run georeset-photos embed --source mapillary
uv run georeset-photos index
uv run georeset-photos card
uv run georeset-photos verify
```

## Layout

| path | what |
|---|---|
| `src/georeset_photos/cli.py` | the commands: `python -m georeset_photos <command>` |
| `src/georeset_photos/config.py` | input and work folders and the token, from the environment |
| `src/georeset_photos/schema.py` | Parquet columns, Hugging Face features (`Image` for the photo bytes), size limits |
| `src/georeset_photos/hub.py` | every read and write on the dataset repo; batched commits |
| `src/georeset_photos/manifest.py`, `landscape.py` | the photos with a public link; the iNaturalist landscape subset |
| `src/georeset_photos/download.py`, `fetch.py` | one download with retries; shards of images |
| `src/georeset_photos/mapillary_fetch.py`, `index_recovered.py` | the mapillary:// photos through the Graph API |
| `src/georeset_photos/embed.py`, `landscape_embeddings.py` | SigLIP2 embeddings |
| `src/georeset_photos/landscape_score.py`, `landscape_mosaic.py` | landscape score and its mosaics |
| `src/georeset_photos/caption.py`, `model.txt`, `prompts/` | the caption worker, the model revision, the prompts |
| `src/georeset_photos/g5k/` | Grid'5000: pools and policy, OAR, site work folders, planning, the dispatcher, progress |
| `src/georeset_photos/maps.py`, `card.py`, `verify.py` | maps, dataset card, checks on the Hub |
| `src/georeset_photos/explorer.py`, `attribution.py` | the sample of the explorer Space; licenses and credits of the photos shown |
| `space/` | the [explorer Space](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer): map, search, caption comparison (its own README) |
| `src/georeset_photos/shape.py` | the 360° shape check; its flags in `meta/shape360_flags/` |
| `src/georeset_photos/cap.py`, `platform_density.py`, `camera_traps_audit.py` | density cap; audits in `meta/audits/` |
| `scripts/g5k/` | job scripts: dispatcher, worker, site preparation, CPU steps; `caption-env/` (vLLM) |
| `dataset/TEMPLATE.md` | prose of the dataset card |
| `tools/hero/`, `dataset/assets/pipeline.png` | the hand-drawn pipeline at the top of the card (Node, rough.js; `make hero`) |
| `tests/` | tests, no network (an in-memory hub in `tests/fakes.py`) |
| `tools/crap.py` | CRAP score per function |

## Quality

```bash
make check     # ruff, vulture (dead code), pylint (duplicate code), ty, pytest with 100% branch coverage, CRAP < 6 (space/ keeps its own threshold, 7)
make mutate    # mutation testing with mutmut
```

Run them on a Grid'5000 node too, for example in an Abaca CPU job.

How to report a problem, set up and send a pull request: [CONTRIBUTING.md](CONTRIBUTING.md).

## Part of GeoReSeT

GeoReSeT collects, filters and evaluates geolocated text and photos that describe the Earth's surface.
It has three repositories, each with its dataset on the Hugging Face Hub:

| Repository | Dataset | What it does |
|---|---|---|
| [GeoReSeT-Corpus](https://github.com/NoeFlandre/GeoReSeT-Corpus) | [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) | Builds the corpus: multilingual sentences tied to OpenStreetMap polygons, labelled for land-use relevance by two LLMs, translated to English and embedded. |
| [GeoReSeT-geotagged-photos](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos) | [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) | Recovers geotagged photos from public platforms and describes each one: two captions, their embeddings and a landscape score. |
| [GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment) | [`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment) | Evaluates both: how well an LLM or a nearest-neighbour vote recovers the EUNIS habitat or WorldCover land cover of a place from its sentences or its photo captions. |

The corpus and the photos are built independently; the assessment reads both, each pinned to a fixed revision.
All heavy computation runs on [Grid'5000](https://www.grid5000.fr). Each repository's `docs/status.md` says what is
done and what is next; open items are GitHub issues labelled `pending`.

## Citation

If you use this code or its dataset, please cite it; see [`CITATION.cff`](CITATION.cff) (GitHub shows it under "Cite this repository").

## License

The code is released under the [MIT License](LICENSE). Every photo in the dataset keeps its own license, given per row and on the dataset card.
