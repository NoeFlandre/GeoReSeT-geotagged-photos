# GeoReSeT geotagged photos

Recovers the photos behind the public links of the geotagged photo table of the GeoReSeT corpus, and stores them as
Parquet on the Hugging Face Hub.

- Dataset (private, work in progress): https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos
- Source table (read only): https://huggingface.co/datasets/NoeFlandre/geo-rag-scenes-raw
- Cluster viewer data (read only): https://huggingface.co/buckets/NoeFlandre/ananthu-data
- Audit of the scene photos (findings, subset, viewer): https://github.com/NoeFlandre/GeoReSeT-Corpus-Fused-audit

## Pipeline

```
manifest   every photo with a public https link                 -> manifest.parquet (local)
landscape  the iNaturalist landscape subset, read only, as manifest rows (source inat_landscape)
fetch      download per source, shards of about 40 MB of images -> data/<source>/shard-NNNNN.parquet
embed      SigLIP2 embedding of each stored photo (GPU if any)   -> embeddings/<source>/shard-NNNNN.parquet
landscape_embeddings  copy the subset's embeddings, read only    -> embeddings/inat_landscape/part-NNNNN.parquet
reshard    split any Parquet file above 50 MB, same rows         -> replaces the big files, one commit per group
index      status of every photo of the source table             -> index/part-NNNNN.parquet
landscape-score   landscape score of each embedded photo (sigmoid, one prompt; Grid'5000) -> scores/<source>/shard-NNNNN.parquet
landscape-mosaic  three thresholds per source, one mosaic each (preview, then publish)  -> assets/landscape_score_<source>.jpg
maps       the two maps of the landscape subset                  -> dataset/assets/*.png
card       dataset card, statistics computed from the index       -> README.md of the dataset
verify     every file under 50 MB, every photo stored once        -> report, exit status 1 on failure
```

Every step is a command: `python -m recovery <command>`. `python -m recovery` lists the commands, and
`python -m recovery <command> --help` shows the options of one. Inputs and work files come from the environment:
`AUDIT_ROOT` (folder with `raw/`, `ananthu/`, `data/photos/`), `RECOVERY_ROOT` (work folder), `HF_TOKEN` (write
token, never committed).

Every Parquet file on the Hub stays under 50 MB so the Hub can preview it. The Hub allows 128 commits per hour, so
writes are batched: `CommitBuffer` sends about 1 GB per commit, and a re-shard group commits its new files and its
deletions together, atomically.

## Quick start

```bash
uv sync
export AUDIT_ROOT=/path/to/inputs RECOVERY_ROOT=/path/to/work HF_TOKEN=...
PYTHONPATH=src uv run python -m recovery manifest
PYTHONPATH=src uv run python -m recovery landscape                      # the iNaturalist landscape subset
PYTHONPATH=src uv run python -m recovery fetch --source mapillary --workers 16
PYTHONPATH=src uv run python -m recovery fetch --source inaturalist --workers 8
PYTHONPATH=src uv run python -m recovery fetch --source flickr --workers 4
PYTHONPATH=src uv run python -m recovery fetch --source kartaview --workers 4
PYTHONPATH=src uv run python -m recovery fetch --source inat_landscape --workers 16
PYTHONPATH=src uv run python -m recovery embed --source mapillary        # one run per computed source
PYTHONPATH=src uv run python -m recovery landscape-embeddings
PYTHONPATH=src uv run python -m recovery reshard --source kartaview      # once per source, after its fetch
PYTHONPATH=src uv run python -m recovery index
PYTHONPATH=src uv run python -m recovery shape
PYTHONPATH=src uv run python -m recovery landscape-score       # heavy: run on Grid'5000 (scripts/g5k/landscape.oar)
PYTHONPATH=src uv run python -m recovery landscape-mosaic preview
PYTHONPATH=src uv run python -m recovery landscape-mosaic publish
PYTHONPATH=src uv run python -m recovery maps
PYTHONPATH=src uv run python -m recovery card
PYTHONPATH=src uv run python -m recovery origin                         # once, for shards stored without origin
PYTHONPATH=src uv run python -m recovery verify
```

`fetch` resumes: photos already on the Hub with status `ok`, or refused for good (`http_403`, `http_404`, `http_410`), are skipped. `reshard` is idempotent: a file is
only touched while it is above the limit.

## Layout

| path | what |
|---|---|
| `src/recovery/cli.py` | the commands: `python -m recovery <command>` |
| `src/recovery/__main__.py` | runs the command line |
| `src/recovery/config.py` | input and work folders and the token, from the environment |
| `src/recovery/schema.py` | Parquet columns, Hugging Face features (`Image` for the photo bytes), size limits |
| `src/recovery/hub.py` | every read and write on the dataset repo; batched commits |
| `src/recovery/manifest.py` | the photos with a public link |
| `src/recovery/download.py` | one download with curl, retries and back-off |
| `src/recovery/fetch.py` | shards of images: download, write Parquet, stage for commit |
| `src/recovery/embed.py` | SigLIP2 embeddings of the stored photos, computed on CPU |
| `src/recovery/landscape.py` | the iNaturalist landscape subset as manifest rows |
| `src/recovery/landscape_embeddings.py` | copy of the subset's embeddings from the source dataset |
| `src/recovery/maps.py` | the two maps of the subset: photos per cell, PCA colours |
| `src/recovery/reshard.py` | split the Parquet files above the limit, atomically |
| `src/recovery/index.py` | status of every photo of the source table, in parts |
| `src/recovery/card.py` | the dataset card, statistics computed from the index |
| `src/recovery/verify.py` | checks on the Hub: file sizes and duplicate photos |
| `dataset/TEMPLATE.md` | prose of the dataset card |
| `tests/` | tests, no network (an in-memory hub in `tests/fakes.py`) |
| `tools/crap.py` | CRAP score per function |

## Quality

```bash
make check     # ruff format and lint, ty, pytest with 100% branch coverage, CRAP < 6
make mutate    # mutation testing with mutmut
```
