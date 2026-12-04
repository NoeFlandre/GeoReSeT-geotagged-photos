# Status

What is done and what is next. Last update: 2026-12-04. Open items are GitHub issues labelled `pending`.

## Done

Published on the Hub as [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos):

- **Photos:** recovered from eight platforms, at most 1,000 per H3 cell, stored as Parquet shards under 50 MB, with an index of every photo of the source table.
- **Per photo:** a SigLIP2 image embedding, a landscape score, two captions (Gemma 4 E4B-it and LFM3-VL-2B) and the Harrier embedding of each caption.
- **Layout:** shard files renumbered and index parts as `part-00000` to `part-00535`; audits and the shape360 flags under `meta/`; small tables packed into files of up to 40 MB with a `shard` column (repository: 33,511 files, down from 167,008).
- **Card:** maps and caption PCA at H3 resolution 4, caption configs named after their models.
- **Explorer:** the [GeoReSeT Photos Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer) Space and its data repository, with a card.
- **Code:** package `georeset_photos`; `make check` green with 100% coverage and CRAP at most 5.

## Next

1. Remove the one-off modules, or document why each stays ([#9](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/issues/9)).
