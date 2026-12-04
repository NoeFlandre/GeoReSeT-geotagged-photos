# GeoReSeT geotagged photos

Code that recovers the photos behind the public links of the geotagged photo table of the GeoReSeT corpus,
stores them as Parquet in [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos),
and describes each one: SigLIP2 embeddings, a landscape score, and a one-paragraph caption.

Every step is a command, `python -m georeset_photos <command>`; the
[README](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos#pipeline) lists them in order. Heavy steps run on
Grid'5000 through the [abaca helper](abaca.md).

Start with the [status and handoff](status.md) page for what is done and what is next. The
[reference](reference.md) documents every module.
