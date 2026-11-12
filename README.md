# GeoReSeT geotagged photos

Code that recovers photos from the links of the geotagged photo table behind the GeoReSeT corpus, and stores them as
Parquet on Hugging Face.

- Dataset (private for now): https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos
- Photos source table (read only): https://huggingface.co/datasets/NoeFlandre/geo-rag-scenes-raw
- Cluster viewer data (read only): bucket https://huggingface.co/buckets/NoeFlandre/ananthu-data
- Audit of the scene photos (findings, subset, viewer): https://github.com/NoeFlandre/GeoReSeT-Corpus-Fused-audit

## Layout

| path | what |
|---|---|
| `recovery/common.py` | the Parquet schema (`Image` feature), the Hub repo id, helpers that read what is already stored |
| `recovery/build_manifest.py` | lists every photo that has a public https link (manifest) |
| `recovery/fetch_photos.py` | downloads photos for one source and uploads one Parquet shard per 1,000 photos |
| `recovery/build_index.py` | builds `index/photos_all.parquet`: status of every photo of the source table |
| `dataset/README.md` | the dataset card (uploaded as the dataset README) |

See [recovery/README.md](recovery/README.md) for the steps and [dataset/README.md](dataset/README.md) for the schema.

## Run

```bash
pip install polars pyarrow numpy huggingface_hub
export AUDIT_ROOT=/path/with/raw/and/ananthu     # raw/geo_space_cleaned.parquet, ananthu/cluster_samples_k_40000_data.js, data/photos
export RECOVERY_ROOT=/path/to/work               # manifest, shards, index
export HF_TOKEN=...                              # a write token. Never commit it
python recovery/build_manifest.py
python recovery/fetch_photos.py --source mapillary --workers 16
python recovery/fetch_photos.py --source inaturalist --workers 8
python recovery/fetch_photos.py --source flickr --workers 4
python recovery/fetch_photos.py --source kartaview --workers 4
python recovery/build_index.py
```

Every output is Parquet. Nothing is stored as tar, JSON or CSV.
