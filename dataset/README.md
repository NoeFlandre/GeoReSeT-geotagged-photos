---
pretty_name: GeoReSeT geotagged photos
license: other
tags:
- geospatial
- street-level-imagery
- openstreetmap
- land-use
- photos
configs:
- config_name: mapillary
  data_files: "data/mapillary/*.parquet"
- config_name: inaturalist
  data_files: "data/inaturalist/*.parquet"
- config_name: flickr
  data_files: "data/flickr/*.parquet"
- config_name: kartaview
  data_files: "data/kartaview/*.parquet"
- config_name: index
  data_files: "index/*.parquet"
---

# GeoReSeT geotagged photos

Photos recovered from the public links of the geotagged photo table behind
[GeoReSeT-Corpus-Fused](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Fused).
Private, work in progress. Generated 2026-11-13 from 7,237,969 index rows.

## Stats

**460,060 of 7,237,969 photos stored** (6.4%).

| platform | photos | stored | share | median size |
|---|---:|---:|---:|---:|
| mapillary | 3,684,835 | 110,950 | 3.0% | 83 KB |
| flickr | 2,546,251 | 261,358 | 10.3% | 67 KB |
| wikimedia | 836,052 | 0 | 0.0% | n/a |
| inaturalist | 106,206 | 85,912 | 80.9% | 140 KB |
| kartaview | 50,459 | 1,840 | 3.6% | 290 KB |
| snapshotusa | 8,271 | 0 | 0.0% | n/a |
| wildobs | 4,542 | 0 | 0.0% | n/a |
| wildlife_insights | 696 | 0 | 0.0% | n/a |
| iwildcam | 657 | 0 | 0.0% | n/a |

Status of every photo:

| status | photos |
|---|---:|
| no_public_link_mapillary_key | 3,573,883 |
| not_attempted | 2,283,426 |
| no_public_link_local_path | 850,218 |
| ok | 460,060 |
| no_public_link_kartaview_key | 48,619 |
| http_404 | 16,086 |
| http_403 | 5,107 |
| http_410 | 570 |

Most common licenses among stored photos:

| license | stored photos |
|---|---:|
| All Rights Reserved | 218,622 |
| CC BY-SA 4.0 | 113,638 |
| CC BY-NC 4.0 | 86,720 |
| CC BY-NC-SA 2.0 | 9,250 |
| CC BY-NC-ND 2.0 | 7,917 |
| CC BY 2.0 | 7,193 |
| CC BY-SA 2.0 | 5,494 |
| CC BY-NC 2.0 | 5,195 |

## Configs

| config | content |
|---|---|
| `mapillary`, `inaturalist`, `flickr`, `kartaview` | stored photos of one platform. One row per attempt, image in `image` |
| `index` | every photo of the source table, one row each, no image bytes |

## Use

```python
from datasets import load_dataset

ds = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "inaturalist", split="train")
ds[0]["image"]  # the photo (Hugging Face Image feature)
ds[0]["lat"]  # coordinates as in the source table
```

Filter the index to find what is missing and why: `status` tells the reason.

## Schema

| column | meaning |
|---|---|
| `image` | photo bytes and file name. Null when the download failed |
| `origin` | `raw` (source table) or `cluster_sample` (cluster viewer data) |
| `platform`, `photo_id` | id of the photo on its platform |
| `status` | `ok`, or the failure (`http_404`, ...). In the index: the reason no image is stored |
| `url`, `fetch_url` | link in the source, and the link downloaded (iNaturalist: medium size) |
| `bytes` | size of the image |
| `lat`, `lon`, `captured_at`, `license`, `country`, `continent` | as in the source table, not corrected |
| `scene_id`, `cluster_id` | scene of the GeoReSeT corpus, cluster of the source, when known |
| `url_expires` | signed links only: expiry as hex Unix time |
| `shard` | index only: file that holds the stored image |

## Licenses and limits

Each photo keeps its own license (`license`). This card does not change any license. Reuse each photo under its
license and credit its author. Some photos show people.

Links rot: a stored photo stays here, a `not_attempted` one may be gone at the source. Mapillary CDN links expire
on 2026-11-16. Coordinates are copied as they are; some are known to be wrong (see the audit repository).

Code: https://github.com/NoeFlandre/GeoReSeT-geotagged-photos
