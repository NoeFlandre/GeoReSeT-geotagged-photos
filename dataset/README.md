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
- config_name: inat_landscape
  data_files: "data/inat_landscape/*.parquet"
- config_name: shape360
  data_files: "shape360/*/*.parquet"
- config_name: embeddings
  data_files: "embeddings/*/*.parquet"
- config_name: scores
  data_files: "scores/*/*.parquet"
- config_name: index
  data_files: "index/*.parquet"
---

# GeoReSeT geotagged photos

Photos recovered from the public links of the geotagged photo table behind
[GeoReSeT-Corpus-Fused](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Fused).
Work in progress. Generated 2026-11-16 from 9,428,689 index rows.

## Stats

**4,922,467 of 9,428,689 photos stored** (52.2%). SigLIP2 embeddings computed for 4,922,467 of them.

| platform | photos | stored | share | median size |
|---|---:|---:|---:|---:|
| mapillary | 3,684,835 | 110,950 | 3.0% | 83 KB |
| flickr | 2,546,251 | 2,533,244 | 99.5% | 67 KB |
| inat_landscape | 2,190,720 | 2,190,521 | 100.0% | 130 KB |
| wikimedia | 836,052 | 0 | 0.0% | n/a |
| inaturalist | 106,206 | 85,912 | 80.9% | 140 KB |
| kartaview | 50,459 | 1,840 | 3.6% | 290 KB |
| snapshotusa | 8,271 | 0 | 0.0% | n/a |
| wildobs | 4,542 | 0 | 0.0% | n/a |
| wildlife_insights | 696 | 0 | 0.0% | n/a |
| iwildcam | 657 | 0 | 0.0% | n/a |

iNaturalist landscape subset (`inat_landscape`): 2,190,521 of 2,190,720 photos stored, and
2,190,521 with an embedding. Its photos are also in `inaturalist` for 298 of them.

Status of every photo:

| status | photos |
|---|---:|
| ok | 4,922,467 |
| no_public_link_mapillary_key | 3,573,883 |
| no_public_link_local_path | 850,218 |
| no_public_link_kartaview_key | 48,619 |
| http_404 | 23,361 |
| http_403 | 5,107 |
| http_410 | 5,034 |

Most common licenses among stored photos:

| license | stored photos |
|---|---:|
| All Rights Reserved | 2,123,800 |
| CC-BY-NC | 1,803,340 |
| CC-BY | 330,538 |
| CC BY-SA 4.0 | 121,174 |
| CC BY-NC-SA 2.0 | 94,124 |
| CC BY-NC 4.0 | 93,322 |
| CC BY-NC-ND 2.0 | 77,802 |
| CC BY 2.0 | 66,835 |

## Configs

| config | content |
|---|---|
| `mapillary`, `inaturalist`, `flickr`, `kartaview` | stored photos of one platform. One row per attempt, image in `image` |
| `inat_landscape` | the iNaturalist landscape subset, see below. Same layout as the platforms above |
| `embeddings` | SigLIP2 image embedding (768 values, unit length) of each stored photo, with its platform and photo_id |
| `index` | every photo of the source table, one row each, no image bytes; `embedded` tells whether it has an embedding |

## Use

```python
from datasets import load_dataset

ds = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "inaturalist", split="train")
ds[0]["image"]  # the photo (Hugging Face Image feature)
ds[0]["lat"]  # coordinates as in the source table
```

Filter the index to find what is missing and why: `status` tells the reason.

## Embeddings

Model `google/siglip2-base-patch16-224`, run on CPU in bfloat16, normalised to unit length. Join an embedding to its
photo with `platform` and `photo_id`. Similar photos have high cosine similarity (a dot product here).

```python
from datasets import load_dataset

emb = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "embeddings", split="train")
emb[0]["embedding"]  # 768 floats
```

## Schema

| column | meaning |
|---|---|
| `image` | photo bytes and file name. Null when the download failed |
| `origin` | `raw` (source table), `cluster_sample` (cluster viewer data) or `inat_landscape` (landscape subset). |
| `platform`, `photo_id` | id of the photo on its platform |
| `status` | `ok`, or the failure (`http_404`, ...). In the index: the reason no image is stored |
| `url`, `fetch_url` | link in the source, and the link downloaded (iNaturalist: medium size) |
| `bytes` | size of the image |
| `lat`, `lon`, `captured_at`, `license`, `country`, `continent` | as in the source table, not corrected |
| `scene_id`, `cluster_id` | scene of the GeoReSeT corpus, cluster of the source, when known |
| `url_expires` | signed links only: expiry as hex Unix time |
| `shard` | index only: file that holds the stored image |

## iNaturalist landscape subset

The photos with `score_contrast` at least 0.04 in
[NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering)
(config `contrast_ge_0_04`), read only. One row per photo, at its 500 px image. Its SigLIP2 embeddings are copied
from that dataset: the same model, stored there as float16 and not scaled, kept here as float32 scaled to unit
length, in `embeddings/inat_landscape/`. Scores and licenses as in that dataset.

**Both maps below use only the iNaturalist landscape photos with `score_contrast` at least 0.04 (the subset above).
No other photo of this dataset is used.** Source: [NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering),
config `contrast_ge_0_04`, read only.

![Photos per H3 cell, iNaturalist landscape photos with score_contrast at least 0.04](assets/inat_landscape_counts.png)

![What the photos of each H3 cell show, as a colour (PCA of the embeddings of the same photos)](assets/inat_landscape_pca.png)

## Landscape score

Each stored photo of the four platforms (not `inat_landscape`, which has its own scores) has a score in the config
`scores`, column `score_landscape`: its SigLIP2 embedding against the prompt "a photo of a landscape", as in
[NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering). It is
`sigmoid(scale * cosine + bias)`, with the scale and the bias of the model. No negative prompt is used. 2,731,946
photos have a score.

Three thresholds per platform were chosen by eye, from the mosaics below. They are not validated. Each mosaic has one
row per band, the highest on top, with six random photos of any licence per row. The two bottom rows show the photos
that the lowest threshold removes.

| platform | scored photos | thresholds | at or above the 1st | at or above the 2nd | at or above the 3rd |
|---|---:|---:|---:|---:|---:|
| flickr | 2,533,244 | 0.002 / 0.007 / 0.02 | 524,576 | 255,621 | 103,762 |
| mapillary | 110,950 | 0.002 / 0.004 / 0.007 | 11,185 | 4,863 | 2,343 |
| inaturalist | 85,912 | 0.001 / 0.003 / 0.006 | 5,630 | 2,772 | 1,640 |
| kartaview | 1,840 | 0.001 / 0.002 / 0.005 | 460 | 219 | 41 |

![Landscape score mosaic, flickr](assets/landscape_score_flickr.jpg)

![Landscape score mosaic, mapillary](assets/landscape_score_mapillary.jpg)

![Landscape score mosaic, inaturalist](assets/landscape_score_inaturalist.jpg)

![Landscape score mosaic, kartaview](assets/landscape_score_kartaview.jpg)

## 2:1 panoramas (shape and edges)

Images at least 400 px wide and within 2% of twice as wide as high, whose left and right edges join up the
way a full-turn picture does (score between 1.5 and 3.1). 3,852 of 4,922,467 stored photos are
flagged; 20,740 of them are 2:1 candidates. The limits were fitted to 15 photos labelled by eye, so
treat the flagged set as a first pass to review. The config `shape360` holds the flagged photos, whole rows, with
`width`, `height` and `score`.

| platform | stored photos checked | 2:1 candidates | flagged | share |
|---|---:|---:|---:|---:|
| flickr | 2,533,244 | 9,176 | 1,567 | 0.06% |
| inat_landscape | 2,190,521 | 3,296 | 33 | 0.00% |
| mapillary | 110,950 | 8,168 | 2,250 | 2.03% |
| inaturalist | 85,912 | 89 | 0 | 0.00% |
| kartaview | 1,840 | 11 | 2 | 0.11% |

## Licenses and limits

Each photo keeps its own license (`license`). This card does not change any license. Reuse each photo under its
license and credit its author. Some photos show people.

Links rot: a stored photo stays here, a `not_attempted` one may be gone at the source. Mapillary CDN links expire
on 2026-11-16. Coordinates are copied as they are; some are known to be wrong (see the audit repository).

Code: https://github.com/NoeFlandre/GeoReSeT-geotagged-photos
