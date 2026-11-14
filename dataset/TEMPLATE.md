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
- config_name: pano360
  data_files: "pano360/*/*.parquet"
- config_name: shape360
  data_files: "shape360/*/*.parquet"
- config_name: embeddings
  data_files: "embeddings/*/*.parquet"
- config_name: index
  data_files: "index/*.parquet"
---

# GeoReSeT geotagged photos

Photos recovered from the public links of the geotagged photo table behind
[GeoReSeT-Corpus-Fused](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Fused).
Work in progress. Generated {generated} from {index_rows} index rows.

## Stats

**{stored} of {photos} photos stored** ({share}). SigLIP2 embeddings computed for {embedded} of them.

{platform_table}

iNaturalist landscape subset (`inat_landscape`): {landscape_stored} of {landscape_photos} photos stored, and
{landscape_embedded} with an embedding. Its photos are also in `inaturalist` for {landscape_shared} of them.

Status of every photo:

{status_table}

Most common licenses among stored photos:

{license_table}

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
| `origin` | `raw` (source table), `cluster_sample` (cluster viewer data) or `inat_landscape` (landscape subset). Empty in the shards written before 2026-11-13: the index has the origin of every photo |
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

## 360° photos

Check 1, the panorama tag: photos whose image carries XMP `GPano:ProjectionType`. {pano_flagged} of
{pano_checked} stored photos carry it. Most platforms remove this metadata, so a low count does not mean few 360°
photos. The config `pano360` holds the flagged photos, whole rows, with their `projection`.

{pano_table}

## 2:1 panoramas (shape and edges)

Check 2: images at least 400 px wide and within 2% of twice as wide as high, whose left and right edges join up the
way a full-turn picture does (score between 1.5 and 3.1). {shape_flagged} of {shape_checked} stored photos are
flagged; {shape_candidates} of them are 2:1 candidates. The limits were fitted to 15 photos labelled by eye, so
treat the flagged set as a first pass to review. The config `shape360` holds the flagged photos, whole rows, with
`width`, `height` and `score`.

{shape_table}

## Licenses and limits

Each photo keeps its own license (`license`). This card does not change any license. Reuse each photo under its
license and credit its author. Some photos show people.

Links rot: a stored photo stays here, a `not_attempted` one may be gone at the source. Mapillary CDN links expire
on 2026-11-16. Coordinates are copied as they are; some are known to be wrong (see the audit repository).

Code: https://github.com/NoeFlandre/GeoReSeT-geotagged-photos
