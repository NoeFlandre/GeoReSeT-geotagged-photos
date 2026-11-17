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
- config_name: captions
  data_files: "captions/*/*.parquet"
- config_name: index
  data_files: "index/*.parquet"
---

# GeoReSeT geotagged photos

Photos recovered from the public links of the geotagged photo table behind
[GeoReSeT-Corpus-Fused](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Fused).
Work in progress. Generated {generated} from {index_rows} index rows.

## Stats

**{stored} of {photos} photos stored** ({share}). SigLIP2 embeddings computed for {embedded} of them, and a
caption written for {captioned_photos}.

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
| `scores` | landscape score of each embedded photo, see below |
| `captions` | one-paragraph description of each stored photo by Gemma 4 E4B, see below |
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

## Captions

Each stored photo gets one paragraph of plain prose describing what the photo shows: the medium (real photo,
artwork, map...), the dominant land cover of the foreground, then the context. Written by
[google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) at a fixed revision, served by vLLM in
bfloat16, with thinking off and 280 visual tokens per photo, on Grid'5000 GPUs. Each photo shard
`data/<source>/shard-NNNNN.parquet` has its caption shard `captions/<source>/shard-NNNNN.parquet`, one row per
photo with an image. {captioned_shards} shards are captioned so far:

{caption_table}

Sampling follows the model card (temperature 1.0, top_p 0.95, top_k 64) with a seed derived from the platform
and photo_id, so a photo always gets the same seed. A caption cut at its token budget (1,024 tokens) is written
again with twice the budget, up to 4,096; `finish_reason` is `stop` when it ended on its own and `length` when it
was still cut. Every row records what produced it:

| column | meaning |
|---|---|
| `platform`, `photo_id` | the photo, as in the photo shards |
| `caption` | the paragraph |
| `prompt_version`, `prompt_sha256` | the prompt (`caption-v2`, in the code repository) and the hash of its text |
| `model`, `model_revision`, `code_commit` | the model, its revision and the commit of the code |
| `temperature`, `top_p`, `top_k`, `seed` | the sampling settings |
| `image_budget`, `max_new_tokens`, `n_new_tokens`, `finish_reason` | visual tokens, token budget, tokens written, why it stopped |
| `generated_at` | UTC time of the caption |

```python
from datasets import load_dataset

captions = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "captions", split="train")
captions[0]["caption"]
```

Captions are machine-written: they can be wrong about what a photo shows, and they are not checked by a person.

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
`sigmoid(scale * cosine + bias)`, with the scale and the bias of the model. No negative prompt is used. {landscape_scored}
photos have a score.

Three thresholds per platform were chosen by eye, from the mosaics below. They are not validated. Each mosaic has one
row per band, the highest on top, with six random photos of any licence per row. The two bottom rows show the photos
that the lowest threshold removes.

{landscape_score_table}

![Landscape score mosaic, flickr](assets/landscape_score_flickr.jpg)

![Landscape score mosaic, mapillary](assets/landscape_score_mapillary.jpg)

![Landscape score mosaic, inaturalist](assets/landscape_score_inaturalist.jpg)

![Landscape score mosaic, kartaview](assets/landscape_score_kartaview.jpg)

## 2:1 panoramas (shape and edges)

Images at least 400 px wide and within 2% of twice as wide as high, whose left and right edges join up the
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
