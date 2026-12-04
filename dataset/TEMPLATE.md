---
pretty_name: GeoReSeT geotagged photos
license: other
size_categories:
- 1M<n<10M
task_categories:
- image-to-text
- image-feature-extraction
language:
- en
tags:
- geospatial
- street-level-imagery
- landscape
- image-captioning
- photos
configs:
- config_name: photos
  data_files: "data/*/*.parquet"
  default: true
- config_name: flickr
  data_files: "data/flickr/*.parquet"
- config_name: inaturalist
  data_files: "data/inaturalist/*.parquet"
- config_name: iwildcam
  data_files: "data/iwildcam/*.parquet"
- config_name: mapillary
  data_files: "data/mapillary/*.parquet"
- config_name: snapshotusa
  data_files: "data/snapshotusa/*.parquet"
- config_name: wikimedia
  data_files: "data/wikimedia/*.parquet"
- config_name: wildlife_insights
  data_files: "data/wildlife_insights/*.parquet"
- config_name: wildobs
  data_files: "data/wildobs/*.parquet"
- config_name: index
  data_files: "index/*.parquet"
- config_name: embeddings
  data_files: "embeddings/*/*.parquet"
- config_name: scores
  data_files: "scores/*/*.parquet"
- config_name: shape360
  data_files: "shape360/*/*.parquet"
- config_name: captions_gemma-4-E4B-it
  data_files: "captions/gemma-4-E4B-it/*/*.parquet"
- config_name: captions_LFM3-VL-2B
  data_files: "captions/LFM3-VL-2B/*/*.parquet"
- config_name: caption_embeddings_gemma-4-E4B-it
  data_files: "caption_embeddings/gemma-4-E4B-it/*/*.parquet"
- config_name: caption_embeddings_LFM3-VL-2B
  data_files: "caption_embeddings/LFM3-VL-2B/*/*.parquet"
---

# GeoReSeT geotagged photos

![How the dataset is made: photo links from eight platforms are stored, deduplicated and capped per H3 cell; SigLIP2 embeds and scores each photo, Gemma 4 E4B and LFM3-VL-2B caption it, Harrier embeds the captions; every table is published here, joined on the photo.](assets/pipeline.png)

**Explore the photos** on a map, search them and compare their captions in the
[GeoReSeT Photos Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer) Space.

**How much do the captions say?** [GeoReSeT Corpus Assessment](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment)
measures how well an LLM or a nearest-neighbour vote recovers the habitat and land cover under each photo from its captions.

Geotagged outdoor photos from Flickr, Mapillary and the iNaturalist landscape subset, and from other platforms, each with its coordinates, its license,
an image embedding and a written description.

The photos come from public links in the source photo table. Statistics updated
{generated}.

| | |
|---|---:|
| photos stored | **{stored}** of {photos} links ({share}) |
| photos with a caption | **{caption_count}** |
| words of captions | **{caption_words_total}** |
| photos with an embedding | **{embedded}** |

## Quick start

```python
from datasets import load_dataset

photos = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "inaturalist", split="train")
photos[0]["image"], photos[0]["lat"], photos[0]["lon"]

captions = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "captions_gemma-4-E4B-it", split="train")
captions[0]["caption"]
```

Every table joins on `platform` and `photo_id`.

## What is inside

| config | one row per | content |
|---|---|---|
| `flickr`, `mapillary` | photo | the image, its coordinates, date, license and source link |
| `inaturalist` | photo | a landscape subset of iNaturalist (see below), same columns |
| `captions_gemma-4-E4B-it` | photo | a one-paragraph description written by Gemma 4 E4B |
| `captions_LFM3-VL-2B` | photo | a second one-paragraph description, written by LFM3-VL-2B |
| `embeddings` | photo | a SigLIP2 image embedding, 768 numbers |
| `caption_embeddings_gemma-4-E4B-it` | caption | a text embedding of a Gemma caption, 1,024 numbers |
| `caption_embeddings_LFM3-VL-2B` | caption | a text embedding of an LFM caption, 1,024 numbers |
| `scores` | photo | how much the photo looks like a landscape, from 0 to 1 |
| `shape360` | photo | photos that look like 360° panoramas |
| `index` | link | every link of the source table, stored or not, and why |

The other folders: `assets/` holds the maps (`photos_*`, `captions_*` and `scores_landscape_*` files), `meta/` the rest: `meta/shape360_flags/` (the 360° check of the shapes), `meta/audits/` (reports on the platforms) and `meta/card_cache/` (the cache this card is built from, not data). In every folder, `inaturalist` means the landscape selection described below.

Files: `data/<platform>/shard-NNNNN.parquet` holds about 40 MB of photos. The tables made from them are packed:
`shards-AAAAA-BBBBB.parquet` holds the rows of photo shards AAAAA to BBBBB, and its `shard` column names the photo
shard of each row as the index does (`<platform>/shard-NNNNN.parquet`). New rows may sit in single
`shard-NNNNN.parquet` files until the next pack. The iNaturalist embeddings and scores cover photos that are not
stored too, so they count parts of their own table instead (`part-NNNNN.parquet`, `parts-AAAAA-BBBBB.parquet`,
column `part`), not photo shards. Join tables on `platform` and `photo_id`. No file is larger than 50 MB.

## Photos

{platform_table}

The images are kept as they were downloaded (the iNaturalist landscape subset: the medium size, about 500 px). Coordinates, dates and
licenses are copied from the source table and not corrected.

<details>
<summary>Why some links have no photo</summary>

{status_table}

</details>

## Captions

Each stored photo has two captions, one per model: `captions_gemma-4-E4B-it` (Gemma) and `captions_LFM3-VL-2B` (LFM). Each is one
paragraph of plain English saying what it shows: the kind of image (photo, drawing, map...), the main ground
cover in front, then the rest of the scene.

### Gemma captions (`captions_gemma-4-E4B-it`)

{caption_words_total} words in {caption_count} captions: {caption_words_mean} words and
{caption_sentences_mean} sentences per caption on average, from {caption_words_range} words.

{caption_length_table}

Words are counted between spaces, and sentences end with `.`, `!` or `?`. A caption that reached its token
budget (4,096 tokens) is counted as cut, and has `finish_reason` `length`.

How they were written: [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) at a fixed revision,
served by vLLM in bfloat16 on [Grid'5000](https://www.grid5000.fr) GPUs, with the prompt `caption-v2` of the code
repository. Sampling follows the model card (temperature 1.0, top_p 0.95, top_k 64) with a seed made from the
platform and the photo id, so a photo always gets the same seed. Each row keeps the prompt, model, revision,
sampling settings, token counts and code commit that produced it.

### LFM captions (`captions_LFM3-VL-2B`)

{lfm_caption_words_total} words in {lfm_caption_count} captions: {lfm_caption_words_mean} words and
{lfm_caption_sentences_mean} sentences per caption on average, from {lfm_caption_words_range} words.

{lfm_caption_length_table}

How they were written: [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) at revision `23387beda43c`,
served by vLLM 0.34.0 in bfloat16 on [Grid'5000](https://www.grid5000.fr) GPUs, thinking off, each photo scaled to
280 visual tokens, with the sampling settings of its model card (temperature 0.1, top_k 50, repetition penalty
1.1). Each row keeps the prompt, model, revision, sampling settings, token counts and code commit that produced it.

### Caption embeddings

Each caption has a text embedding: `caption_embeddings_gemma-4-E4B-it` for the Gemma captions and `caption_embeddings_LFM3-VL-2B` for
the LFM captions. The model is [microsoft/harrier-oss-v1-0.6b](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)
(1,024 numbers, last-token pooling, L2-normalised, stored as float16), computed on the caption behind the GeoReSeT
corpus instruction `Instruct: Identify the land use or land cover described`, on Grid'5000 GPUs.

The captions are written by machines and nobody checked them: they can be wrong.

## Embeddings and landscape score

`embeddings` holds the [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224) embedding of each stored
photo, scaled to length 1, so the dot product of two embeddings is their cosine similarity.

`scores` gives each photo its landscape score (`score_landscape`, between 0 and 1). Each embedding is compared with
one positive prompt, "a photo of a landscape", and with 23 negative prompts (animals, plants and people seen close
up, text, signs, maps, views from a car, blurred or dark photos, indoor scenes, and similar). Each comparison, a
cosine similarity, becomes a probability with the scale and the bias of the model: sigmoid(scale × cosine + bias).
The negative probabilities are standardised with the mean and spread measured on a sample of 54,082 photos from the
eight platforms. The score is the positive probability times one minus the largest negative probability, so a photo
scores high when the positive prompt fires and no negative prompt does. Most scores are very small, so the
thresholds below are in scientific notation. The prompts and their calibration are the version `landscape-v3`.

Six thresholds per platform are the 25th, 50th, 75th, 90th, 95th and 99th percentiles of its scores:

{landscape_score_table}

Each picture below shows six random photos per score band, the highest band on top. The two bottom rows are what
the lowest threshold removes.

![Landscape score, flickr](assets/scores_landscape_flickr.jpg)

![Landscape score, mapillary](assets/scores_landscape_mapillary.jpg)


![Landscape score, wikimedia](assets/scores_landscape_wikimedia.jpg)

![Landscape score, wildobs](assets/scores_landscape_wildobs.jpg)

![Landscape score, wildlife_insights](assets/scores_landscape_wildlife_insights.jpg)

![Landscape score, iwildcam](assets/scores_landscape_iwildcam.jpg)

![Landscape score, snapshotusa](assets/scores_landscape_snapshotusa.jpg)

![Landscape score, inaturalist](assets/scores_landscape_inaturalist.jpg)

For iNaturalist only the stored photos can be drawn, since the others have no image.


## iNaturalist landscape subset

`inaturalist` holds every iNaturalist photo of
[NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering)
that is its landscape selection: `{landscape_photos}` photos, of which `{landscape_stored}` are stored and
`{landscape_refused}` were refused by the host (HTTP 404). Every iNaturalist photo,
stored or not, has an embedding and the landscape score of the section above, computed the same way as for the
other platforms. The source lists some photos twice, once per observation: `embeddings` and `scores` keep the first
row of each photo, so every photo has one row in each, and the thresholds and counts above count each photo once.
The four maps use only the stored photos of this selection. Each one is explained under "Maps by platform" below.

![Photos per H3 cell, iNaturalist landscape subset](assets/photos_counts_inaturalist.png)

![Photos, PCA of their SigLIP2 embeddings, iNaturalist landscape subset](assets/photos_pca_inaturalist.png)

![Gemma captions, PCA, iNaturalist landscape subset](assets/captions_gemma_pca_inaturalist.png)

![LFM captions, PCA, iNaturalist landscape subset](assets/captions_lfm_pca_inaturalist.png)

## Maps by platform

Each platform has four maps, all from its stored photos (iNaturalist: the landscape subset):

- **Photos per H3 cell**: how many stored photos fall in each cell (H3, resolution 4).
- **Photos, PCA**: the mean SigLIP2 embedding of the photos of each cell, reduced to three principal components and drawn as red, green and blue. Cells with similar colours hold similar photos. A colour has no fixed meaning. Cells with fewer than 100 photos are drawn fainter and count less in the components.
- **Gemma captions, PCA**: the same, for the mean text embedding of each cell's captions written by Gemma 4 E4B. As for the photos, cells with fewer than 100 captions are drawn fainter and count less.
- **LFM captions, PCA**: the same, for the captions written by LFM3-VL-2B.

The caption under each picture names what it shows.

### Flickr

![Photos per H3 cell, flickr](assets/photos_counts_flickr.png)

![Photos, PCA, flickr](assets/photos_pca_flickr.png)

![Gemma captions, PCA, flickr](assets/captions_gemma_pca_flickr.png)

![LFM captions, PCA, flickr](assets/captions_lfm_pca_flickr.png)

### Mapillary

![Photos per H3 cell, mapillary](assets/photos_counts_mapillary.png)

![Photos, PCA, mapillary](assets/photos_pca_mapillary.png)

![Gemma captions, PCA, mapillary](assets/captions_gemma_pca_mapillary.png)

![LFM captions, PCA, mapillary](assets/captions_lfm_pca_mapillary.png)

### Wikimedia

![Photos per H3 cell, wikimedia](assets/photos_counts_wikimedia.png)

![Photos, PCA, wikimedia](assets/photos_pca_wikimedia.png)

![Gemma captions, PCA, wikimedia](assets/captions_gemma_pca_wikimedia.png)

![LFM captions, PCA, wikimedia](assets/captions_lfm_pca_wikimedia.png)

### wildobs

![Photos per H3 cell, wildobs](assets/photos_counts_wildobs.png)

![Photos, PCA, wildobs](assets/photos_pca_wildobs.png)

![Gemma captions, PCA, wildobs](assets/captions_gemma_pca_wildobs.png)

![LFM captions, PCA, wildobs](assets/captions_lfm_pca_wildobs.png)

### wildlife_insights

![Photos per H3 cell, wildlife_insights](assets/photos_counts_wildlife_insights.png)

![Photos, PCA, wildlife_insights](assets/photos_pca_wildlife_insights.png)

![Gemma captions, PCA, wildlife_insights](assets/captions_gemma_pca_wildlife_insights.png)

![LFM captions, PCA, wildlife_insights](assets/captions_lfm_pca_wildlife_insights.png)

### iWildCam

![Photos per H3 cell, iwildcam](assets/photos_counts_iwildcam.png)

![Photos, PCA, iwildcam](assets/photos_pca_iwildcam.png)

![Gemma captions, PCA, iwildcam](assets/captions_gemma_pca_iwildcam.png)

![LFM captions, PCA, iwildcam](assets/captions_lfm_pca_iwildcam.png)

### snapshotusa

![Photos per H3 cell, snapshotusa](assets/photos_counts_snapshotusa.png)

![Photos, PCA, snapshotusa](assets/photos_pca_snapshotusa.png)

![Gemma captions, PCA, snapshotusa](assets/captions_gemma_pca_snapshotusa.png)

![LFM captions, PCA, snapshotusa](assets/captions_lfm_pca_snapshotusa.png)

## 360° panoramas

`shape360` holds the photos at least 400 px wide, twice as wide as high, whose left and right edges join like a
full-turn picture: {shape_flagged} of {shape_checked} stored photos. The rule was fitted on 15 photos checked by
eye, so treat it as a first pass.

{shape_table}

## Columns

| column | meaning |
|---|---|
| `platform`, `photo_id` | the photo on its platform; joins every config |
| `image` | the photo (Hugging Face `Image`) |
| `lat`, `lon`, `captured_at`, `country`, `continent` | as in the source table |
| `license` | the license of the photo |
| `url`, `fetch_url` | link in the source table, link downloaded |
| `status` | `ok`, or why there is no photo (`http_404`, ...) |
| `bytes` | size of the image |
| `scene_id`, `cluster_id` | scene and cluster in the GeoReSeT corpus, when known |
| `origin` | where the row came from: `raw`, `cluster_sample` or `inaturalist` |
| `caption`, `finish_reason`, `n_new_tokens` | `captions_gemma-4-E4B-it`, `captions_LFM3-VL-2B`: the paragraph, why it stopped, its length in tokens |
| `embedding` | `embeddings`: 768 numbers; `caption_embeddings_gemma-4-E4B-it`, `caption_embeddings_LFM3-VL-2B`: 1,024 numbers |
| `score_landscape` | `scores`: the landscape score |
| `shard` | `index`: file that holds the photo |

## Licenses and limits

Every photo keeps its own license, in `license`. Reuse a photo under its license and credit its author.

<details>
<summary>Most common licenses</summary>

{license_table}

</details>

- Some photos show people.
- Some coordinates are wrong, as in the source.
- Links rot: a stored photo stays here, a missing one may be gone at the source. Signed Mapillary links have expired.

Code: [NoeFlandre/GeoReSeT-geotagged-photos](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos)

## Citation

```bibtex
@misc{{flandre2026georesetphotos,
  author       = {{Flandre, No{{\'e}}}},
  title        = {{GeoReSeT geotagged photos}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\url{{https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos}}}}
}}
```
