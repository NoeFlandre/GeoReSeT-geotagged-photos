---
pretty_name: GeoReSeT geotagged photos
license: other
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
- config_name: mapillary
  data_files: "data/mapillary/*.parquet"
- config_name: flickr
  data_files: "data/flickr/*.parquet"
- config_name: inaturalist
  data_files: "data/inaturalist/*.parquet"
- config_name: captions
  data_files: "captions/gemma-4-E4B-it/*/*.parquet"
- config_name: embeddings
  data_files: "embeddings/*/*.parquet"
- config_name: captions_lfm
  data_files: "captions/LFM3-VL-2B/*/*.parquet"
- config_name: caption_embeddings
  data_files: "caption_embeddings/gemma-4-E4B-it/*/*.parquet"
- config_name: caption_embeddings_lfm
  data_files: "caption_embeddings/LFM3-VL-2B/*/*.parquet"
- config_name: scores
  data_files: "scores/*/*.parquet"
- config_name: shape360
  data_files: "shape360/*/*.parquet"
- config_name: wikimedia
  data_files: "data/wikimedia/*.parquet"
- config_name: wildobs
  data_files: "data/wildobs/*.parquet"
- config_name: wildlife_insights
  data_files: "data/wildlife_insights/*.parquet"
- config_name: iwildcam
  data_files: "data/iwildcam/*.parquet"
- config_name: snapshotusa
  data_files: "data/snapshotusa/*.parquet"
- config_name: index
  data_files: "index/*.parquet"
---

# GeoReSeT geotagged photos

Geotagged outdoor photos from Flickr, Mapillary and the iNaturalist landscape subset, and from other platforms, each with its coordinates, its license,
an image embedding and a written description.

The photos come from the public links of the photo table behind
[GeoReSeT-Corpus-Fused](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Fused). Statistics updated
2026-11-29.

| | |
|---|---:|
| photos stored | **8,905,584** of 79,558,973 links (11.2%) |
| photos with a caption | **8,905,584** |
| words of captions | **1,527,929,387** |
| photos with an embedding | **8,905,584** |

## Quick start

```python
from datasets import load_dataset

photos = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "inaturalist", split="train")
photos[0]["image"], photos[0]["lat"], photos[0]["lon"]

captions = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "captions", split="train")
captions[0]["caption"]
```

Every table joins on `platform` and `photo_id`.

## What is inside

| config | one row per | content |
|---|---|---|
| `flickr`, `mapillary` | photo | the image, its coordinates, date, license and source link |
| `inaturalist` | photo | a landscape subset of iNaturalist (see below), same columns |
| `captions` | photo | a one-paragraph description written by Gemma 4 E4B |
| `captions_lfm` | photo | a second one-paragraph description, written by LFM3-VL-2B |
| `embeddings` | photo | a SigLIP2 image embedding, 768 numbers |
| `caption_embeddings` | caption | a text embedding of a Gemma caption, 1,024 numbers |
| `caption_embeddings_lfm` | caption | a text embedding of an LFM caption, 1,024 numbers |
| `scores` | photo | how much the photo looks like a landscape, from 0 to 1 |
| `shape360` | photo | photos that look like 360° panoramas |
| `index` | link | every link of the source table, stored or not, and why |

## Photos

| platform | photos | stored | share | median size |
|---|---:|---:|---:|---:|
| inaturalist | 72,830,671 | 2,187,097 | 3.0% | 130 KB |
| mapillary | 3,402,707 | 3,401,146 | 100.0% | 82 KB |
| flickr | 2,546,251 | 2,537,997 | 99.7% | 67 KB |
| wikimedia | 765,178 | 765,178 | 100.0% | 120 KB |
| snapshotusa | 8,271 | 8,271 | 100.0% | 61 KB |
| wildobs | 4,542 | 4,542 | 100.0% | 671 KB |
| wildlife_insights | 696 | 696 | 100.0% | 71 KB |
| iwildcam | 657 | 657 | 100.0% | 269 KB |

The images are kept as they were downloaded (the iNaturalist landscape subset: the medium size, about 500 px). Coordinates, dates and
licenses are copied from the source table and not corrected.

<details>
<summary>Why some links have no photo</summary>

| status | photos |
|---|---:|
| not stored | 70,643,375 |
| ok | 8,905,584 |
| http_404 | 5,672 |
| http_410 | 2,781 |
| no_public_link_mapillary_key | 1,561 |

</details>

## Captions

Each stored photo has two captions, one per model: `captions` (Gemma) and `captions_lfm` (LFM). Each is one
paragraph of plain English saying what it shows: the kind of image (photo, drawing, map...), the main ground
cover in front, then the rest of the scene.

### Gemma captions (`captions`)

1,527,929,387 words in 8,905,584 captions: 171.6 words and
5.9 sentences per caption on average, from 1 to 362 words.

| platform | captions | words, mean | words, median | characters, mean | sentences, mean | tokens, mean | cut at the budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| flickr | 2,537,997 | 165.8 | 165 | 1,075.6 | 5.8 | 199 | 0 |
| inaturalist | 2,187,097 | 165.0 | 165 | 1,075.7 | 5.7 | 199 | 0 |
| iwildcam | 657 | 169.0 | 169 | 1,105.5 | 5.9 | 203 | 0 |
| mapillary | 3,401,146 | 180.9 | 180 | 1,157.6 | 6.1 | 215 | 0 |
| snapshotusa | 8,271 | 167.3 | 167 | 1,092.9 | 5.8 | 200 | 0 |
| wikimedia | 765,178 | 167.9 | 167 | 1,106.5 | 5.7 | 202 | 0 |
| wildlife_insights | 696 | 165.9 | 165 | 1,079.1 | 5.9 | 199 | 0 |
| wildobs | 4,542 | 174.3 | 174 | 1,141.8 | 6.0 | 210 | 0 |
| **all** | 8,905,584 | 171.6 | 171 | 1,109.7 | 5.9 | 205 | 0 |

Words are counted between spaces, and sentences end with `.`, `!` or `?`. A caption that reached its token
budget (4,096 tokens) is counted as cut, and has `finish_reason` `length`.

How they were written: [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) at a fixed revision,
served by vLLM in bfloat16 on [Grid'5000](https://www.grid5000.fr) GPUs, with the prompt `caption-v2` of the code
repository. Sampling follows the model card (temperature 1.0, top_p 0.95, top_k 64) with a seed made from the
platform and the photo id, so a photo always gets the same seed. Each row keeps the prompt, model, revision,
sampling settings, token counts and code commit that produced it.

### LFM captions (`captions_lfm`)

2,082,206,773 words in 8,905,584 captions: 233.8 words and
8.8 sentences per caption on average, from 46 to 3,280 words.

| platform | captions | words, mean | words, median | characters, mean | sentences, mean | tokens, mean | cut at the budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| flickr | 2,537,997 | 226.2 | 223 | 1,456.5 | 9.3 | 272 | 1 |
| inaturalist | 2,187,097 | 220.9 | 218 | 1,441.0 | 7.5 | 267 | 1 |
| iwildcam | 657 | 227.9 | 227 | 1,492.9 | 7.2 | 276 | 0 |
| mapillary | 3,401,146 | 246.4 | 244 | 1,593.5 | 9.0 | 297 | 1 |
| snapshotusa | 8,271 | 240.9 | 239 | 1,589.3 | 6.2 | 291 | 0 |
| wikimedia | 765,178 | 239.8 | 238 | 1,552.1 | 9.5 | 287 | 0 |
| wildlife_insights | 696 | 232.2 | 227 | 1,523.7 | 6.8 | 281 | 0 |
| wildobs | 4,542 | 231.4 | 228 | 1,514.0 | 7.1 | 279 | 0 |
| **all** | 8,905,584 | 233.8 | 231 | 1,513.4 | 8.8 | 281 | 3 |

How they were written: [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) at revision `23387beda43c`,
served by vLLM 0.34.0 in bfloat16 on [Grid'5000](https://www.grid5000.fr) GPUs, thinking off, each photo scaled to
280 visual tokens, with the sampling settings of its model card (temperature 0.1, top_k 50, repetition penalty
1.1). Each row keeps the prompt, model, revision, sampling settings, token counts and code commit that produced it.

### Caption embeddings

Each caption has a text embedding: `caption_embeddings` for the Gemma captions and `caption_embeddings_lfm` for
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

| platform | scored photos | thresholds | at or above the 1st | at or above the 2nd | at or above the 3rd | at or above the 4th | at or above the 5th | at or above the 6th |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mapillary | 3,401,146 | 4.87e-07 / 1.99e-06 / 8.97e-06 / 3.69e-05 / 8.75e-05 / 0.000441 | 2,550,859 | 1,700,573 | 850,287 | 340,115 | 170,058 | 34,012 |
| flickr | 2,537,997 | 1.98e-07 / 3.56e-06 / 6.49e-05 / 0.000489 / 0.00124 / 0.00454 | 1,903,498 | 1,268,999 | 634,500 | 253,800 | 126,900 | 25,380 |
| inaturalist | 72,830,671 | 1.92e-07 / 1.31e-06 / 7.28e-06 / 3.22e-05 / 8.19e-05 / 0.000603 | 54,623,003 | 36,415,336 | 18,207,668 | 7,283,068 | 3,641,534 | 728,307 |
| wikimedia | 765,178 | 4.31e-07 / 2.21e-06 / 1.58e-05 / 0.000117 / 0.000351 / 0.00167 | 573,883 | 382,589 | 191,295 | 76,518 | 38,259 | 7,652 |
| iwildcam | 657 | 5.31e-07 / 2.66e-06 / 1.21e-05 / 4.95e-05 / 0.000106 / 0.000374 | 493 | 329 | 165 | 66 | 33 | 7 |
| snapshotusa | 8,271 | 1.91e-06 / 8.01e-06 / 4.59e-05 / 0.00013 / 0.000213 / 0.000752 | 6,203 | 4,136 | 2,068 | 828 | 414 | 83 |
| wildobs | 4,542 | 9.24e-07 / 3.1e-06 / 8.98e-06 / 2.04e-05 / 3.19e-05 / 6.35e-05 | 3,406 | 2,271 | 1,136 | 455 | 228 | 46 |
| wildlife_insights | 696 | 2.15e-06 / 8.93e-06 / 4.23e-05 / 0.000129 / 0.000218 / 0.000815 | 522 | 348 | 174 | 70 | 35 | 7 |

Each picture below shows six random photos per score band, the highest band on top. The two bottom rows are what
the lowest threshold removes.

![Landscape score, flickr](assets/landscape_score_flickr.jpg)

![Landscape score, mapillary](assets/landscape_score_mapillary.jpg)


![Landscape score, wikimedia](assets/landscape_score_wikimedia.jpg)

![Landscape score, wildobs](assets/landscape_score_wildobs.jpg)

![Landscape score, wildlife_insights](assets/landscape_score_wildlife_insights.jpg)

![Landscape score, iwildcam](assets/landscape_score_iwildcam.jpg)

![Landscape score, snapshotusa](assets/landscape_score_snapshotusa.jpg)

![Landscape score, inaturalist](assets/landscape_score_inaturalist.jpg)

For iNaturalist only the stored photos can be drawn, since the others have no image.


## iNaturalist landscape subset

`inaturalist` holds every iNaturalist photo of
[NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering)
that is its landscape selection: `2,187,296` photos, of which `2,187,097` are stored and
`199` were refused by the host (HTTP 404). Every iNaturalist photo,
stored or not, has an embedding and the landscape score of the section above, computed the same way as for the
other platforms. The source lists some photos twice, once per observation: `embeddings` and `scores` keep the first
row of each photo, so every photo has one row in each, and the thresholds and counts above count each photo once.
The four maps use only the stored photos of this selection. Each one is explained under "Maps by platform" below.

![Photos per H3 cell, iNaturalist landscape subset](assets/inaturalist_counts.png)

![Photos, PCA of their SigLIP2 embeddings, iNaturalist landscape subset](assets/inaturalist_pca.png)

![Gemma captions, PCA, iNaturalist landscape subset](assets/caption_pca_inaturalist.png)

![LFM captions, PCA, iNaturalist landscape subset](assets/caption_pca_lfm_inaturalist.png)

## Maps by platform

Each platform has four maps, all from its stored photos (iNaturalist: the landscape subset):

- **Photos per H3 cell**: how many stored photos fall in each cell (H3, resolution 4).
- **Photos, PCA**: the mean SigLIP2 embedding of the photos of each cell, reduced to three principal components and drawn as red, green and blue. Cells with similar colours hold similar photos. A colour has no fixed meaning. Cells with fewer than 100 photos are drawn fainter and count less in the components.
- **Gemma captions, PCA**: the same, for the mean text embedding of each cell's captions written by Gemma 4 E4B. As for the photos, cells with fewer than 100 captions are drawn fainter and count less.
- **LFM captions, PCA**: the same, for the captions written by LFM3-VL-2B.

The caption under each picture names what it shows.

### Flickr

![Photos per H3 cell, flickr](assets/flickr_counts.png)

![Photos, PCA, flickr](assets/flickr_pca.png)

![Gemma captions, PCA, flickr](assets/caption_pca_flickr.png)

![LFM captions, PCA, flickr](assets/caption_pca_lfm_flickr.png)

### Mapillary

![Photos per H3 cell, mapillary](assets/mapillary_counts.png)

![Photos, PCA, mapillary](assets/mapillary_pca.png)

![Gemma captions, PCA, mapillary](assets/caption_pca_mapillary.png)

![LFM captions, PCA, mapillary](assets/caption_pca_lfm_mapillary.png)

### Wikimedia

![Photos per H3 cell, wikimedia](assets/wikimedia_counts.png)

![Photos, PCA, wikimedia](assets/wikimedia_pca.png)

![Gemma captions, PCA, wikimedia](assets/caption_pca_wikimedia.png)

![LFM captions, PCA, wikimedia](assets/caption_pca_lfm_wikimedia.png)

### wildobs

![Photos per H3 cell, wildobs](assets/wildobs_counts.png)

![Photos, PCA, wildobs](assets/wildobs_pca.png)

![Gemma captions, PCA, wildobs](assets/caption_pca_wildobs.png)

![LFM captions, PCA, wildobs](assets/caption_pca_lfm_wildobs.png)

### wildlife_insights

![Photos per H3 cell, wildlife_insights](assets/wildlife_insights_counts.png)

![Photos, PCA, wildlife_insights](assets/wildlife_insights_pca.png)

![Gemma captions, PCA, wildlife_insights](assets/caption_pca_wildlife_insights.png)

![LFM captions, PCA, wildlife_insights](assets/caption_pca_lfm_wildlife_insights.png)

### iWildCam

![Photos per H3 cell, iwildcam](assets/iwildcam_counts.png)

![Photos, PCA, iwildcam](assets/iwildcam_pca.png)

![Gemma captions, PCA, iwildcam](assets/caption_pca_iwildcam.png)

![LFM captions, PCA, iwildcam](assets/caption_pca_lfm_iwildcam.png)

### snapshotusa

![Photos per H3 cell, snapshotusa](assets/snapshotusa_counts.png)

![Photos, PCA, snapshotusa](assets/snapshotusa_pca.png)

![Gemma captions, PCA, snapshotusa](assets/caption_pca_snapshotusa.png)

![LFM captions, PCA, snapshotusa](assets/caption_pca_lfm_snapshotusa.png)

## 360° panoramas

`shape360` holds the photos at least 400 px wide, twice as wide as high, whose left and right edges join like a
full-turn picture: 66,591 of 8,912,432 stored photos. The rule was fitted on 15 photos checked by
eye, so treat it as a first pass.

| platform | stored photos checked | 2:1 candidates | flagged | share |
|---|---:|---:|---:|---:|
| mapillary | 3,401,146 | 237,018 | 64,937 | 1.91% |
| flickr | 2,537,997 | 9,197 | 1,567 | 0.06% |
| inaturalist | 2,193,945 | 3,299 | 33 | 0.00% |
| wikimedia | 765,178 | 1,640 | 54 | 0.01% |
| snapshotusa | 8,271 | 0 | 0 | 0.00% |
| wildobs | 4,542 | 0 | 0 | 0.00% |
| wildlife_insights | 696 | 0 | 0 | 0.00% |
| iwildcam | 657 | 0 | 0 | 0.00% |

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
| `caption`, `finish_reason`, `n_new_tokens` | `captions`, `captions_lfm`: the paragraph, why it stopped, its length in tokens |
| `embedding` | `embeddings`: 768 numbers; `caption_embeddings`, `caption_embeddings_lfm`: 1,024 numbers |
| `score_landscape` | `scores`: the landscape score |
| `shard` | `index`: file that holds the photo |

## Licenses and limits

Every photo keeps its own license, in `license`. Reuse a photo under its license and credit its author.

<details>
<summary>Most common licenses</summary>

| license | stored photos |
|---|---:|
| CC BY-SA 4.0 | 3,409,536 |
| All Rights Reserved | 2,128,123 |
| CC-BY-NC | 1,800,510 |
| CC-BY | 331,098 |
| CC BY SA 3.0 | 220,044 |
| CC BY SA 4.0 | 218,380 |
| CC BY 2.0 | 117,013 |
| CC BY-NC-SA 2.0 | 94,172 |

</details>

- Some photos show people.
- Some coordinates are wrong, as in the source (see the
  [audit](https://github.com/NoeFlandre/GeoReSeT-Corpus-Fused-audit)).
- Links rot: a stored photo stays here, a missing one may be gone at the source. Signed Mapillary links have expired.

Code: [NoeFlandre/GeoReSeT-geotagged-photos](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos)
