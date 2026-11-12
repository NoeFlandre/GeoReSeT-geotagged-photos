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

Photos recovered from the URLs of the geotagged photo table behind
[NoeFlandre/GeoReSeT-Corpus-Fused](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Fused)
(scene photos, 7.24 million photos in total).

Only the photos whose link is still public were downloaded. The index config lists every photo of the source table,
with its recovery status, so you can see what is missing and why.

**Status: private, work in progress.** The numbers below are updated when a recovery run finishes.

## Configs

| config | content | photos stored |
|---|---|---:|
| `mapillary` | Mapillary street photos, CDN thumbnails (about 1024 px wide) | TBD |
| `inaturalist` | iNaturalist photos, medium size (about 500 px) | TBD |
| `flickr` | Flickr photos (500 px size) | TBD |
| `kartaview` | OpenStreetCam (KartaView) photos | TBD |
| `index` | every photo of the source table, one row each, no image bytes | 7.24 M rows |

```python
from datasets import load_dataset

ds = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "inaturalist", split="train")
img = ds[0]["image"]          # PIL image (Hugging Face Image feature)
meta = ds[0]                   # platform, photo_id, lat, lon, captured_at, license, ...
```

## Schema of the photo configs

| column | type | meaning |
|---|---|---|
| `image` | Image | image bytes and file name (`<platform>__<photo_id>.<ext>`); null when the download failed |
| `origin` | string | `raw` (in the source table) or `cluster_sample` (in the source's cluster viewer data) |
| `platform` | string | source platform |
| `photo_id` | string | id on the platform |
| `status` | string | `ok`, or the failure (`http_404`, `http_403`, ...) |
| `url` | string | link as stored in the source table |
| `fetch_url` | string | link actually downloaded (iNaturalist: medium size) |
| `bytes` | int64 | size of the image |
| `lat`, `lon` | float64 | coordinates as in the source table (not corrected; see the audit) |
| `captured_at` | string | capture time as in the source (may be non-ISO) |
| `license` | string | license of the photo. Keep it when you reuse the photo |
| `country`, `continent` | string | as in the source table |
| `scene_id` | int32 | scene of the GeoReSeT corpus, when the photo is in it |
| `cluster_id` | int64 | cluster of the source, when known |
| `url_expires` | string | for signed links only: expiry as a hex Unix time |

Each shard is one Parquet file of 1,000 attempts. Failed attempts are kept in the shard with `image` null.
If a photo was attempted more than once, the `index` config keeps the ok row.

## Index config

`index/photos_all.parquet` has one row per photo of the source table (7,237,969 rows), plus photos found only in the
cluster viewer data. It has the same metadata columns, the `status` of each photo and the shard that holds it.

`status` values:

| status | meaning |
|---|---|
| `ok` | image stored in the shard named in `shard` |
| `http_<code>` | the download failed with this HTTP code |
| `not_attempted` | public link, not downloaded yet |
| `no_public_link_mapillary_key` | Mapillary key, the image needs a Mapillary access token |
| `no_public_link_kartaview_key` | OpenStreetCam key, the image needs the OpenStreetCam API |
| `no_public_link_local_path` | path on the author's machine, not reachable |

## What is not here, and why

- **Mapillary, outside the cluster viewer data:** about 3.6 million photos are stored as `mapillary://<id>` keys.
  Their images need a Mapillary access token. Not included.
- **Wikimedia, snapshotusa, wildobs, wildlife_insights, iwildcam:** the source table stores paths on the author's
  machine (`/home/...`). Not reachable.
- **KartaView, outside the cluster viewer data:** stored as `kartaview://<id>` keys.
- **Photos with a rights-reserved license** have no public link in the source table, so they are not here.

## Licenses

Each photo keeps the license of its platform record, in the `license` column (for example CC BY-NC 4.0,
CC BY-SA 4.0, CC BY-NC-ND 2.0, All Rights Reserved). This dataset card does not change any photo's license.
Reuse each photo under its own license and attribute its author. Some photos show people; check the source link
before you publish a derived work.

## Provenance

- Source table: `NoeFlandre/geo-rag-scenes-raw`, file `geo_space_cleaned.parquet` (7,237,969 rows), read 2026-11-12.
- Cluster viewer data: `NoeFlandre/ananthu-data`, file `cluster_samples_k_40000_data.js` (sample photos with links).
- Download: the link in the source table, unchanged, except iNaturalist (medium size instead of the 1.3 MB original).
  Downloads ran from a single client with a generic user agent, with retries and back-off on rate limits.
- Code: https://github.com/NoeFlandre/GeoReSeT-geotagged-photos (folder `recovery/`).

## Limitations

- Links rot. A photo that is `ok` today may disappear, and a `not_attempted` photo may have been removed since.
- Signed Mapillary CDN links expire on 2026-11-16. Photos fetched after that date are only those already stored.
- Coordinates are copied from the source as they are. Some are known to be wrong (see the audit in
  https://github.com/NoeFlandre/GeoReSeT-Corpus-Fused-audit). Do not treat `lat`/`lon` as ground truth.
