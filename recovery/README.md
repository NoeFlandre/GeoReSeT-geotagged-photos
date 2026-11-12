# Recovery pipeline

Recovers the photos that can still be downloaded, and records the status of every photo of the source table.

## Steps

1. **Manifest** (`build_manifest.py`): every photo with a public `https` link, from two places:
   - the source table `geo_space_cleaned.parquet` (`Image_URL`), 2,652,457 photos on Flickr and iNaturalist;
   - the cluster viewer data (sample links), which adds Mapillary CDN links (110,952) and KartaView links (1,840).
   The manifest is written to `RECOVERY_ROOT/manifest.parquet`.
2. **Fetch** (`fetch_photos.py`), one run per source:
   - `mapillary`: CDN links, signed, valid until 2026-11-16. Run first.
   - `inaturalist`: the medium size of each photo (about 100 KB) instead of the 1.3 MB original.
   - `flickr`: 500 px photos. The platform rate-limits bursts (HTTP 429), so use few workers and let it back off.
   - `kartaview`: OpenStreetCam storage links.
   Each run reads the photos already stored on the Hub and skips them, then writes one Parquet shard per 1,000 attempts
   and uploads it to `data/<source>/shard-NNNNN.parquet`. Nothing is kept on disk after the upload.
3. **Index** (`build_index.py`): one row per photo of the source table, with its final status and shard, uploaded to
   `index/photos_all.parquet`.

## Shared code

`common.py` holds the schema. Its `image` column has the Hugging Face `Image` feature, so the dataset viewer displays it.
`hub_state()` reads the `platform`, `photo_id` and `status` columns of the shards on the Hub, so a run can resume from
any machine.

## Notes

- Use few workers for Flickr. Bursts get HTTP 429, and the code backs off up to 60 s per attempt.
- A `403` or `404` is final for that photo. The code does not retry it.
- The Mapillary CDN links expire on 2026-11-16. Run the Mapillary fetch before then.
