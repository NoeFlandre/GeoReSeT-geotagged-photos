# Grid'5000 abaca helper

`tools/abaca.py` is the one helper for abaca jobs in the three GeoReSeT repos. It is
stdlib only, and the same file sits in each repo. Edit it in one repo, then copy it to
the others. Run it on a Grid'5000 frontend or inside a job, never on a laptop.

## What it does

- **Place:** `read_gpus` reads every GPU of every site over ssh, counting GPU ids, not
  CPU core records. `plan` splits jobs over the sites by usable GPUs. `launch` submits
  each shard with `SHARD_INDEX` and `SHARD_COUNT`, naming every compatible cluster of
  its site rather than one pinned cluster. `grele` is excluded (torch fails there).
- **Submit:** `oarsub_line` builds the line for `oarsub -q abaca`. OAR maps that queue
  to `p3` (project `evergreen`) on the nodesets in `NODESETS`.
- **Stage:** `stage_file` copies a file into node-local `/tmp` and checks its SHA-256
  before the copy replaces anything. A corrupt archive fails loudly.
- **Resume:** `run_shards` runs the shards that have no done marker, so a restart
  picks up where the last run stopped.
- **Gather:** `gather` pulls each site's output into one frontend's home, with
  `rsync --checksum`. It needs ssh from that frontend to the other sites.
- **Pace the Hub:** `Pacer` keeps a job under a call budget per window. `with_backoff`
  retries HTTP 429, honouring `Retry-After`.

## Policy and sites (audited 2026-12-03)

Queue and policy facts, checked live with `oarstat`, `oarnodes` and `usagepolicycheck`:

- Abaca GPU nodes accept walltimes of 24 h, 48 h or 7 days, depending on the node.
- `usagepolicycheck` shows no daytime quota for the abaca clusters. Clusters that have one
  (for example `grouille`) count a job that crosses 09:00 or 19:00 for its full length.
- Fair share is OAR's `Karma`, shown in `oarstat -f`.

| Site | Abaca GPU clusters | Free GPUs, 3 Dec 10:45 UTC |
| --- | --- | --- |
| Nancy | granite, grele, gruss, grue, graffiti, grat, gratouille, gres | 21 |
| Rennes | abacus1, 2, 4, 8, 9, 11, 14, 16, 25, 28, 30 | 8 (abacus30) |
| Sophia | musa, esterel10, 19, 20, 27, 28, 29, 41 | 0 |
| Grenoble | vercors16, vercors17 | 0 |

Lille, Lyon, Nantes, Toulouse and Luxembourg have no abaca GPUs.

Per-user home quotas were over the soft limit on Nancy (76.6 GB against 24.4 GB, 97.7 GB
hard), Grenoble and Rennes, with a 6-day grace. Sophia was just under. Keep inputs and
outputs out of home where possible: stage in `/tmp` and gather into one site.

## Do not wait in vain

- `usable` takes only GPUs that are free now and whose node has enough free cores and
  walltime room, so most shards start at once.
- `relaunch_stale(sites, prefix, job, max_wait_s)` cancels this user's jobs that queued
  past the limit and resubmits them where GPUs are free now.
- A shard can still queue if another job takes its GPU first. `cancel_stale(site, prefix,
  max_wait_s)` cancels this user's jobs whose name starts with `prefix` and that waited
  longer than `max_wait_s`. Jobs of other threads are never touched. The dispatcher uses
  9 minutes.
- The p3 queue is shared by this account's threads, so check `oarstat -u` before a large
  launch.

## Storage and quota

Every site gives this user a home quota with a 24.4 GB soft limit and a 97.7 GB hard
limit. Going over the soft limit starts a 6-day grace, after which writes stop. Usage
on 2026-12-03 (`quota -s`):

| Site | Home used | Status |
| --- | --- | --- |
| Nancy | 83.3 GB | over soft, grace running |
| Rennes | 25.3 GB | over soft, grace running |
| Grenoble | 24.7 GB | over soft, grace running |
| Sophia | 23.5 GB | just under soft |
| Lille, Lyon, Nantes, Toulouse, Luxembourg | under 0.1 GB | room to spare |

The helper keeps jobs inside the quota:

- `read_quota(site)` and `assert_room(quota, need_mb)` raise `QuotaError` before a write
  would pass the soft limit.
- `scratch_dir(path)` holds a job's staged files and work in node-local `/tmp`, and
  deletes them when the block ends, even when the job fails.
- `gather(..., remove_source=True)` deletes each site's copy only after its checksummed
  pull succeeds. It refuses absolute and `..` paths.

## Refresh the nodesets

The admission rule can change. To refresh `NODESETS`, read the `nodeset in (...)`
property of a live abaca job:

```bash
oarstat -f -j JOB_ID | grep -o "nodeset in ([^)]*)"
```
