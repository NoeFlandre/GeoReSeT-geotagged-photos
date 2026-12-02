from georeset_photos.g5k import policy

ADDED = {
    ("grenoble", "vercors9"),
    ("grenoble", "vercors10"),
    ("grenoble", "vercors16"),
    ("rennes", "abacus3"),
    ("rennes", "abacus10"),
    ("rennes", "abacus11"),
}


def test_the_added_clusters_are_abaca_pools_of_24_gb_or_more():
    pools = {(p.site, p.cluster): p for p in policy.ABACA_POOLS}
    for site, cluster in ADDED:
        assert (site, cluster) in pools
        assert pools[(site, cluster)].memory_gb >= 24


def test_every_pool_has_at_least_24_gb():
    assert all(p.memory_gb >= 24 for p in policy.POOLS)
