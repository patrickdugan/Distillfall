"""Paired, cluster-aware statistics for offline qualification. No raw IDs in output."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import sqrt
from random import Random


def rate(bits):
    n = len(bits)
    k = sum(bits)
    if not n:
        return {"success": 0, "n": 0, "estimate": None, "wilson95": None}
    p = k / n
    z = 1.959963984540054
    mid = p + z**2 / (2 * n)
    radius = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    scale = 1 + z**2 / n
    return {
        "success": k,
        "n": n,
        "estimate": p,
        "wilson95": [max(0, (mid - radius) / scale), min(1, (mid + radius) / scale)],
    }


@lru_cache(maxsize=256)
def bounds(blocks, draws):
    # A block is (sum of paired differences, number of observations).
    # Resample whole groups and recompute the observation-weighted statistic.
    if len(blocks) < 2:
        return None
    if all(x == 0 for x, _ in blocks):
        return [0.0, 0.0]
    rng = Random(1731)
    values = []
    for _ in range(draws):
        sample = rng.choices(blocks, k=len(blocks))
        diffs, sizes = zip(*sample, strict=True)
        values.append(sum(diffs) / sum(sizes))
    values.sort()
    return [values[int((draws - 1) * q)] for q in (0.025, 0.975)]


def clustered(before, after, groups, draws):
    totals = defaultdict(list)
    for a, b, group in zip(before, after, groups, strict=True):
        totals[group].append(int(b) - int(a))
    blocks = tuple(sorted((sum(v), len(v)) for v in totals.values()))
    return {
        "clusters": len(blocks),
        "discordant_clusters": sum(any(v) for v in totals.values()),
        "ci95": bounds(blocks, draws),
    }


def paired(before, after, families, draws, sensitivity=None):
    counts = Counter(zip(before, after, strict=True))
    lost, gained = counts[True, False], counts[False, True]
    return {
        "n": len(before),
        "pass_pass": counts[True, True],
        "pass_fail": lost,
        "fail_pass": gained,
        "fail_fail": counts[False, False],
        "discordant": lost + gained,
        "delta": (gained - lost) / len(before) if before else None,
        **clustered(before, after, families, draws),
        "sensitivity": {
            name: clustered(before, after, groups, draws)
            for name, groups in (sensitivity or {}).items()
        },
    }


def components(cases, routes):
    """Transitive closure of shared families and retrieved sources, including distractors."""
    parent = list(range(len(cases)))
    owners = {}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, case in enumerate(cases):
        sources = {case["family_id"]}
        for route in routes:
            sources.update(case["arms"][route]["retrieved"])
        for source in sources:
            parent[find(i)] = find(owners.setdefault(source, i))
    return [find(i) for i in range(len(cases))]
