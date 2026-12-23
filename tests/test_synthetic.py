"""The shipped generator reproduces published training records exactly, and the family table
reproduces the published split sizes."""
import hashlib
import json
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("tables")
from microsegapt.synthetic import families as F

# SHA-256 over (name, dtype, shape, bytes) of every array of a published record, read from the
# published training bank (region labels v3: precipitate regions vs solute clusters). One record per
# family group, covering both generator versions.
PUBLISHED = {
    ("legacy", "000", 0): {
        "legacy__microstructure_000_000_degraded": "66b60af5d932eae151ab3942ffdf2b72a3ea905a514b5b6e03d6209410e5ec97"},
    ("legacy", "gb_neutral", 11): {
        "legacy__microstructure_gb_neutral_011_clean_defect_off": "19e8a58aab0889b107fbd844c3697aaacfcf79417bd0f1137dbc032b31aea88f"},
    ("v109", "co_ni_weak", 14): {
        "v109__microstructure_co_ni_weak_014_degraded": "c6e9135d5ad96f37078c1fbd8d2807dfaea8211873d8efa43d13233967d2d05c"},
    ("v110", "hcp_dual_partition", 0): {
        "v110__microstructure_hcp_dual_partition_000_clean": "dc36030efe2e6ea5ada82dd5f14191afcc9d034be8e6b144f3a995bdf6c84b66"},
    ("v120", "co_base_strong", 3): {
        "v120__microstructure_co_base_strong_003_degraded": "4e0868f4af23aab3ecfae4518773690915cb7aeca2b61648a1146b2bd343b8b3"},
    ("v120", "nial_cr_strong", 3): {
        "v120__microstructure_nial_cr_strong_003_clean": "06aac918a1767d72a34ff72addbc34d6a2aa07567723de3efaa308a1278cbb70"},
}


def digest(arrays):
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(name.encode() + str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("family", sorted(PUBLISHED))
def test_generator_reproduces_published_records(family):
    prefix, profile, pair = family
    bank, _ = F._modules(F.PREFIXES[prefix][0])
    produced = {}
    for key, sample, split, meta in F.samples(prefix, profile, pair):
        arrays = F.record_arrays(sample, list(bank.SYSTEMS[meta["generator_system"]].elements),
                                 meta["ordering_label_valid"])
        produced[key] = digest(arrays)
    for key, expected in PUBLISHED[family].items():
        assert produced[key] == expected, key


ALMGSI = {
    "almgsi_mixed_003_clean": "c1584d5d71fac558c4b3c8fe3c55d80b562c9f989f7e43f9446c86c000866f0a",
    "almgsi_mixed_003_degraded": "59f48bf03fbff22ebd1375ce7df45daf82d6e16620e2bae7d43a2f261d766fd7",
    "almgsi_preaged_003_clean": "23ce21c457574f76b0f2f29d43f9c0a21689eb36178c83f5bca63ae580b5ba58",
    "almgsi_preaged_003_degraded": "3098e7385fe59e05b0d747f0b3cc3602775d53e6dda27c21fcb9868e52bbd36d",
}


def test_generator_reproduces_published_almgsi_records():
    from microsegapt.synthetic import region_labels
    produced = {}

    def write(output, key, arrays, meta):
        produced[key] = digest(arrays)
        return key

    list(region_labels.almgsi(None, write, F.record_arrays, F._modules(F.CURRENT), seeds=[3]))
    assert produced == ALMGSI


def test_family_table_reproduces_published_splits():
    from microsegapt.synthetic.frozen_20261020 import unified_microstructure_bank as umb
    counts, families = Counter(), 0
    for prefix, (_, _, pairs) in F.PREFIXES.items():
        for profile in F.profiles(prefix):
            families += 1
            views = 2
            if prefix == "legacy":
                recipe = umb.UNIFIED_MICROSTRUCTURE_RECIPES[profile]
                views *= 1 + recipe.matched_segregation_control + recipe.strong_defect + recipe.matched_defect_control
            for pair in range(pairs):
                counts[F.split_for_pair(pair, pairs)] += views
    almgsi = Counter(("validation" if s % 10 == 7 else "test" if s % 10 == 9 else "train")
                     for _ in range(2) for s in range(60) for _ in range(2))
    assert families + 2 == 41
    assert dict(counts + almgsi) == {"train": 984, "validation": 324, "test": 270}


def test_generated_records_feed_bank_preparation(tmp_path):
    from microsegapt.data import prepare_bank
    F.main(["--output", str(tmp_path / "synthetic"), "--prefix", "v120",
            "--profile", "nial_cr_weak", "--pairs", "0", "14"])
    records = prepare_bank(tmp_path / "synthetic" / "sources.json", tmp_path / "bank")
    assert [r["split"] for r in records] == ["train", "train", "test", "test"]
    assert not np.load(tmp_path / "bank" / records[0]["key"] / "valid_ordering.npy").any()
    sources = json.loads((tmp_path / "synthetic" / "sources.json").read_text())["records"]
    assert {r["family"] for r in sources} == {"v120/nial_cr_weak"}
