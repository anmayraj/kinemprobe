import json

import numpy as np
import pandas as pd

from kinemprobe.metrics import cluster_summary, k_distance_curves, partition_agreement
from kinemprobe.references import (
    CANONICAL_BANYAN_2018,
    best_jaccard_overlap,
    load_reference_catalog,
    match_clusters_to_references,
)


def test_cluster_summary_noise_and_two_clusters():
    uvw = np.vstack([
        np.zeros((20, 3)),
        np.full((35, 3), 20.0),
        np.full((5, 3), -50.0),
    ])
    labels = np.array([0] * 20 + [1] * 35 + [-1] * 5)
    s = cluster_summary(uvw, labels, compact_sigma_kms=3.0)
    assert s["n_clusters"] == 2
    assert s["n_clustered"] == 55
    assert s["n_noise"] == 5
    assert s["largest_cluster_n"] == 35
    assert s["n_clusters_ge_15"] == 2
    assert s["n_clusters_ge_30"] == 1
    assert s["n_compact"] == 2

    empty = cluster_summary(uvw, np.full(len(uvw), -1))
    assert empty["n_clusters"] == 0
    assert empty["pct_clustered"] == 0.0


def test_partition_agreement_identical_and_scopes():
    a = np.array([0, 0, 1, 1, -1, -1])
    b = np.array([5, 5, 2, 2, -1, 3])
    pa = partition_agreement(a, b)
    assert pa["ari_both_clustered"] == 1.0
    assert pa["n_both_clustered"] == 4
    assert pa["n_union_clustered"] == 5


def test_k_distance_curves_sorted_monotonic():
    rng = np.random.default_rng(1)
    uvw = rng.normal(0.0, 5.0, (120, 3))
    curves = k_distance_curves(uvw, k_values=(5, 10))
    assert set(curves.keys()) == {5, 10}
    assert np.all(np.diff(curves[5]) >= 0.0)
    assert np.all(curves[10] >= curves[5])


def test_match_clusters_and_jaccard():
    rng = np.random.default_rng(9)
    hya = np.array(CANONICAL_BANYAN_2018["Hyades"]["uvw"]) + rng.normal(0.0, 0.3, (40, 3))
    uma = np.array(CANONICAL_BANYAN_2018["Ursa Major"]["uvw"]) + rng.normal(0.0, 0.3, (30, 3))
    field = rng.normal(0.0, 25.0, (50, 3))
    uvw = np.vstack([hya, uma, field])
    labels = np.array([0] * 40 + [1] * 30 + [-1] * 50)
    matches = match_clusters_to_references(uvw, labels, max_dv_kms=2.0)
    assert set(matches.keys()) == {"Hyades", "Ursa Major"}
    assert matches["Hyades"]["dv_ref_kms"] < 1.0

    ref_mask = np.zeros(len(uvw), dtype=bool)
    ref_mask[:40] = True
    j, r, p, lbl = best_jaccard_overlap(ref_mask, labels)
    assert (j, r, p, lbl) == (1.0, 1.0, 1.0, 0)


def test_load_reference_catalog_csv_and_json(tmp_path):
    csv_path = tmp_path / "refs.csv"
    pd.DataFrame([{"name": "GrpA", "u": -10.0, "v": -20.0, "w": -5.0, "code": "GA"}]).to_csv(
        csv_path, index=False
    )
    loaded_csv = load_reference_catalog(csv_path)
    assert loaded_csv["GrpA"]["uvw"] == (-10.0, -20.0, -5.0)

    json_path = tmp_path / "refs.json"
    json_path.write_text(json.dumps({"GrpB": {"uvw_kms": [1.0, 2.0, 3.0]}}), encoding="utf-8")
    loaded_json = load_reference_catalog(json_path)
    assert loaded_json["GrpB"]["uvw"] == (1.0, 2.0, 3.0)
