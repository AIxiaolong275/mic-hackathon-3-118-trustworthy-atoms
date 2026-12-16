import csv
import hashlib
import io
import pickle

import numpy as np
import pytest
from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample, split_for_group, to_xy
from atoms_challenge.download import fetch, verify
from atoms_challenge.metrics import (
    localization_metrics,
    match_coordinates,
    selective_curve,
)
from atoms_challenge.prepare import demo, particlelocseg, wei
from atoms_challenge.restricted_pickle import load, load_names
from atoms_challenge.run import evaluate, run_baselines
from atoms_challenge.sources import SOURCES


def test_axes_fraction_and_bounds():
    assert np.allclose(to_xy([[8, 4]], (10, 20), "row-col"), [[4, 8]])
    assert np.allclose(to_xy([[0.5, 0.25]], (10, 20), "fraction-xy"), [[10, 2.5]])
    with pytest.raises(ValueError):
        to_xy([[10, 4]], (10, 20), "row-col")


def test_matching_prefers_cardinality_over_greedy_distance():
    # Pred0 nearest Ref0, but only Pred0 can reach Ref1. Greedy gives 1, optimum 2.
    pairs, errors = match_coordinates([[0.4, 0], [-0.5, 0]], [[0, 0], [1.2, 0]], 1.0)
    assert len(pairs) == 2
    assert np.allclose(sorted(errors), [0.5, 0.8])
    result = localization_metrics([[0, 0], [0, 0]], [[0, 0]])
    assert result["tp"] == 1 and result["fp"] == 1


def test_error_units_and_empty_predictions():
    result = localization_metrics([[2, 0]], [[1, 0]], pixel_size_nm=0.025)
    assert result["mean_error_px"] == 1
    assert result["mean_error_nm"] == pytest.approx(0.025)
    assert localization_metrics([], [[1, 0]])["f1"] == 0
    assert localization_metrics([], [[1, 0]])["mean_error_px"] is None
    assert localization_metrics([], [])["f1"] == 1
    assert localization_metrics([[0, 0]], [])["f1"] == 0
    with pytest.raises(ValueError):
        localization_metrics([[0, 0]], [[0, 0]], pixel_size_nm=0)


def test_pickle_blocks_code_and_preserves_numpy():
    class Payload:
        def __reduce__(self):
            return eval, ("1+1",)

    with pytest.raises(pickle.UnpicklingError):
        load(io.BytesIO(pickle.dumps(Payload())))
    for protocol in [4, 5]:
        value = {
            "array": np.arange(6).reshape(2, 3),
            "scalar": np.float64(0.5),
            "dtype": np.dtype("float32"),
        }
        restored = load(io.BytesIO(pickle.dumps(value, protocol=protocol)))
        assert np.array_equal(restored["array"], value["array"])
        assert restored["dtype"] == value["dtype"]
    assert load_names(pickle.dumps(["key", "pixelsize_pm"])) == ["key", "pixelsize_pm"]


def test_pandas_reconstruction_if_installed():
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame({"x": [0.1, 0.2], "y": [0.2, 0.4], "label": [0, 1]})
    # Source files use object-based column indexes, not pandas 3 Arrow strings.
    frame.columns = pandas.Index(["x", "y", "label"], dtype=object)
    restored = load(io.BytesIO(pickle.dumps(frame)), allow_pandas=True)
    assert np.array_equal(frame.to_numpy(), restored.to_numpy())
    with pytest.raises(pickle.UnpicklingError):
        load(io.BytesIO(pickle.dumps(frame)))


def test_constant_image_has_no_atoms():
    result = predict(np.ones((32, 32)))
    assert result["xy"].shape == (0, 2)
    assert result["image_confidence"] == 0


def test_grouping_and_manifest_leak_rejection(tmp_path):
    data = demo(tmp_path / "demo")
    rows = read_manifest(data)
    assert len(rows) == 18
    for group in {r["group_id"] for r in rows}:
        assert len({r["split"] for r in rows if r["group_id"] == group}) == 1
        assert split_for_group(group) == split_for_group(group)
    rows[1]["split"] = "test"  # same base scene as rows[0], originally validation
    with (data / "manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Group leakage"):
        read_manifest(data)


def test_selective_reports_coverage_and_total_yield():
    rows = []
    for i in range(4):
        rows.append(
            {
                "image_id": str(i),
                "image_confidence": 1 if i == 0 else 0,
                **localization_metrics([[1, 1]] if i == 0 else [], [[1, 1]]),
            }
        )
    curve = selective_curve(rows)
    assert curve[0]["accepted_failure_rate"] == 0
    assert curve[0]["coverage"] == 0.25
    assert curve[0]["reliable_yield"] == 0.25
    assert curve[-1]["accepted_failure_rate"] == 0.75
    assert curve[-1]["coverage"] == 1


def test_checked_local_source_reuse_and_experimental_conversion(tmp_path, monkeypatch):
    source_file = tmp_path / "source.pkl"
    payload = {
        "images": [np.arange(200).reshape(10, 20)],
        "points": [np.array([[8, 4]])],
    }
    source_file.write_bytes(pickle.dumps(payload))
    spec = {
        "file": "experimental_test_set.pkl",
        "bytes": source_file.stat().st_size,
        "md5": hashlib.md5(source_file.read_bytes()).hexdigest(),
        "url": "https://invalid.invalid",
    }
    monkeypatch.setitem(SOURCES, "experimental", spec)
    copied = fetch(local_file=source_file, raw_dir=tmp_path / "raw")
    assert copied.read_bytes() == source_file.read_bytes()
    prepared = particlelocseg(copied, tmp_path / "prepared")
    rows = read_manifest(prepared)
    assert rows[0]["split"] == "test" and rows[0]["pixel_size_nm"] == ""
    _, xy = read_sample(prepared, rows[0])
    assert np.array_equal(xy, [[4, 8]])
    copied.write_bytes(b"bad")
    with pytest.raises(ValueError):
        verify(copied, spec)
    with pytest.raises(ValueError, match="Large files"):
        fetch(kind="ladder", raw_dir=tmp_path / "raw")


def test_baseline_roundtrip_and_no_missing_images(tmp_path):
    prepared = demo(tmp_path / "demo")
    result = run_baselines(prepared, tmp_path / "baseline")
    scored = evaluate(
        prepared,
        tmp_path / "baseline/predictions.csv",
        tmp_path / "scored",
        method="gaussian",
    )
    assert (
        scored["methods"]["gaussian"]["all_images"]
        == result["methods"]["gaussian"]["all_images"]
    )
    assert (tmp_path / "baseline/baseline.png").stat().st_size > 1000
    predictions = tmp_path / "empty.csv"
    predictions.write_text("image_id,x,y,image_confidence\n")
    with pytest.raises(ValueError, match="Missing image"):
        evaluate(prepared, predictions, tmp_path / "invalid")


def test_wei_raw_only_units_and_experimental_filter(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "wei.h5"
    dtype = np.dtype([("values_block_0", "f8", (1,)), ("values_block_1", "S32", (3,))])
    rows = np.zeros(2, dtype=dtype)
    rows[0] = ([25.0], [b"0001", b"exp", b"material"])
    rows[1] = ([50.0], [b"0002", b"sim", b"material"])
    with h5py.File(path, "w") as f:
        table = f.create_dataset("metadata/table", data=rows)
        table.attrs["values_block_0_kind"] = np.bytes_(pickle.dumps(["pixelsize_pm"]))
        table.attrs["values_block_1_kind"] = np.bytes_(
            pickle.dumps(["key", "Type", "Material_orientation"])
        )
        for key in ["0001", "0002"]:
            f.create_dataset("raw/" + key, data=np.ones((20, 20)))
            f.create_dataset("imgs/" + key, data=np.full((20, 20), 2))
            f.create_dataset("coords/" + key, data=np.array([[3.0, 8.0]]))
    prepared = wei(
        path, tmp_path / "wei", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    selected = read_manifest(prepared)
    assert len(selected) == 1 and selected[0]["pixel_size_nm"] == "0.025"
    image, xy = read_sample(prepared, selected[0])
    assert np.all(image == 1) and np.array_equal(xy, [[3, 8]])
