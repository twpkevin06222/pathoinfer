"""Conversion and the parity gate on the tiny fixture models and a synthetic slide."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import shapely
import torch

from patchology.color import REFERENCE_STAINS
from pathoinfer.cli import main
from pathoinfer.config import CalibrationConfig, ParityConfig, QuantConfig
from pathoinfer.convert import parity
from pathoinfer.convert.common import calibration_tiles, match_nodes, write_variant
from pathoinfer.convert.fp16 import to_fp16
from pathoinfer.convert.parity import auc, gate
from pathoinfer.registry.loader import load_model
from pathoinfer.registry.model_card import StainNormalization
from pathoinfer.runtime.factory import make_runtime

onnx = pytest.importorskip("onnx")
FIXTURES = Path(__file__).parents[1] / "fixtures"
TINY = FIXTURES / "tiny_seg"


def parity_config(slide: Path, **options: Any) -> ParityConfig:
    return ParityConfig.model_validate(
        {
            "slides": str(slide),
            "window_tiles": 6,
            "windows": 2,
            "reference_device": "cpu",
            "candidate": {"device": "cpu", "batch_size": 16},
            "segmentation": {"output_mpp": 0.5, "simplify_px": 0, "smooth": 0},
        }
        | options
    )


def broken(out: Path) -> Path:
    """tiny_seg with its last layer negated: the classes swap, a broken conversion."""
    card, folder = load_model(str(TINY))
    model = onnx.load(folder / card.file)
    w2 = next(t for t in model.graph.initializer if t.name == "w2")
    flipped = -onnx.numpy_helper.to_array(w2)
    w2.CopyFrom(onnx.numpy_helper.from_array(flipped, "w2"))
    write_variant(card, out, lambda p: onnx.save(model, p), precision="fp32", version="1+bad")
    return out


def test_calibration_hash_tracks_icc(slide: Path) -> None:
    card, _ = load_model(str(TINY))
    no_icc = card.model_copy(update={"input": card.input.model_copy(update={"icc": False})})
    _, with_icc = calibration_tiles(card, [slide], 4)
    assert calibration_tiles(card, [slide], 4)[1] == with_icc
    assert calibration_tiles(no_icc, [slide], 4)[1] != with_icc


def test_calibration_and_parity_apply_the_cards_stain_normalization(slide: Path) -> None:
    card, _ = load_model(FIXTURES / "tiny_seg")
    target = REFERENCE_STAINS.to_dict()
    stain = StainNormalization.model_validate({"method": "macenko", "target": target})
    spec = card.input.model_copy(update={"stain_normalization": stain})
    stained = card.model_copy(update={"input": spec})
    plain_tiles, plain_hash = calibration_tiles(card, [slide], 4)
    tiles, tiles_hash = calibration_tiles(stained, [slide], 4)
    assert tiles_hash != plain_hash and not np.array_equal(tiles, plain_tiles)
    grid, _ = next(parity.windows(stained, parity_config(slide)))
    assert grid.stains is not None and grid.stains[1].to_dict() == target


def test_fp16_conversion_records_its_parent(tmp_path: Path) -> None:
    card = to_fp16(TINY, tmp_path / "fp16")
    assert card.precision == "fp16" and card.version == "1+fp16"
    assert card.provenance.parent_model == "tiny-seg@1"
    assert card.input.dtype == "float32"  # inputs and outputs kept float32
    model = onnx.load(tmp_path / "fp16" / "model.onnx")
    types = {t.data_type for t in model.graph.initializer}
    assert types == {onnx.TensorProto.FLOAT16}
    with pytest.raises(FileExistsError):
        to_fp16(TINY, tmp_path / "fp16")


def test_fp16_keeps_external_weights_beside_the_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Models over 2 GB keep weights in ``model.onnx.data``: the conversion reads them
    from beside the graph and, still large in FP16, writes them the same way."""
    import shutil

    from pathoinfer.convert import common, fp16
    from pathoinfer.runtime.local.onnx import OnnxRuntime

    source = tmp_path / "big"
    shutil.copytree(TINY, source)
    onnx.save(
        onnx.load(source / "model.onnx"),
        source / "model.onnx",
        save_as_external_data=True,
        location="model.onnx.data",
        size_threshold=0,
    )
    monkeypatch.setattr(common, "EXTERNAL_BYTES", 0)  # the tiny model counts as large
    card = fp16.to_fp16(source, tmp_path / "fp16")
    assert (tmp_path / "fp16" / "model.onnx.data").is_file()
    side = card.input.tile_size
    tiles = torch.randint(0, 256, (2, side, side, 3), dtype=torch.uint8)
    reference, _ = load_model(str(TINY))
    want = OnnxRuntime(reference, TINY / "model.onnx", device="cpu").predict(tiles)
    got = OnnxRuntime(card, tmp_path / "fp16" / "model.onnx", device="cpu").predict(tiles)
    for name, value in want.items():
        assert np.allclose(np.asarray(got[name]), np.asarray(value), atol=0.05)


def wide_batchnorm(out: Path, spread: float) -> Path:
    """tiny_seg with ``hidden`` scaled by ``spread`` and a BatchNorm undoing it: running
    variance ``spread**2``, beyond FP16's range for a large ``spread`` (as in HoVer-Net)."""
    card, folder = load_model(str(TINY))
    model = onnx.load(folder / card.file)
    w1 = next(t for t in model.graph.initializer if t.name == "w1")
    w1.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(w1) * spread, "w1"))
    model.graph.node[0].output[0] = "raw"
    model.graph.node.insert(
        1, onnx.helper.make_node("BatchNormalization", ["raw", "g", "b", "mu", "var"], ["hidden"])
    )
    params = {"g": 1.0, "b": 0.1, "mu": 0.0, "var": spread**2}
    model.graph.initializer.extend(
        onnx.numpy_helper.from_array(np.full(4, v, np.float32), n) for n, v in params.items()
    )
    write_variant(card, out, lambda p: onnx.save(model, p), precision="fp32", version="1+bn")
    return out


def test_fp16_fits_batchnorms_beyond_its_range(tmp_path: Path) -> None:
    from pathoinfer.runtime.local.onnx import OnnxRuntime

    source = wide_batchnorm(tmp_path / "bn", spread=3000.0)  # variance 9e6 > 65504
    card = to_fp16(source, tmp_path / "fp16")
    side = card.input.tile_size
    tiles = torch.randint(0, 256, (2, side, side, 3), dtype=torch.uint8)
    reference, _ = load_model(str(source))
    want = OnnxRuntime(reference, source / "model.onnx", device="cpu").predict(tiles)
    got = OnnxRuntime(card, tmp_path / "fp16" / "model.onnx", device="cpu").predict(tiles)
    for name, value in want.items():  # clipped to 65504, the variance scaled logits ~12x
        assert np.allclose(np.asarray(got[name]), np.asarray(value), atol=0.05)


def test_fp16_refuses_other_weights_beyond_its_range(tmp_path: Path) -> None:
    card, folder = load_model(str(TINY))
    model = onnx.load(folder / card.file)
    w2 = next(t for t in model.graph.initializer if t.name == "w2")
    w2.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(w2) * 1e5, "w2"))
    w1 = next(t for t in model.graph.initializer if t.name == "w1")  # so the logits still fit
    w1.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(w1) * 1e-2, "w1"))
    write_variant(card, tmp_path / "big", lambda p: onnx.save(model, p), version="1+big")
    with pytest.raises(ValueError, match=r"w2 \(Conv"):
        to_fp16(tmp_path / "big", tmp_path / "fp16")
    to_fp16(tmp_path / "big", tmp_path / "kept", keep_fp32_ops=["Conv"])


def with_nodes(out: Path, nodes: list[Any], **weights: Any) -> Path:
    """tiny_seg with ``nodes`` appended, turning its output ``raw`` into ``logits``."""
    card, folder = load_model(str(TINY))
    model = onnx.load(folder / card.file)
    for node in model.graph.node:
        node.output[:] = ["raw" if o == "logits" else o for o in node.output]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(
        onnx.numpy_helper.from_array(np.array(v), n) for n, v in weights.items()
    )
    write_variant(card, out, lambda p: onnx.save(model, p), version="1+nodes")
    return out


@pytest.mark.gpu  # a CPU computes FP16 ops in FP32, which does not overflow
def test_fp16_refuses_a_model_that_overflows_inside(tmp_path: Path) -> None:
    node = onnx.helper.make_node
    nodes = [node("Abs", ["raw"], ["a"]), node("Add", ["a", "one"], ["b"])]
    nodes += [node("Mul", ["b", "big"], ["c"]), node("Mul", ["c", "big"], ["logits"])]
    big = np.float32(6e4)  # fits FP16; its square does not
    source = with_nodes(tmp_path / "deep", nodes, one=np.float32(1), big=big)
    with pytest.raises(ValueError, match="NaN or infinite values in logits.*--keep-fp32"):
        to_fp16(source, tmp_path / "fp16")
    assert not (tmp_path / "fp16").exists()


@pytest.mark.gpu
def test_fp16_averages_large_feature_maps(tmp_path: Path) -> None:
    """ONNX Runtime's CUDA ReduceMean sums in FP16: 65,536 values near 4 gave NaN."""
    from pathoinfer.runtime.local.onnx import OnnxRuntime

    node = onnx.helper.make_node
    nodes = [node("Abs", ["raw"], ["a"]), node("Add", ["a", "four"], ["b"])]
    nodes += [node("Resize", ["b", "", "", "sizes"], ["large"])]
    nodes += [node("ReduceMean", ["large"], ["mean"], axes=[2, 3], keepdims=1)]
    nodes += [node("Add", ["raw", "mean"], ["logits"])]
    classes = load_model(str(TINY))[0].output.n_classes
    source = with_nodes(
        tmp_path / "se",
        nodes,
        four=np.float32(4),
        sizes=np.array([1, classes, 256, 256]),
    )
    card = to_fp16(source, tmp_path / "fp16")
    side = card.input.tile_size
    tiles = torch.randint(0, 256, (1, side, side, 3), dtype=torch.uint8)
    want, got = (
        OnnxRuntime(c, folder / "model.onnx", device="cuda", batch_size=1, tensorrt=False)
        .predict(tiles)["logits"]
        .cpu()
        for c, folder in ((load_model(str(source))[0], source), (card, tmp_path / "fp16"))
    )
    assert torch.allclose(got, want, atol=0.05)


def test_fp16_io_changes_the_input_dtype(tmp_path: Path) -> None:
    card = to_fp16(TINY, tmp_path / "fp16", keep_io_types=False)
    assert card.input.dtype == "float16"


def test_fp16_passes_parity_and_writes_the_record(tmp_path: Path, slide: Path) -> None:
    to_fp16(TINY, tmp_path / "fp16")
    report = gate(TINY, tmp_path / "fp16", parity_config(slide), tmp_path / "final")
    assert report.passed, report.summary()
    assert report.tiles > 20 and report.metrics["dice_min"] > 0.99
    card, _ = load_model(str(tmp_path / "final"))
    record = card.provenance.parity
    assert record is not None and record.reference == "tiny-seg@1"
    assert record.metrics == report.metrics and record.tile_set_hash == report.tile_set_hash
    assert card.precision == "fp16" and card.provenance.parent_model == "tiny-seg@1"


def test_broken_conversion_fails_and_names_classes_and_layers(
    tmp_path: Path, slide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(parity, "register_model", lambda *a, **k: pytest.fail("registered"))
    report = gate(
        TINY,
        broken(tmp_path / "bad"),
        parity_config(slide),
        tmp_path / "final",
        register=("tiny", "fp16-test"),
    )
    assert not report.passed
    assert report.failures and report.metrics["dice_min"] < 0.5
    assert "tumor" in report.per_class["dice_min"]
    assert report.worst_layers[0][0] == "logits" and report.worst_layers[0][1] > 1
    assert not (tmp_path / "final").exists()
    assert "FAIL" in report.summary()


def test_parity_refuses_nan_outputs(slide: Path) -> None:
    """NaN stitches to an empty slide, which equals a reference that found nothing."""
    card, folder = load_model(str(TINY))
    cfg = parity_config(slide)
    runtime = make_runtime(card, folder, cfg.candidate)

    class Nan:
        batch_size = runtime.batch_size

        def predict(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
            return {k: torch.full_like(v, torch.nan) for k, v in runtime.predict(batch).items()}

    with pytest.raises(ValueError, match="NaN or infinite values in logits"):
        list(parity.stitched(card, Nan(), list(parity.windows(card, cfg)), cfg))  # type: ignore[arg-type]


def test_layer_errors_are_the_same_in_bounded_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    card, folder = load_model(str(TINY))
    bad = broken(tmp_path / "bad")
    images = np.random.default_rng(0).integers(0, 256, (2, 16, 16, 3), np.uint8)
    runs: list[list[str]] = []
    real = parity._run_outputs
    monkeypatch.setattr(
        parity,
        "_run_outputs",
        lambda onnx, ort, m, names, x: runs.append(names) or real(onnx, ort, m, names, x),
    )
    whole = parity.layer_errors(card, folder, bad / card.file, images, top=99)
    assert len(runs) == 2  # every tensor in one group, one run per graph
    runs.clear()
    split = parity.layer_errors(card, folder, bad / card.file, images, top=99, budget_bytes=1)
    assert all(len(names) == 1 for names in runs) and len(runs) == 2 * len(whole)
    assert split == whole and whole[0][0] == "logits"


def test_parity_is_reproducible(tmp_path: Path, slide: Path) -> None:
    to_fp16(TINY, tmp_path / "fp16")
    a = parity.check(TINY, tmp_path / "fp16", parity_config(slide))
    b = parity.check(TINY, tmp_path / "fp16", parity_config(slide))
    assert a.tile_set_hash == b.tile_set_hash and a.metrics == b.metrics
    c = parity.check(TINY, tmp_path / "fp16", parity_config(slide, seed=1))
    assert c.tile_set_hash != a.tile_set_hash


def test_ort_int8_quantises_and_records_calibration(tmp_path: Path, slide: Path) -> None:
    cfg = QuantConfig(
        engine="ort",
        calibration=CalibrationConfig(slides=str(slide), tiles=32),
        keep_ends=False,
    )
    from pathoinfer.convert.ptq import quantise

    card = quantise(TINY, tmp_path / "int8", cfg)
    assert card.precision == "int8" and card.provenance.calibration_set_hash
    ops = {n.op_type for n in onnx.load(tmp_path / "int8" / "model.onnx").graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops
    again = quantise(TINY, tmp_path / "again", cfg)
    assert again.provenance.calibration_set_hash == card.provenance.calibration_set_hash
    settings = card.provenance.source_metadata["quantisation"]
    assert settings["engine"] == "ort" and settings["tiles"] == 32
    # The quantised model still runs and stays close on this tiny network.
    report = parity.check(TINY, tmp_path / "int8", parity_config(slide))
    assert report.metrics["dice_min"] > 0.9


def test_keep_ends_excludes_the_first_and_last_compute_layers() -> None:
    nodes = [
        ("conv1", "Conv"),
        ("relu", "Relu"),
        ("ln", "LayerNormalization"),
        ("blocks.0.attn.qkv", "MatMul"),
        ("conv2", "Conv"),
    ]
    kept = match_nodes(nodes, ["LayerNormalization"], ["*attn*"], ends=True)
    assert kept == ["conv1", "ln", "blocks.0.attn.qkv", "conv2"]
    assert match_nodes(nodes, [], [], ends=False) == []


def test_fp8_needs_modelopt() -> None:
    with pytest.raises(ValueError, match="modelopt"):
        QuantConfig(precision="fp8", engine="ort", calibration=CalibrationConfig(slides="s"))


@pytest.mark.parametrize(
    ("labels", "scores", "expected"),
    [
        ([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], 1.0),
        ([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9], 0.0),
        ([1, 0], [0.5, 0.5], 0.5),
        ([1, 1], [0.3, 0.6], 1.0),  # no negatives: nothing can be ranked wrongly
    ],
)
def test_auc(labels: list[int], scores: list[float], expected: float) -> None:
    assert auc(np.array(labels, bool), np.array(scores)) == pytest.approx(expected)


def test_detection_matching_is_one_to_one() -> None:
    ref = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    cand = np.array([[1, 1, 11, 11], [0, 0, 10, 10], [50, 50, 60, 60]], float)
    assert parity._matches(shapely.box(*ref.T), shapely.box(*cand.T), 0.5) == 1


class Fake:
    """A runtime that returns fixed outputs per tile position."""

    def __init__(self, fn: Any, batch_size: int = 9) -> None:
        self.fn, self.batch_size = fn, batch_size
        self.specs: list[Any] = []

    def predict(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.fn(batch)


def test_detection_and_classification_metrics_through_the_stitchers() -> None:
    from tests.stitch import test_detection as det
    from tests.stitch import test_heatmap as hm
    from tests.stitch.test_segmentation import grid

    slide = grid()
    images = np.zeros((len(slide.tiles), 1, 1, 3), np.uint8)
    cfg = ParityConfig(slides="unused", iou=0.5)
    objects = det.squares(np.array([[1000.0, 1000.0], [2000.0, 2000.0], [3000.0, 1500.0]]), 40)
    card = det.card()
    specs = list(slide.tiles)
    labels = np.array([0, 1, 1])

    def detector(drop_last: bool) -> Any:
        keep = objects[:2] if drop_last else objects
        state = {"i": 0}

        def fn(batch: torch.Tensor) -> dict[str, torch.Tensor]:
            chunk = specs[state["i"] : state["i"] + len(batch)]
            state["i"] = (state["i"] + len(batch)) % len(specs)
            return det.detect(chunk, keep, labels[: len(keep)], card)

        return fn

    per_class, _ = parity.compare(
        card, Fake(detector(False)), Fake(detector(True)), [(slide, images)], cfg
    )
    assert per_class["f1_min"]["tumour"] == 1.0
    assert per_class["f1_min"]["lymphocyte"] == pytest.approx(2 * 1 / 3)
    assert per_class["count_diff_max"]["lymphocyte"] == pytest.approx(0.5)

    cls_card = hm.card()

    def classifier(swap: bool) -> Any:
        state = {"i": 0}

        def fn(batch: torch.Tensor) -> dict[str, torch.Tensor]:
            chunk = specs[state["i"] : state["i"] + len(batch)]
            state["i"] = (state["i"] + len(batch)) % len(specs)
            p = torch.tensor([hm.checkerboard(s) for s in chunk])
            p = 1 - p if swap else p
            return {"scores": torch.stack([1 - p, p], dim=1)}

        return fn

    same, _ = parity.compare(
        cls_card, Fake(classifier(False)), Fake(classifier(False)), [(slide, images)], cfg
    )
    swapped, _ = parity.compare(
        cls_card, Fake(classifier(False)), Fake(classifier(True)), [(slide, images)], cfg
    )
    assert same["auc_min"]["tumour"] == 1.0 and swapped["auc_min"]["tumour"] == 0.0
    assert "dice_min" not in same  # no thresholds: no regions to score

    # With a threshold, the tumour regions are scored too: the swapped model's regions
    # are the other half of the checkerboard.
    regions = ParityConfig(slides="unused", classification={"thresholds": {"tumour": 0.5}})
    same, _ = parity.compare(
        cls_card, Fake(classifier(False)), Fake(classifier(False)), [(slide, images)], regions
    )
    swapped, _ = parity.compare(
        cls_card, Fake(classifier(False)), Fake(classifier(True)), [(slide, images)], regions
    )
    assert same["dice_min"] == {"tumour": 1.0} and swapped["dice_min"] == {"tumour": 0.0}
    assert same["auc_min"]["tumour"] == 1.0


def test_cli_converts_and_gates(tmp_path: Path, slide: Path) -> None:
    config = tmp_path / "parity.yaml"
    config.write_text(json.dumps(parity_config(slide).model_dump(mode="json")))
    assert main(["convert", "fp16", str(TINY), str(tmp_path / "fp16")]) == 0
    args = ["convert", "parity", str(TINY), str(tmp_path / "fp16"), str(tmp_path / "final")]
    assert main([*args, "--config", str(config), "--report", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text())["passed"] is True
    bad = ["convert", "parity", str(TINY), str(broken(tmp_path / "bad")), str(tmp_path / "x")]
    assert main([*bad, "--config", str(config)]) == 1
    assert main([*args[:4], str(tmp_path / "y"), "--config", str(config), "--register", "n"]) == 1


def test_mlflow_registration_with_an_alias(
    tmp_path: Path, slide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlflow = pytest.importorskip("mlflow")
    if importlib.util.find_spec("sqlalchemy") is None:  # mlflow-skinny ships store.db too
        pytest.skip("a local sqlite registry needs full mlflow; mlflow-skinny talks to a server")
    monkeypatch.chdir(tmp_path)  # MLflow puts default artifact roots in the working dir
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    to_fp16(TINY, tmp_path / "fp16")
    gate(
        TINY,
        tmp_path / "fp16",
        parity_config(slide),
        tmp_path / "final",
        register=("tiny-seg", "fp16-test"),
        tracking_uri=uri,
    )
    card, _ = load_model("models:/tiny-seg@fp16-test", cache_dir=tmp_path / "cache")
    assert card.provenance.parity is not None


def test_instance_metrics_through_the_stitcher() -> None:
    from tests.stitch import test_instance as inst
    from tests.stitch.test_segmentation import grid

    slide = grid()
    images = np.zeros((len(slide.tiles), 1, 1, 3), np.uint8)
    card = inst.card()
    full = inst.ideal_outputs(slide)
    # The candidate misses one lymphocyte (type 2): its nucleus pixels become background.
    missing = dict(full)
    missing_np = full["np"].clone()
    nucleus, types = inst.nucleus_map(slide)
    lost = int(np.flatnonzero(types == 2)[-1])  # a lymphocyte inside one tile
    for k, s in enumerate(slide.tiles):
        crop = nucleus[s.ym : s.ym + inst.TILE, s.xm : s.xm + inst.TILE] == lost
        missing_np[k, 0][torch.from_numpy(crop)] = 10.0
        missing_np[k, 1][torch.from_numpy(crop)] = -10.0
    missing["np"] = missing_np

    def runtime(outputs: dict[str, torch.Tensor]) -> Fake:
        state = {"i": 0}

        def fn(batch: torch.Tensor) -> dict[str, torch.Tensor]:
            start = state["i"]
            state["i"] = (start + len(batch)) % len(slide.tiles)
            return {k: v[start : start + len(batch)] for k, v in outputs.items()}

        return Fake(fn)

    cfg = ParityConfig(slides="unused", iou=0.5)
    same, _ = parity.compare(card, runtime(full), runtime(full), [(slide, images)], cfg)
    assert same["f1_min"] == {"tumour": 1.0, "lymphocyte": 1.0}  # background is not scored
    worse, _ = parity.compare(card, runtime(full), runtime(missing), [(slide, images)], cfg)
    assert worse["f1_min"]["tumour"] == 1.0
    assert worse["f1_min"]["lymphocyte"] == pytest.approx(2 * 1 / 3)
    assert worse["count_diff_max"]["lymphocyte"] == pytest.approx(0.5)
