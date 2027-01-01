"""The format benchmark on the tiny fixture models and a synthetic slide."""

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from pathoinfer.benchmark import FORMATS, find_variants, main, make_plan, run_benchmark
from pathoinfer.registry.loader import load_model
from tests.tiling.conftest import write_pyramid

pytest.importorskip("onnx")
TINY = Path(__file__).parent / "fixtures" / "tiny_seg"


@pytest.fixture(scope="module")
def slides(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    folder = tmp_path_factory.mktemp("slides")
    return [write_pyramid(folder / f"slide_name-0{i}.tiff", 0.25) for i in (1, 2)]


@pytest.fixture
def source(tmp_path: Path) -> Path:
    return Path(shutil.copytree(TINY, tmp_path / "models" / "seg"))


def variant(source: Path, folder: str, framework: str, precision: str, **card: Any) -> Path:
    """A folder with only a card: enough to be found."""
    data = json.loads((source / "model_card.json").read_text())
    file = "model.plan" if framework == "tensorrt" else "model.onnx"
    data |= {"framework": framework, "precision": precision, "file": file, "version": "1+x"}
    out = source.parent / folder
    out.mkdir()
    (out / file).touch()
    (out / "model_card.json").write_text(json.dumps(data | card))
    return out


def test_variants_are_found_by_card_not_folder_name(source: Path) -> None:
    fp16 = variant(source, "any name", "onnx", "fp16")
    variant(source, "seg_fp8", "onnx", "fp8", version="2+fp8")
    variant(source, "seg_trt", "tensorrt", "fp32", provenance={"training_run_id": "older"})
    variant(source, "other", "tensorrt", "fp16", name="another-model")
    assert find_variants(load_model(str(source))[0], source.parent) == {"onnx_fp16": fp16}


def test_plan_makes_excluded_parents_but_skips_uncalibrated_fp8(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    import torch

    monkeypatch.setattr("pathoinfer.benchmark.resolve_device", lambda _: torch.device("cuda"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
    plan = make_plan(source, source.parent, exclude=["onnx_fp16"])
    assert plan.measure == ["onnx", "trt", "trt_fp16"]
    assert plan.convert == ["trt", "onnx_fp16", "trt_fp16"]  # trt_fp16 is made from onnx_fp16
    assert set(plan.skipped) == {"onnx_fp16", "onnx_fp8", "trt_fp8"}
    assert make_plan(source, source.parent, calibrated=True).measure == list(FORMATS)
    variant(source, "seg_fp8", "onnx", "fp8")  # no calibration needed once it exists
    plan = make_plan(source, source.parent)
    assert plan.measure == list(FORMATS) and "onnx_fp8" not in plan.convert


def test_plan_refuses_a_folder_from_another_training(source: Path) -> None:
    variant(source, "seg_fp16", "onnx", "fp16", provenance={"training_run_id": "older"})
    with pytest.raises(FileExistsError, match="another training run"):
        make_plan(source, source.parent, device="cpu")


def test_cpu_benchmark_converts_measures_and_writes_csv(
    source: Path, slides: list[Path], tmp_path: Path
) -> None:
    out = tmp_path / "results" / "benchmark.csv"
    args = [str(source), "--slides", str(slides[0]), "--device", "cpu", "--out", str(out)]
    args += ["--batch-size", "16", "--batches", "6", "--warmup", "2", "--repeats", "2"]
    assert main([*args, "--dry-run"]) == 0
    assert not out.exists() and not (source.parent / "seg_fp16").exists()
    assert main(args) == 0
    with out.open() as f:
        rows = {r["format"]: r for r in csv.DictReader(f)}
    assert list(rows) == ["onnx", "onnx_fp16"]
    assert float(rows["onnx"]["speedup"]) == 1 and rows["onnx"]["dice_min"] == ""
    assert float(rows["onnx_fp16"]["dice_min"]) > 0.99
    assert float(rows["onnx"]["tiles_per_s"]) > 0 and float(rows["onnx"]["peak_ram_gb"]) > 0
    assert load_model(str(source.parent / "seg_fp16"))[0].precision == "fp16"
    assert main(args) == 2  # never overwrites results


def test_a_broken_variant_does_not_stop_the_others(source: Path, slides: list[Path]) -> None:
    variant(source, "seg_fp16", "onnx", "fp16")  # its model file is empty
    rows, failed = run_benchmark(
        source, str(slides[0]), batches=2, warmup=0, repeats=1, device="cpu"
    )
    assert [r["format"] for r in rows] == ["onnx"] and failed == ["onnx_fp16"]


@pytest.mark.gpu
def test_gpu_benchmark_covers_every_format(tmp_path: Path, slides: list[Path]) -> None:
    pytest.importorskip("tensorrt")
    pytest.importorskip("modelopt.onnx.quantization")
    from tests.convert.test_nvidia import wide

    (tmp_path / "models").mkdir()
    rows, failed = run_benchmark(
        wide(tmp_path / "models" / "wide"),
        str(slides[0]),
        calibration_slides=str(slides[1]),
        batches=6,
        warmup=2,
        repeats=1,
    )
    assert not failed and [r["format"] for r in rows] == list(FORMATS)
    assert all(r["vram_gb"] > 0 for r in rows)
