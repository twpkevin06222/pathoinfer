"""End to end: a synthetic pyramidal slide through the fixture models, every output read
back. Model cards run at 4 mpp (16 px tiles of 256 level-0 px), so a slide is ~100 tiles."""

import gzip
import json
import multiprocessing
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import polars as pl
import pytest
import shapely
import tifffile
import torch
import yaml

from patchology import open_slide
from patchology.color import REFERENCE_STAINS
from pathoinfer.cli import main
from pathoinfer.config import RunConfig
from pathoinfer.engine.pipeline import load, run_batch, run_slide

FIXTURES = Path(__file__).parents[1] / "fixtures"
MPP = 4.0


def model(tmp_path: Path, fixture: str) -> Path:
    folder = shutil.copytree(FIXTURES / fixture, tmp_path / fixture)
    card = json.loads((folder / "model_card.json").read_text())
    card["input"]["mpp"] = MPP
    (folder / "model_card.json").write_text(json.dumps(card))
    return folder


def config(tmp_path: Path, slides: Path, task: str, /, **sections: Any) -> RunConfig:
    """``task`` picks the fixture model; ``sections`` override the config's keys."""
    fixture = {
        "segmentation": "tiny_seg",
        "detection": "tiny_det",
        "instance": "tiny_nuclei",
        "classification": "tiny_cls",
    }[task]
    data: dict[str, Any] = {
        "task": task,
        "model": str(model(tmp_path, fixture)),
        "slides": str(slides / "slide_name-01.tiff"),
        "runtime": {"device": "cpu", "batch_size": 16},
        "loader": {"num_workers": 0},
        "outputs": {"dir": str(tmp_path / "out"), "tiff": True},
    }
    for key, value in sections.items():
        data[key] = data.get(key, {}) | value if isinstance(value, dict) else value
    return RunConfig.model_validate(data)


def features(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt") as f:
        data: dict[str, Any] = json.load(f)
    return data["features"]


def test_segmentation_writes_every_output(tmp_path: Path, slides: Path) -> None:
    cfg = config(tmp_path, slides, "segmentation")
    (result,) = run_batch(cfg)
    assert result.status == "done" and result.tiles > 50
    out = tmp_path / "out"
    names = {p.name for p in out.iterdir()}
    assert {
        "slide_name-01.geojson.gz",
        "slide_name-01.objects.parquet",
        "slide_name-01.summary.parquet",
        "slide_name-01.labels.tiff",
        "slide_name-01.overlay.png",
        "slide_name-01.done.json",
    } <= names
    overlay = cv2.imread(str(out / "slide_name-01.overlay.png"))
    with open_slide(slides / "slide_name-01.tiff") as slide:
        width, height = slide.dimensions
        level0_per_px = 6.0 / slide.mpp[0]
    assert overlay.shape[:2] == (int(height / level0_per_px), int(width / level0_per_px))
    assert any(n.startswith("batch-") for n in names) and any(n.startswith("run-") for n in names)
    geometries = [
        shapely.from_geojson(json.dumps(f["geometry"]))
        for f in features(out / "slide_name-01.geojson.gz")
    ]
    assert geometries and all(g.is_valid for g in geometries)
    objects = pl.read_parquet(out / "slide_name-01.objects.parquet")
    assert len(objects) == len(geometries) == result.objects
    assert (objects["slide_id"] == result.slide_id).all()
    with tifffile.TiffFile(out / "slide_name-01.labels.tiff") as tif:
        labels = tif.series[0].levels[0].asarray()
    assert labels.dtype == np.uint8 and set(np.unique(labels)) <= {0, 1, 255}  # 255: no tile
    # The precision the model ran in is recorded with every run.
    marker = json.loads((out / "slide_name-01.done.json").read_text())
    summary = pl.read_parquet(out / "slide_name-01.summary.parquet")
    (batch,) = [p for p in out.iterdir() if p.name.startswith("batch-")]
    assert marker["precision"] == "fp32" and (summary["precision"] == "fp32").all()
    assert pl.read_parquet(batch)["precision"].to_list() == ["fp32"]


def test_autocast_is_the_precision_a_torch_model_runs_in(tmp_path: Path, slides: Path) -> None:
    torch_model = str(model(tmp_path, "tiny_seg_torch"))
    plain = config(tmp_path / "plain", slides, "segmentation", model=torch_model)
    assert load(plain).precision == "fp32"
    cfg = config(
        tmp_path / "bf16", slides, "segmentation", model=torch_model, runtime={"autocast": "bf16"}
    )
    assert load(cfg).precision == "bf16"


def test_detection_reports_one_object_per_tile(tmp_path: Path, slides: Path) -> None:
    cfg = config(
        tmp_path, slides, "detection", outputs={"per_class": True}, detection={"geometry": "point"}
    )
    (result,) = run_batch(cfg)
    assert result.status == "done"
    assert result.objects == result.tiles
    objects = pl.read_parquet(tmp_path / "out" / "slide_name-01.objects.parquet")
    assert len(objects) == result.tiles
    np.testing.assert_allclose(objects["score"].to_numpy(), 0.9)
    per_class = sorted((tmp_path / "out").glob("slide_name-01.*.geojson.gz"))
    assert sum(len(features(p)) for p in per_class) == result.tiles
    assert all(f["geometry"]["type"] == "Point" for p in per_class for f in features(p))


def test_classification_writes_tiles_regions_and_heatmaps(tmp_path: Path, slides: Path) -> None:
    # tiny_cls calls a tile tumour when most of it is darker than glass (make_fixtures.py).
    cfg = config(tmp_path, slides, "classification", classification={"thresholds": {"tumour": 0.5}})
    (result,) = run_batch(cfg)
    assert result.status == "done"
    out = tmp_path / "out"
    found = features(out / "slide_name-01.geojson.gz")
    tiles = [f for f in found if f["properties"]["objectType"] == "detection"]
    regions = [f for f in found if f["properties"]["objectType"] == "annotation"]
    assert len(tiles) == result.tiles and regions
    for f in tiles:
        m = f["properties"]["measurements"]
        assert m["prob_other"] + m["prob_tumour"] == pytest.approx(1, abs=1e-3)
        name = f["properties"]["classification"]["name"]
        assert m["score"] == pytest.approx(max(m["prob_other"], m["prob_tumour"]), abs=1e-3)
        assert (name == "tumour") == (m["prob_tumour"] > 0.5)
    assert {f["properties"]["classification"]["name"] for f in regions} == {"tumour"}
    assert all(f["properties"]["measurements"]["score"] >= 0.5 for f in regions)
    objects = pl.read_parquet(out / "slide_name-01.objects.parquet")
    assert objects["object_type"].value_counts().sort("object_type").rows() == [
        ("annotation", len(regions)),
        ("detection", len(tiles)),
    ]
    # The summary counts tiles; regions only add to the objects table.
    summary = pl.read_parquet(out / "slide_name-01.summary.parquet")
    assert summary["count"].sum() == result.tiles
    for name in ("other", "tumour"):
        with tifffile.TiffFile(out / f"slide_name-01.prob_{name}.tiff") as tif:
            heat = tif.pages[0].asarray()
            origin = json.loads(tif.pages[0].description)["origin"]
        assert heat.dtype == np.float32 and np.nanmax(heat) <= 1
        assert origin[0] > 0 and origin == origin[::-1]  # half an overlap in
    # The overlay fills tumour tiles in the class colour (255, 0, 0) at 40%.
    overlay = cv2.imread(str(out / "slide_name-01.overlay.png"))[..., ::-1].astype(int)
    tinted = (overlay[..., 0] - overlay[..., 1] > 60) & (overlay[..., 0] - overlay[..., 2] > 60)
    assert tinted.any()


def test_instance_writes_typed_nucleus_polygons(tmp_path: Path, slides: Path) -> None:
    # tiny_nuclei makes each tile's dark tissue one "nucleus" (see make_fixtures.py).
    cfg = config(tmp_path, slides, "instance")
    (result,) = run_batch(cfg)
    assert result.status == "done" and result.objects > 0
    out = tmp_path / "out"
    assert not (out / "slide_name-01.labels.tiff").exists()  # no label map for instances
    assert not (out / "slide_name-01.overlay.png").exists()
    found = features(out / "slide_name-01.geojson.gz")
    assert len(found) == result.objects
    for f in found:
        props = f["properties"]
        assert props["objectType"] == "detection" and props["classification"]["name"] == "nucleus"
        assert f["geometry"]["type"] in ("Polygon", "MultiPolygon")
        m = props["measurements"]
        assert {"score", "area_um2", "perimeter_um", "nucleus_probability"} <= set(m)
        assert 0.5 <= m["score"] <= 1 and 0.5 <= m["nucleus_probability"] <= 1
    objects = pl.read_parquet(out / "slide_name-01.objects.parquet")
    assert len(objects) == result.objects
    assert {"score", "area_um2", "perimeter_um", "nucleus_probability"} <= set(objects.columns)
    assert (objects["area_um2"] > 0).all()
    path = tmp_path / "instance.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    assert main(["validate", str(path)]) == 0


def test_resume_skips_finished_slides_until_settings_change(tmp_path: Path, slides: Path) -> None:
    cfg = config(tmp_path, slides, "detection")
    assert [r.status for r in run_batch(cfg)] == ["done"]
    assert [r.status for r in run_batch(cfg)] == ["skipped"]
    changed = cfg.model_copy(
        update={"detection": cfg.detection.model_copy(update={"score_threshold": 0.8})}
    )
    assert [r.status for r in run_batch(changed)] == ["done"]
    (tmp_path / "out" / "slide_name-01.objects.parquet").unlink()
    assert [r.status for r in run_batch(changed)] == ["done"]
    no_resume = changed.model_copy(update={"resume": False})
    assert [r.status for r in run_batch(no_resume)] == ["done"]


def test_failed_slides_are_recorded_and_the_batch_continues(tmp_path: Path, slides: Path) -> None:
    cfg = config(
        tmp_path,
        slides,
        "detection",
        slides=[
            str(slides / "slide_name-02.tiff"),
            str(slides / "missing.svs"),
            str(slides / "slide_name-01.tiff"),
        ],
    )
    results = run_batch(cfg)
    assert [r.status for r in results] == ["failed", "failed", "done"]
    assert "SlideResolutionError" in (results[0].error or "")
    (summary,) = (tmp_path / "out").glob("batch-*.parquet")
    frame = pl.read_parquet(summary)
    assert frame["status"].to_list() == ["failed", "failed", "done"]
    assert frame["error"].null_count() == 1


class Exploding:
    """A runtime that fails on its third batch."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.calls = inner, 0

    def predict(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        self.calls += 1
        if self.calls == 3:
            raise RuntimeError("boom")
        out: dict[str, torch.Tensor] = self.inner.predict(batch)
        return out

    def warmup(self) -> None:
        pass


def test_an_error_mid_slide_stops_the_reader_processes(tmp_path: Path, slides: Path) -> None:
    cfg = config(tmp_path, slides, "segmentation", loader={"num_workers": 2})
    loaded = load(cfg)
    broken = type(loaded)(
        loaded.card,
        loaded.model_dir,
        Exploding(loaded.runtime),
        loaded.settings_hash,
        loaded.precision,
    )  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="boom"):
        run_slide(cfg, slides / "slide_name-01.tiff", broken)
    assert multiprocessing.active_children() == []
    assert not (tmp_path / "out" / "slide_name-01.done.json").exists()


class Overflowing(Exploding):
    """A runtime whose third batch has one NaN, as an FP16 model that overflows."""

    def predict(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        self.calls += 1
        out: dict[str, torch.Tensor] = self.inner.predict(batch)
        if self.calls == 3:
            out["logits"] = out["logits"].clone()
            out["logits"][0, 0, 0, 0] = torch.nan
        return out


def test_nan_outputs_fail_the_slide(tmp_path: Path, slides: Path) -> None:
    cfg = config(tmp_path, slides, "segmentation")
    loaded = load(cfg)
    broken = type(loaded)(
        loaded.card,
        loaded.model_dir,
        Overflowing(loaded.runtime),
        loaded.settings_hash,
        loaded.precision,
    )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NaN or infinite values in logits"):
        run_slide(cfg, slides / "slide_name-01.tiff", broken)
    assert not list((tmp_path / "out").glob("slide_name-01.*"))


def test_turning_off_icc_warns_only_when_the_card_wants_it(
    tmp_path: Path, slides: Path, caplog: pytest.LogCaptureFixture
) -> None:
    load(config(tmp_path / "on", slides, "segmentation"))
    cfg = config(tmp_path / "card_off", slides, "segmentation", tiling={"icc": False})
    path = Path(cfg.model) / "model_card.json"
    card = json.loads(path.read_text())
    path.write_text(json.dumps(card | {"input": card["input"] | {"icc": False}}))
    load(cfg)
    assert "tiling.icc" not in caplog.text
    load(config(tmp_path / "off", slides, "segmentation", tiling={"icc": False}))
    assert "tiling.icc is false" in caplog.text


def test_runs_apply_the_cards_stain_normalization(
    tmp_path: Path, slides: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def run(name: str, **tiling: Any) -> None:
        cfg = config(tmp_path / name, slides, "segmentation", tiling=tiling)
        path = Path(cfg.model) / "model_card.json"
        card = json.loads(path.read_text())
        card["input"]["stain_normalization"] = {
            "method": "macenko",
            "target": REFERENCE_STAINS.to_dict(),
        }
        path.write_text(json.dumps(card))
        run_slide(cfg, slides / "slide_name-01.tiff")

    run("card")
    assert "macenko stains from" in caplog.text
    assert "tiling.stain_normalization is" not in caplog.text
    caplog.clear()
    run("off", stain_normalization="none")
    assert "macenko stains from" not in caplog.text
    assert "tiling.stain_normalization is none" in caplog.text


def test_reader_processes_give_the_same_result(tmp_path: Path, slides: Path) -> None:
    serial = run_slide(config(tmp_path, slides, "detection"), slides / "slide_name-01.tiff")
    parallel = run_slide(
        config(tmp_path / "p", slides, "detection", loader={"num_workers": 2}),
        slides / "slide_name-01.tiff",
    )
    assert (serial.tiles, serial.objects) == (parallel.tiles, parallel.objects)
    assert multiprocessing.active_children() == []


def test_cli_validates_and_runs_a_config(tmp_path: Path, slides: Path) -> None:
    cfg = config(tmp_path, slides, "segmentation")
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    assert main(["validate", str(path)]) == 0
    assert main(["info", "model", cfg.model]) == 0
    assert main(["info", "slide", str(slides / "slide_name-01.tiff")]) == 0
    assert main(["run", str(path)]) == 0
    assert (tmp_path / "out" / "slide_name-01.done.json").is_file()


def test_cli_reports_bad_configs(
    tmp_path: Path, slides: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = config(
        tmp_path, slides, "segmentation", task="detection", slides=str(slides / "nope.svs")
    )
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    assert main(["validate", str(path)]) == 1
    assert "slide not found" in caplog.text and "is a segmentation model" in caplog.text
    path.write_text("task: segmentation\nmodel: m\nslides: s\nloader: {workers: 2}\n")
    assert main(["validate", str(path)]) == 1
    assert "loader.workers" in caplog.text


def test_finished_summary_reports_time_cpu_and_memory() -> None:
    from pathoinfer.engine.pipeline import finished_summary
    from pathoinfer.engine.scheduler import Timings

    timings = Timings({"infer": 60.0, "stitch_finalize": 30.0, "write": 10.0})
    gpu = {"gpu_util_mean": 87.4, "gpu_util_max": 100.0, "gpu_used_mb": 8192.0}
    peak = {"rss_mb": 2048.0, "cuda_mb": 1024.0} | gpu
    lines = finished_summary("s.svs", 100.0, 1000, 16.7, 42, timings, 150.0, peak).splitlines()
    assert lines[0] == "finished s.svs in 100.0 s: 1000 tiles at 17 tiles/s, 42 objects"
    assert lines[1].split(maxsplit=1)[1].startswith("infer 60.0 s (60%) | stitch finalize 30.0 s")
    assert "1.5 cores on average (150 s; readers not counted)" in lines[2]
    assert lines[3].endswith("RAM peak 2.0 GB (main process); GPU 1.0 GB peak by torch")
    assert lines[4].endswith(
        "busy 87% on average (max 100%) during inference; 8.0 GB peak in use on the device"
    )
    no_gpu = finished_summary("s.svs", 1.0, 1, 1.0, 0, timings, 0.5, {"rss_mb": 1.0})
    assert "GPU" not in no_gpu


@pytest.mark.gpu
def test_gpu_sampler_sees_the_device_while_it_runs() -> None:
    from pathoinfer.engine.scheduler import GpuSampler

    with GpuSampler(0, interval_s=0.05) as sampler:
        x = torch.randn(4096, 4096, device="cuda")
        for _ in range(50):
            x = x @ x / 4096
        torch.cuda.synchronize()
    assert sampler.result["gpu_used_mb"] > 0
    assert 0 <= sampler.result["gpu_util_mean"] <= sampler.result["gpu_util_max"] <= 100


def test_promptable_writes_vocabulary_classes_with_detection_scores(
    tmp_path: Path, slides: Path
) -> None:
    pytest.importorskip("transformers")
    from tests.fixtures.tiny_sam3 import make_tiny_sam3

    folder = make_tiny_sam3(tmp_path / "tiny_sam3")
    cfg = RunConfig.model_validate(
        {
            "task": "promptable_segmentation",
            "model": str(folder),
            "slides": str(slides / "slide_name-01.tiff"),
            "runtime": {"device": "cpu", "batch_size": 16},
            "loader": {"num_workers": 0},
            "outputs": {"dir": str(tmp_path / "out")},
            # The random model scores low; this keeps some of its detections.
            "promptable": {"threshold": 0.05, "min_size_px": 1, "workers": 0},
        }
    )
    (result,) = run_batch(cfg)
    assert result.status == "done" and result.objects > 0
    objects = pl.read_parquet(tmp_path / "out" / "slide_name-01.objects.parquet")
    assert len(objects) == result.objects
    assert set(objects["class_name"]) <= {"cell", "lymphocyte"}
    assert "cell" in set(objects["class_name"])  # class 0 is written: not background
    assert (objects["score"] >= 0.05).all() and "perimeter_um" in objects.columns
    path = tmp_path / "promptable.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    assert main(["validate", str(path)]) == 0
    bad = cfg.model_dump(mode="json") | {"promptable": {"prompts": ["nucleus"]}}
    path.write_text(yaml.safe_dump(bad))
    assert main(["validate", str(path)]) != 0  # a synonym is not a phrase
