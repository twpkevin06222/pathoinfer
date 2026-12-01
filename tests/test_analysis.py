from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import shapely

from pathoinfer.analysis import class_density, score_histogram
from pathoinfer.io.objects import ObjectTable, RunInfo
from pathoinfer.io.writers.parquet import write_parquet, write_summary


@pytest.fixture
def two_slides(tmp_path: Path, det_objects: ObjectTable, det_run: RunInfo) -> Path:
    tumour_only = det_objects.take(np.flatnonzero(det_objects.class_id == 0))
    for name, objects in [("a", det_objects), ("b", tumour_only)]:
        run = replace(det_run, slide_id=name, slide_name=f"slide_name-{name}.svs")
        write_parquet(tmp_path / f"{name}.objects.parquet", objects, run)
        write_summary(tmp_path / f"{name}.summary.parquet", objects, run)
    return tmp_path


def test_density_per_class_per_slide(
    two_slides: Path, det_objects: ObjectTable, det_run: RunInfo
) -> None:
    density = class_density(two_slides / "*.objects.parquet", two_slides / "*.summary.parquet")
    counts = np.bincount(det_objects.class_id, minlength=2)
    assert density.select("slide_id", "class_name", "count").rows() == [
        ("a", "tumour", counts[0]),
        ("a", "lymphocyte", counts[1]),
        ("b", "tumour", counts[0]),
        ("b", "lymphocyte", 0),
    ]
    mm2 = det_run.tissue_area_um2 / 1e6
    assert density["per_mm2"].to_list() == pytest.approx([c / mm2 for c in density["count"]])


def test_min_score_filters_before_counting(two_slides: Path) -> None:
    density = class_density(
        two_slides / "*.objects.parquet", two_slides / "*.summary.parquet", min_score=0.95
    )
    assert density["count"].sum() == 0


def test_score_histogram_counts_every_scored_object(
    two_slides: Path, det_objects: ObjectTable
) -> None:
    hist = score_histogram(two_slides / "*.objects.parquet", bins=10)
    a = hist.filter(slide_id="a")
    assert a["count"].sum() == len(det_objects)
    assert set(a["bin"]) == {9} and a["lower"][0] == pytest.approx(0.9)


def test_min_score_keeps_objects_without_scores(
    tmp_path: Path, seg_objects: ObjectTable, seg_run: RunInfo
) -> None:
    unscored = replace(seg_objects, score=np.full(len(seg_objects), np.nan, np.float32))
    write_parquet(tmp_path / "s.objects.parquet", unscored, seg_run)
    write_summary(tmp_path / "s.summary.parquet", unscored, seg_run)
    density = class_density(
        tmp_path / "*.objects.parquet", tmp_path / "*.summary.parquet", min_score=0.5
    )
    assert density["count"].to_list() == [len(seg_objects)]


def test_min_score_filters_regions_by_mean_probability(
    tmp_path: Path, seg_objects: ObjectTable, seg_run: RunInfo
) -> None:
    write_parquet(tmp_path / "s.objects.parquet", seg_objects, seg_run)
    write_summary(tmp_path / "s.summary.parquet", seg_objects, seg_run)
    density = class_density(
        tmp_path / "*.objects.parquet", tmp_path / "*.summary.parquet", min_score=1.01
    )
    assert density["count"].to_list() == [0]


@pytest.fixture
def classified(tmp_path: Path) -> tuple[Path, RunInfo]:
    """One classification slide: three tiles (two tumour, one normal) and one tumour
    region over them."""
    from pathoinfer.stitch.base import Feature, StitchResult
    from pathoinfer.stitch.detection import Detections
    from tests.stitch import test_heatmap as hm
    from tests.stitch import test_segmentation as seg

    card = hm.card().model_copy(update={"background_id": None})
    run = replace(RunInfo.create(card, seg.grid(), "m"), slide_id="c")
    tiles = Detections(
        np.array([[0, 0, 10, 10], [10, 0, 20, 10], [20, 0, 30, 10]], float),
        np.array([0.9, 0.7, 0.6], np.float32),
        np.array([0, 1, 1]),
        np.array([[0.9, 0.1], [0.3, 0.7], [0.4, 0.6]], np.float32),
    )
    region = Feature(shapely.box(10, 0, 30, 10), 1, "tumour", {"mean_probability": 0.65})
    objects = ObjectTable.from_result(StitchResult([region], detections=tiles), run)
    write_parquet(tmp_path / "c.objects.parquet", objects, run)
    write_summary(tmp_path / "c.summary.parquet", objects, run)
    return tmp_path, run


def test_classification_counts_tiles_not_regions(classified: tuple[Path, RunInfo]) -> None:
    folder, _ = classified
    density = class_density(folder / "*.objects.parquet", folder / "*.summary.parquet")
    assert density.select("class_name", "count").rows() == [("normal", 1), ("tumour", 2)]
    hist = score_histogram(folder / "*.objects.parquet")
    assert hist["count"].sum() == 3


def test_files_without_object_type_still_count(
    classified: tuple[Path, RunInfo], seg_objects: ObjectTable, seg_run: RunInfo
) -> None:
    # A pre-0.2.0 objects table: no object_type column.
    folder, _ = classified
    old = folder / "old"
    old.mkdir()
    write_parquet(old / "s.objects.parquet", seg_objects, seg_run)
    write_summary(old / "s.summary.parquet", seg_objects, seg_run)
    path = old / "s.objects.parquet"
    pl.read_parquet(path).drop("object_type").write_parquet(path)
    alone = class_density(old / "*.objects.parquet", old / "*.summary.parquet")
    assert alone["count"].to_list() == [len(seg_objects)]
    # Mixed with a 0.2.0 classification file, each counts as it should.
    for p in folder.glob("c.*"):
        p.rename(old / p.name)
    mixed = class_density(old / "*.objects.parquet", old / "*.summary.parquet")
    assert sorted(mixed["count"].to_list()) == sorted([len(seg_objects), 1, 2])
