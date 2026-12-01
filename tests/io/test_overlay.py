from dataclasses import replace

import numpy as np
import shapely

from pathoinfer.io.objects import ObjectTable, RunInfo
from pathoinfer.io.writers.overlay import class_areas
from pathoinfer.stitch.base import Feature, StitchResult
from pathoinfer.stitch.detection import Detections
from tests.stitch import test_heatmap as hm
from tests.stitch import test_segmentation as seg


def classified(geometry: str = "box") -> tuple[ObjectTable, RunInfo]:
    """Four tiles in a row: normal, tumour, tumour, normal; a tumour region over them."""
    card = hm.card().model_copy(update={"background_id": None})
    run = RunInfo.create(card, seg.grid(), "m")
    x = np.arange(4.0) * 10
    tiles = Detections(
        np.stack([x, np.zeros(4), x + 10, np.full(4, 10.0)], 1),
        np.full(4, 0.8, np.float32),
        np.array([0, 1, 1, 0]),
        np.array([[0.8, 0.2], [0.2, 0.8], [0.2, 0.8], [0.8, 0.2]], np.float32),
    )
    region = Feature(shapely.box(10, 0, 30, 10), 1, "tumour", {"mean_probability": 0.8})
    result = StitchResult([region], detections=tiles)
    return ObjectTable.from_result(result, run, geometry), run  # type: ignore[arg-type]


def test_tiles_merge_per_class_and_regions_are_left_out() -> None:
    objects, run = classified()
    geometries, class_ids = class_areas(objects, run)
    by_class = dict(zip(class_ids.tolist(), geometries, strict=True))
    # The two tumour tiles touch: one rectangle. The normal tiles do not: two parts.
    assert class_ids.tolist().count(1) == 1
    assert by_class[1].equals(shapely.box(10, 0, 30, 10))
    assert class_ids.tolist().count(0) == 2
    assert shapely.area(geometries).sum() == 400  # four tiles; the region adds nothing


def test_point_tiles_stay_points() -> None:
    objects, run = classified("point")
    geometries, class_ids = class_areas(objects, run)
    assert {g.geom_type for g in geometries} == {"Point"} and len(class_ids) == 4


def test_no_tiles_draw_nothing() -> None:
    objects, run = classified()
    empty = objects.take(np.flatnonzero(objects.object_types(run) == "annotation"))
    geometries, class_ids = class_areas(empty, replace(run))
    assert len(geometries) == len(class_ids) == 0
