"""What every writer consumes: the run's metadata and the slide's objects as columns.

``RunInfo`` is recorded in every output. ``ObjectTable`` holds one row per object as
NumPy columns, built from a stitcher's ``StitchResult``; detections never become Python
objects on the way. Coordinates are level-0 pixels, x right and y down.
"""

from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from typing import Any, Literal

import numpy as np
import shapely
from numpy.typing import NDArray

from pathoinfer.registry.model_card import RGB, ClassInfo, ModelCard, Task
from pathoinfer.stitch.base import Feature, StitchResult
from pathoinfer.tiling.grid import SlideGrid

ObjectType = Literal["annotation", "detection"]
# QuPath object type per task: regions are annotations, cells and tiles are detections.
# Classification runs also write threshold regions, as annotations (``ObjectTable``).
OBJECT_TYPES: dict[Task, ObjectType] = {
    "segmentation": "annotation",
    "detection": "detection",
    "classification": "detection",
    "instance": "detection",  # nuclei, as QuPath's cells
    "promptable_segmentation": "detection",  # objects SAM 3 finds, as instance's
}


@dataclass(frozen=True)
class RunInfo:
    """One slide's run. ``classes`` are the classes an object can have (the card's minus
    its ``background_id``), with any colour overrides applied."""

    slide_id: str
    slide_name: str
    task: Task
    model_name: str
    model_version: str
    precision: str
    model_source: str
    model_card_schema: int
    slide_mpp: float
    model_mpp: float
    output_mpp: float | None
    tile_size: int
    overlap: int
    tissue_area_um2: float
    classes: tuple[ClassInfo, ...]
    pathoinfer_version: str
    patchology_version: str
    created_at: str

    @classmethod
    def create(
        cls,
        card: ModelCard,
        grid: SlideGrid,
        model_source: str,
        output_mpp: float | None = None,
        colors: Mapping[str, RGB] | None = None,
        exclude: Collection[int] = (),
        rename: Mapping[int, str] | None = None,
        precision: str | None = None,
    ) -> "RunInfo":
        """``precision``: what the model ran in (default the card's; the autocast dtype for
        an autocast PyTorch model). ``exclude``: class ids no object can have (dropped or
        merged into another);
        ``rename``: new names by class id. ``colors`` are by output name (a renamed class's
        new name, else its card name). Raises ValueError if ``colors`` names a class the
        run does not have."""
        colors, rename = colors or {}, rename or {}
        unknown = set(colors) - {c.name for c in card.classes} - set(rename.values())
        if unknown:
            raise ValueError(f"colours for unknown classes {sorted(unknown)}")
        background = getattr(card, "background_id", None)
        mask = grid.tissue_mask
        tissue_px = float(mask.array.sum()) * mask.downsample[0] * mask.downsample[1]
        return cls(
            slide_id=grid.slide_id,
            slide_name=grid.slide_path.name,
            task=card.task,
            model_name=card.name,
            model_version=card.version,
            precision=precision or card.precision,
            model_source=model_source,
            model_card_schema=card.schema_version,
            slide_mpp=grid.slide_mpp,
            model_mpp=grid.mpp,
            output_mpp=output_mpp,
            tile_size=grid.tile_size,
            overlap=grid.overlap,
            tissue_area_um2=tissue_px * grid.slide_mpp**2,
            classes=tuple(
                c.model_copy(
                    update={
                        "name": rename.get(c.id, c.name),
                        "color": colors.get(rename.get(c.id, c.name), c.color),
                    }
                )
                for c in card.classes
                if c.id != background and c.id not in exclude
            ),
            pathoinfer_version=version("pathoinfer"),
            patchology_version=version("patchology"),
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )

    @property
    def object_type(self) -> ObjectType:
        return OBJECT_TYPES[self.task]

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready metadata; ``classes`` as ``{id, name, color}`` objects."""
        out = asdict(self)
        out["classes"] = [c.model_dump(mode="json") for c in self.classes]
        return out


@dataclass(frozen=True)
class ObjectTable:
    """One row per object. ``score``: the detection score; for regions (segmentation)
    their ``mean_probability``, for instances the mean probability of the nucleus's
    type; NaN for objects without one;
    ``measurements`` are extra float columns in output order (NaN where a row has none).
    ``object_type``: each row's QuPath type when rows differ (classification tiles and
    regions), else None and every row has the run's."""

    geometry: NDArray[np.object_]
    class_id: NDArray[np.int64]
    score: NDArray[np.float32]
    area_um2: NDArray[np.float64]
    measurements: dict[str, NDArray[np.float64]]
    object_type: NDArray[np.str_] | None = None

    def __len__(self) -> int:
        return len(self.class_id)

    def take(self, rows: NDArray[np.intp]) -> "ObjectTable":
        return ObjectTable(
            self.geometry[rows],
            self.class_id[rows],
            self.score[rows],
            self.area_um2[rows],
            {k: v[rows] for k, v in self.measurements.items()},
            None if self.object_type is None else self.object_type[rows],
        )

    def object_types(self, run: RunInfo) -> NDArray[np.str_]:
        """Every row's QuPath object type."""
        if self.object_type is not None:
            return self.object_type
        return np.full(len(self), run.object_type)

    @classmethod
    def from_result(
        cls,
        result: StitchResult,
        run: RunInfo,
        geometry: Literal["point", "box"] = "box",
    ) -> "ObjectTable":
        """``geometry`` picks box polygons or centre points for detections. A detection's
        ``area_um2`` is its box area either way. Instances are polygons already.
        Detections of a class the run excludes (a classification card's background) are
        dropped. A result with both detections and features (classification tiles and
        regions) gives the detections first, then the features as annotations."""
        if result.instances is not None:
            i = result.instances
            return cls(i.geometry, i.class_id, i.score, i.area_um2, dict(i.measurements))
        if result.detections is None:
            return cls._from_features(result.features)
        d = result.detections
        keep = np.isin(d.labels, [c.id for c in run.classes])
        size = d.boxes[keep, 2:] - d.boxes[keep, :2]
        measurements = {}
        if d.class_probs is not None:
            measurements = {
                f"prob_{c.name}": d.class_probs[keep, c.id].astype(np.float64)
                for c in sorted(run.classes, key=lambda c: c.id)
            }
        tiles = cls(
            d.geometries(geometry)[keep],
            d.labels[keep].astype(np.int64),
            d.scores[keep].astype(np.float32),
            size.prod(axis=1) * run.slide_mpp**2,
            measurements,
        )
        ids = {c.id for c in run.classes}
        regions = [f for f in result.features if f.class_id in ids]
        return tiles.concat(cls._from_features(regions), run) if regions else tiles

    def concat(self, other: "ObjectTable", run: RunInfo) -> "ObjectTable":
        """Rows of ``self`` then ``other``, each keeping its object type; a measurement
        only one side has is NaN on the other."""
        keys = list(dict.fromkeys([*self.measurements, *other.measurements]))

        def column(t: ObjectTable, k: str) -> NDArray[np.float64]:
            return t.measurements.get(k, np.full(len(t), np.nan))

        return ObjectTable(
            np.concatenate([self.geometry, other.geometry]),
            np.concatenate([self.class_id, other.class_id]),
            np.concatenate([self.score, other.score]),
            np.concatenate([self.area_um2, other.area_um2]),
            {k: np.concatenate([column(self, k), column(other, k)]) for k in keys},
            np.concatenate([self.object_types(run), np.full(len(other), "annotation")]).astype(
                np.str_
            ),
        )

    @classmethod
    def _from_features(cls, features: list[Feature]) -> "ObjectTable":
        keys = [k for k in (features[0].measurements if features else {}) if k != "area_um2"]
        return cls(
            np.array([f.geometry for f in features] or [], dtype=object),
            np.array([f.class_id for f in features], np.int64),
            np.array(
                [f.measurements.get("mean_probability", np.nan) for f in features], np.float32
            ),
            np.array([f.measurements.get("area_um2", np.nan) for f in features], np.float64),
            {k: np.array([f.measurements[k] for f in features], np.float64) for k in keys},
        )

    def bounds(self) -> NDArray[np.float64]:
        """``(n, 4)`` ``x0, y0, x1, y1`` per object."""
        return np.asarray(shapely.bounds(self.geometry)).reshape(-1, 4)

    def centroids(self) -> NDArray[np.float64]:
        return np.asarray(shapely.get_coordinates(shapely.centroid(self.geometry))).reshape(-1, 2)
