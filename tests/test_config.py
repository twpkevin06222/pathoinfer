import json
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from patchology.color import REFERENCE_STAINS
from pathoinfer.config import RunConfig, TilingConfig, load_config
from pathoinfer.registry.model_card import InputSpec

EXAMPLES = Path(__file__).parents[1] / "examples"
BASE = {"task": "detection", "model": "m.onnx", "slides": "s.svs"}


@pytest.mark.parametrize(
    "task", ["segmentation", "detection", "classification", "instance", "promptable_segmentation"]
)
def test_example_config_loads(task: str) -> None:
    cfg = load_config(EXAMPLES / f"{task.removesuffix('_segmentation')}.yaml")
    assert cfg.task == task
    assert cfg.tiling.icc


@pytest.mark.parametrize(
    "section",
    [
        {"tiling": {"slide_mpp": 0.25}},  # no override: slides without a resolution are refused
        {"tiling": {"tissue": {"methd": "otsu"}}},
        {"tiling": {"tissue": {"method": "nope"}}},
        {"tiling": {"overlap": 1.0}},
        {"loader": {"num_workers": -1}},
        {"outputs": {"format": "csv"}},
        {"class_colors": {"tumor": [256, 0, 0]}},
    ],
)
def test_bad_settings_are_rejected(section: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(BASE | section)


def test_slides_from_paths_globs_and_list_files(tmp_path: Path) -> None:
    slides = [tmp_path / f"slide_name-0{i}.svs" for i in range(4)]
    for s in slides:
        s.touch()
    (tmp_path / "list.txt").write_text(f"{slides[0].name}\n\n{slides[1]}\n")
    pl.DataFrame({"path": [slides[2].name]}).write_csv(tmp_path / "list.csv")
    pl.DataFrame({"path": [str(slides[3])]}).write_parquet(tmp_path / "list.parquet")
    cfg = RunConfig.model_validate(
        BASE
        | {
            "slides": [
                str(tmp_path / "list.txt"),
                str(tmp_path / "list.csv"),
                str(tmp_path / "list.parquet"),
                str(tmp_path / "*.svs"),
            ]
        }
    )
    assert cfg.slide_paths() == slides
    assert RunConfig.model_validate(BASE | {"slides": str(slides[1])}).slide_paths() == [slides[1]]


def test_settings_hash_tracks_what_changes_outputs() -> None:
    base = RunConfig.model_validate(BASE)
    same = base.model_copy(
        update={
            "slides": ["other.svs"],
            "resume": False,
            "loader": base.loader.model_copy(update={"num_workers": 0}),
            "instance": base.instance.model_copy(update={"workers": 0}),
        }
    )
    assert base.settings_hash("{}") == same.settings_hash("{}")
    changed = RunConfig.model_validate(BASE | {"detection": {"nms_iou": 0.3}})
    assert changed.settings_hash("{}") != base.settings_hash("{}")
    threshold = RunConfig.model_validate(BASE | {"instance": {"threshold": 0.6}})
    assert threshold.settings_hash("{}") != base.settings_hash("{}")
    assert base.settings_hash('{"version": "2"}') != base.settings_hash("{}")


def test_settings_hash_tracks_the_target_stains_not_their_path(tmp_path: Path) -> None:
    def with_tiling(**tiling: object) -> str:
        return RunConfig.model_validate(BASE | {"tiling": tiling}).settings_hash("{}")

    target = tmp_path / "stains.json"
    target.write_text(json.dumps(REFERENCE_STAINS.to_dict()))
    off = with_tiling()
    assert with_tiling(stain_sample_tiles=8, stain_target=target) == off  # unused when off
    first = with_tiling(stain_normalization="macenko", stain_target=target)
    assert first != off
    changed = REFERENCE_STAINS.to_dict() | {"max_concentrations": [1.0, 1.0]}
    target.write_text(json.dumps(changed))
    assert with_tiling(stain_normalization="macenko", stain_target=target) != first


def test_stain_normalization_follows_the_card_unless_set() -> None:
    card = json.loads((Path(__file__).parent / "fixtures/tiny_seg/model_card.json").read_text())
    plain = InputSpec.model_validate(card["input"])
    target = REFERENCE_STAINS.to_dict() | {"max_concentrations": [1.5, 1.0]}
    stain = {"method": "macenko", "target": target, "sample_tiles": 8}
    stained = InputSpec.model_validate(card["input"] | {"stain_normalization": stain})

    followed = TilingConfig().color_options(stained)
    assert followed["stain_target"].to_dict() == target
    assert followed["stain_sample_tiles"] == 8 and followed["icc"]
    assert TilingConfig().color_options(plain) == {"icc": True}
    assert TilingConfig(stain_normalization="none").color_options(stained) == {"icc": True}
    override = TilingConfig(stain_normalization="macenko").color_options(stained)
    assert override["stain_target"] is None and override["stain_sample_tiles"] == 64


def test_stain_target_must_exist() -> None:
    with pytest.raises(ValidationError, match="stain_target"):
        RunConfig.model_validate(BASE | {"tiling": {"stain_target": "missing.json"}})
