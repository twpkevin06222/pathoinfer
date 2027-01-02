import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from patchology.color import REFERENCE_STAINS
from pathoinfer.registry.model_card import SegmentationCard, class_colors, parse_card


def test_default_colours_cycle_the_colormap() -> None:
    names = [f"c{i}" for i in range(21)]
    colors = class_colors(names, cmap="tab20")
    assert colors["c0"] == (31, 119, 180)  # tab20's first colour
    assert len({colors[n] for n in names[:20]}) == 20
    assert colors["c20"] == colors["c0"]


def test_overrides_replace_default_colours() -> None:
    colors = class_colors(["background", "tumor"], {"tumor": (255, 0, 0)})
    assert colors["tumor"] == (255, 0, 0)
    assert colors["background"] == class_colors(["background"])["background"]


def test_override_for_unknown_class_is_rejected() -> None:
    with pytest.raises(ValueError, match="tumour"):
        class_colors(["background", "tumor"], {"tumour": (255, 0, 0)})


FIXTURE = Path(__file__).parents[1] / "fixtures" / "tiny_seg" / "model_card.json"


def card(**changes: object) -> dict[str, Any]:
    return json.loads(FIXTURE.read_text()) | changes


def test_fixture_card_is_a_segmentation_card() -> None:
    parsed = parse_card(card())
    assert isinstance(parsed, SegmentationCard)
    assert parsed.background_id == 0
    assert parsed.output.tensor_names() == ("logits",)


DETECTION_OUTPUT = {
    "box_format": "xyxy",
    "box_units": "pixel",
    "score_threshold": 0.5,
}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"task": "detection", "output": DETECTION_OUTPUT}, "background_id"),
        ({"output": DETECTION_OUTPUT}, "activation"),
        ({"classes": [{"id": 1, "name": "tumor", "color": [1, 2, 3]}]}, "class ids"),
        ({"output": {"activation": "logits", "n_classes": 3}}, "3 classes"),
        ({"background_id": 5}, "background_id 5"),
        ({"file": "model.pt"}, "must end with .onnx"),
        (
            {"classes": [{"id": 0, "name": "bg"}, {"id": 1, "name": "t", "color": [0, 0, 0]}]},
            "color",
        ),
    ],
    ids=[
        "detection-has-no-background",
        "output-matches-task",
        "contiguous-ids",
        "n-classes",
        "background-is-a-class",
        "file-suffix",
        "color-required",
    ],
)
def test_invalid_cards_are_rejected(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        parse_card(card(**changes))


def test_promptable_card_takes_a_vocabulary_and_fixed_outputs() -> None:
    from pathoinfer.registry.model_card import PromptableCard
    from tests.fixtures.tiny_sam3 import CARD

    card = parse_card(CARD)
    assert isinstance(card, PromptableCard) and card.file == "model.safetensors"
    assert card.output.tensor_names() == ("labels", "class_id", "score")
    assert [e.synonyms for e in card.prompt_vocabulary] == [["nucleus"], []]
    assert card.background_id is None  # class 0 ("cell") is an object class


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"prompt_vocabulary": [{"phrase": "cell", "class_id": 3}]}, "not in classes"),
        ({"background_id": 0}, "names the background class"),
        (
            {"prompt_vocabulary": [{"phrase": "cell", "synonyms": ["cell"], "class_id": 1}]},
            "must be unique",
        ),
        ({"framework": "safetensors"}, "framework hf is for"),
        ({"image_size": 1008}, "Extra inputs"),  # pathosam.export's cards before 2026-12
    ],
)
def test_invalid_promptable_cards_are_rejected(changes: dict[str, object], message: str) -> None:
    from tests.fixtures.tiny_sam3 import CARD

    with pytest.raises(ValidationError, match=message):
        parse_card(CARD | changes)


def test_only_promptable_cards_use_hf() -> None:
    data = json.loads(
        (Path(__file__).parents[1] / "fixtures" / "tiny_seg" / "model_card.json").read_text()
    )
    with pytest.raises(ValidationError, match="framework hf is for"):
        parse_card(data | {"framework": "hf", "file": "model.safetensors"})


STAIN = {"method": "macenko", "target": REFERENCE_STAINS.to_dict()}


def test_stain_normalization_round_trips_and_is_left_out_when_unset() -> None:
    plain = card()
    # Not even as null: older releases refuse the key, and settings hashes would change.
    assert "stain_normalization" not in parse_card(plain).model_dump(mode="json")["input"]
    stained = parse_card(plain | {"input": plain["input"] | {"stain_normalization": STAIN}})
    assert parse_card(json.loads(stained.model_dump_json())) == stained
    assert stained.input.stain_normalization is not None
    assert stained.input.stain_normalization.sample_tiles == 64


def test_malformed_target_stains_are_rejected() -> None:
    bad = STAIN | {"target": {"matrix": [[1.0, 0.0]], "max_concentrations": [1.0, 1.0]}}
    data = card()
    with pytest.raises(ValidationError, match="matrix"):
        parse_card(data | {"input": data["input"] | {"stain_normalization": bad}})
