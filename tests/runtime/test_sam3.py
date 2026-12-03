from pathlib import Path

import numpy as np
import pytest
import torch

from pathoinfer.config import PromptableOptions, RuntimeConfig
from pathoinfer.registry.loader import load_model
from pathoinfer.registry.model_card import PromptableCard, parse_card
from pathoinfer.runtime.local.sam3 import paint, prompt_phrases
from tests.fixtures.tiny_sam3 import CARD, make_tiny_sam3


def card() -> PromptableCard:
    parsed = parse_card(CARD)
    assert isinstance(parsed, PromptableCard)
    return parsed


def test_prompts_take_their_synonyms_and_must_be_in_the_vocabulary() -> None:
    assert prompt_phrases(card(), None) == [("cell", 0), ("nucleus", 0), ("lymphocyte", 1)]
    assert prompt_phrases(card(), ["lymphocyte"]) == [("lymphocyte", 1)]
    with pytest.raises(ValueError, match="not in the card's vocabulary"):
        prompt_phrases(card(), ["nucleus"])  # a synonym, not a phrase


def test_paint_gives_overlaps_to_the_higher_score_and_drops_small_leftovers() -> None:
    a = np.zeros((8, 8), bool)
    a[0:4, 0:4] = True
    b = np.zeros((8, 8), bool)
    b[2:6, 2:6] = True  # scores higher, so it takes the overlap; a keeps 12 pixels
    c = np.zeros((8, 8), bool)
    c[1:3, 1:3] = True  # scores lowest and lies inside a and b: no pixel left
    inst, classes, scores = paint([(0.6, a, 1), (0.9, b, 2), (0.5, c, 1)], 8, min_size=3)
    assert classes == [2, 1] and scores == [0.9, 0.6]
    assert (inst[b] == 1).all() and (inst[a & ~b] == 2).all()
    assert inst.max() == 2


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("transformers")
    return make_tiny_sam3(tmp_path_factory.mktemp("models") / "tiny_sam3")


def test_runtime_returns_painted_instances_with_padded_classes_and_scores(folder: Path) -> None:
    from pathoinfer.runtime.factory import make_runtime

    loaded, model_dir = load_model(folder)
    options = PromptableOptions(threshold=0.01, min_size_px=1)
    runtime = make_runtime(loaded, model_dir, RuntimeConfig(device="cpu", batch_size=4), options)
    torch.manual_seed(1)
    tiles = torch.randint(0, 256, (3, 16, 16, 3), dtype=torch.uint8)
    out = runtime.predict(tiles)
    labels, class_id, score = out["labels"], out["class_id"], out["score"]
    assert labels.shape == (3, 16, 16) and labels.dtype == torch.int32
    assert class_id.shape == score.shape and class_id.shape[0] == 3
    for i in range(3):
        n = int((score[i] > 0).sum())  # class 0 is a real class: count by score
        assert int(labels[i].max()) == n  # ids 1..n, each with a class
        assert set(class_id[i, :n].tolist()) <= {0, 1} and (class_id[i, n:] == 0).all()
        assert (score[i, :n] >= 0.01).all() and (score[i, n:] == 0).all()
        assert (score[i, :n].diff() <= 0).all()  # painted by score
    assert int((score > 0).sum()) > 0  # the random model finds something at 0.01
    same = runtime.predict(tiles[:1])  # a tile's result does not depend on its batch
    k = int((score[0] > 0).sum())
    assert torch.equal(same["labels"][0], labels[0])
    assert torch.equal(same["class_id"][0, :k], class_id[0, :k])


def test_triton_cannot_serve_a_promptable_model(folder: Path) -> None:
    from pathoinfer.runtime.factory import make_runtime

    loaded, model_dir = load_model(folder)
    with pytest.raises(ValueError, match="not on Triton"):
        make_runtime(loaded, model_dir, RuntimeConfig(triton_url="triton:8001"))
