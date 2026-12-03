"""SAM 3 runtime: every tile prompted with text phrases, to an instance map per tile.

For a ``PromptableCard`` folder (pathotrain's ``pathosam.export``: SAM 3 as a transformers
folder, the fine-tuned halves merged in). Per batch, as pathotrain trains and scores it:
:func:`~pathoinfer.runtime.base.preprocess` normalises the tiles (mean = std = 0.5),
they are resized bilinearly to SAM 3's input size (1008 px), encoded once, and each
phrase (with its synonyms) runs ``Sam3Model``'s detector on that encoding. The folder's
``Sam3Processor`` tokenises the phrases and post-processes the detections: kept from
``threshold``, masks cut at ``mask_threshold``, at the tile's size. Each detection takes
its phrase's class; where detections overlap, the higher score keeps the pixels, and one
left with under ``min_size_px`` pixels is dropped (pathotrain's ``cellseg.prompted.paint``).

The outputs are ``PromptableOutput``'s: ``labels`` ``(N, T, T)`` int32, ``class_id`` and
``score`` ``(N, K)`` with K the batch's largest instance count (0 padding). Batches run
whole, not in fixed-size chunks: eager PyTorch needs no fixed shape, and K differs from
chunk to chunk. The engine's loader already caps a batch at ``batch_size``.
"""

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from pathoinfer._extras import extra, require
from pathoinfer.config import PromptableOptions
from pathoinfer.registry.model_card import ModelCard, PromptableCard
from pathoinfer.runtime.base import Outputs, preprocess, resolve_device

AUTOCAST_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def prompt_phrases(card: PromptableCard, prompts: list[str] | None) -> list[tuple[str, int]]:
    """``(phrase, class_id)`` for each phrase of ``prompts`` (vocabulary phrases; None:
    all) and its synonyms.

    Raises:
        ValueError: A prompt is not a phrase of the card's vocabulary.
    """
    vocabulary = {e.phrase: e for e in card.prompt_vocabulary}
    unknown = [p for p in prompts or [] if p not in vocabulary]
    if unknown:
        raise ValueError(f"prompts {unknown} are not in the card's vocabulary {list(vocabulary)}")
    chosen = [vocabulary[p] for p in prompts] if prompts else card.prompt_vocabulary
    return [(phrase, e.class_id) for e in chosen for phrase in (e.phrase, *e.synonyms)]


def paint(
    detections: list[tuple[float, NDArray[np.bool_], int]], size: int, min_size: int
) -> tuple[NDArray[np.int32], list[int], list[float]]:
    """An instance map, and each id ``1..K``'s class and score, from ``(score, mask,
    class_id)`` detections: higher scores claim their pixels first, and a detection left
    with fewer than ``min_size`` free pixels is dropped."""
    inst = np.zeros((size, size), np.int32)
    classes: list[int] = []
    scores: list[float] = []
    for score, mask, class_id in sorted(detections, key=lambda d: -d[0]):
        free = mask & (inst == 0)
        if free.sum() < min_size:
            continue
        classes.append(class_id)
        scores.append(score)
        inst[free] = len(classes)
    return inst, classes, scores


class Sam3Runtime:
    def __init__(
        self,
        card: PromptableCard,
        model_dir: Path,
        *,
        options: PromptableOptions | None = None,
        device: str = "auto",
        batch_size: int = 8,
        autocast: Literal["bf16", "fp16"] | None = None,
    ) -> None:
        transformers = require("transformers", extra("sam3"))
        self.card: ModelCard = card  # the Runtime protocol's type
        self.batch_size = batch_size
        self.options = options or PromptableOptions()
        self.device = resolve_device(device)
        self.dtype = AUTOCAST_DTYPES[autocast] if autocast else None
        self.processor: Any = transformers.Sam3Processor.from_pretrained(model_dir)
        model = transformers.Sam3Model.from_pretrained(model_dir)
        self.model: Any = model.to(self.device).eval()
        self.side = int(model.config.vision_config.backbone_config.image_size)
        self.prompts = []
        for phrase, class_id in prompt_phrases(card, self.options.prompts):
            tokens = self.processor(text=[phrase], return_tensors="pt").to(self.device)
            self.prompts.append((class_id, tokens["input_ids"], tokens["attention_mask"]))

    def predict(self, batch: torch.Tensor) -> Outputs:
        if batch.shape[0] == 0:
            raise ValueError("empty batch")
        n, size = batch.shape[0], self.card.input.tile_size
        o = self.options
        found: list[list[tuple[float, NDArray[np.bool_], int]]] = [[] for _ in range(n)]
        x = preprocess(batch, self.card, self.device)
        with (
            torch.inference_mode(),
            torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype is not None),
        ):
            pixels = F.interpolate(x, (self.side, self.side), mode="bilinear")
            vision = self.model.get_vision_features(pixel_values=pixels)
            for class_id, ids, mask in self.prompts:
                pred = self.model(
                    vision_embeds=vision,
                    input_ids=ids.expand(n, -1),
                    attention_mask=mask.expand(n, -1),
                )
                results = self.processor.post_process_instance_segmentation(
                    pred,
                    threshold=o.threshold,
                    mask_threshold=o.mask_threshold,
                    target_sizes=[(size, size)] * n,
                )
                for tile, r in zip(found, results, strict=True):
                    scores = r["scores"].float().cpu().numpy()
                    masks = r["masks"].bool().cpu().numpy()
                    tile += [(float(s), m, class_id) for s, m in zip(scores, masks, strict=True)]
        painted = [paint(tile, size, o.min_size_px) for tile in found]
        k = max(1, *(len(classes) for _, classes, _ in painted))
        kinds = np.zeros((n, k), np.int64)
        confidence = np.zeros((n, k), np.float32)
        for i, (_, classes, scores) in enumerate(painted):
            kinds[i, : len(classes)] = classes
            confidence[i, : len(scores)] = scores
        labels = np.stack([inst for inst, _, _ in painted])
        return {
            "labels": torch.from_numpy(labels).to(self.device),
            "class_id": torch.from_numpy(kinds).to(self.device),
            "score": torch.from_numpy(confidence).to(self.device),
        }

    def warmup(self) -> None:
        size = self.card.input.tile_size
        self.predict(torch.zeros((self.batch_size, size, size, 3), dtype=torch.uint8))
