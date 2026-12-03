"""A promptable segmentation model folder for tests: a randomly initialised, two-layer
``Sam3Model`` (112 px input, ~1 MB) with a real ``Sam3Processor`` and a letter-level CLIP
tokenizer, built offline in a second, so nothing is downloaded or committed. Its card's
vocabulary: "cell" (synonym "nucleus") for class 0, "lymphocyte" for class 1; no class
is background, as in pathotrain's exports (type 0 is every nucleus)."""

import json
from pathlib import Path
from typing import Any

CARD: dict[str, Any] = {
    "name": "tiny-sam3",
    "version": "1",
    "task": "promptable_segmentation",
    "framework": "hf",
    "input": {"tile_size": 16, "mpp": 4.0, "normalisation": {"mean": [0.5] * 3, "std": [0.5] * 3}},
    "classes": [
        {"id": 0, "name": "cell", "color": [255, 0, 0]},
        {"id": 1, "name": "lymphocyte", "color": [0, 0, 255]},
    ],
    "recommended_overlap": 0.25,
    "prompt_vocabulary": [
        {"phrase": "cell", "synonyms": ["nucleus"], "class_id": 0},
        {"phrase": "lymphocyte", "class_id": 1},
    ],
}


def make_tiny_sam3(folder: Path, **card: Any) -> Path:
    """Write the model folder to ``folder``; ``card`` replaces top-level card keys."""
    import torch
    from transformers import (
        CLIPTokenizer,
        Sam3Config,
        Sam3ImageProcessor,
        Sam3Model,
        Sam3Processor,
        Sam3VisionConfig,
        Sam3ViTConfig,
    )

    folder.mkdir(parents=True)
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1, "!": 2}
    for c in "abcdefghijklmnopqrstuvwxyz":
        vocab[c] = len(vocab)
        vocab[c + "</w>"] = len(vocab)
    (folder / "vocab.json").write_text(json.dumps(vocab))
    (folder / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = CLIPTokenizer(str(folder / "vocab.json"), str(folder / "merges.txt"), pad_token="!")
    vit = Sam3ViTConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        global_attn_indexes=[1, 3],
        window_size=4,
        image_size=112,
        pretrain_image_size=56,
    )
    vision = Sam3VisionConfig(
        backbone_config=vit, fpn_hidden_size=32, backbone_feature_sizes=[[32, 32], [16, 16], [8, 8]]
    )
    small = {"hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 64}
    config = Sam3Config(
        vision_config=vision,
        text_config={
            "model_type": "clip_text_model",
            "vocab_size": len(vocab),
            "hidden_size": 32,
            "intermediate_size": 64,
            "projection_dim": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "max_position_embeddings": 32,
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
        },
        geometry_encoder_config={**small, "num_layers": 1},
        detr_encoder_config={**small, "num_layers": 1},
        detr_decoder_config={**small, "num_layers": 2, "num_queries": 10},
        mask_decoder_config={"hidden_size": 32, "num_attention_heads": 4},
    )
    torch.manual_seed(0)
    Sam3Model(config).save_pretrained(folder)
    image = Sam3ImageProcessor(size={"height": 112, "width": 112})
    Sam3Processor(image_processor=image, tokenizer=tokenizer).save_pretrained(folder)
    for scratch in ("vocab.json", "merges.txt"):
        (folder / scratch).unlink()
    (folder / "model_card.json").write_text(json.dumps(CARD | card))
    return folder
