# pathoinfer - SAM 3 runtime

pathoinfer runs SAM 3 model folders, the ones pathotrain's `pathosam.export` writes,
as the tile task `promptable_segmentation`. Every tile is prompted with text phrases,
and each object SAM 3 finds becomes an instance row: a polygon, the class of its phrase
and its detection score.

```bash
pip install 'pathoinfer[sam3]'           # transformers >= 5.21.0
pathoinfer validate examples/promptable.yaml
pathoinfer run examples/promptable.yaml
```

| Step | What it does | Status |
|---|---|---|
| 1. Text-prompt runs | Every tile prompted with the card's phrases (`Sam3Model`), written as instance outputs | Built |
| 2. Box prompts | Level-0 boxes to one mask each (`Sam3TrackerModel`): the box-to-mask step of `docs/vlm_grounding.md`, and click and box prompts in a viewer | Next |

Text prompts came first because they are the better zero-shot route today. In
pathotrain's `pathosam.eval`, on the same 20 validation tiles, text prompts reach bPQ
0.67, and Qwen3-VL-4B boxes segmented by SAM 3 reach 0.14-0.15.

Not supported: ONNX, TensorRT or Triton for the concept model (pathotrain exports only
the tracker to ONNX), `convert` and `convert parity`, and remote runs (`runtime.triton_url`
is refused).

## The card

`PromptableCard` (`docs/model_contract.md`) is a tile card, the only one with
framework `hf`: a transformers folder (`model.safetensors`, `config.json`, processor
and tokenizer files) that `Sam3Model.from_pretrained` loads. Its `prompt_vocabulary`
lists `{phrase, synonyms, class_id}`. Every class is an object class unless
`background_id` names one: pathotrain's type 0 means "every nucleus", so its exports
leave `background_id` null. `input` is the tile size and mpp the model was
trained at; SAM 3's own 1008 px input is the runtime's concern. `output` is fixed (the
runtime's three tensors), so a card leaves it out.

Cards that `pathosam.export` wrote before 2026-12-03 used `framework: transformers` and
extra fields (`input.image_size`, `licence`, provenance keys outside `source_metadata`),
and are refused with a list of the problems. Export them again.

## Runtime: `runtime/local/sam3.py`

`Sam3Runtime` follows the tile `Runtime` protocol, so the engine, readers, scheduler
and timings are unchanged. `make_runtime` picks it for any `PromptableCard`. Per batch,
as pathotrain trains and scores the model:

1. `preprocess` normalises the tiles (mean = std = 0.5), as for every runtime.
2. The tiles are resized bilinearly to SAM 3's input size and encoded once.
3. Each chosen phrase, and each of its synonyms, runs the detector on that encoding.
4. The folder's `Sam3Processor` post-processes the detections: kept from `threshold`,
   masks cut at `mask_threshold`, at the tile's size.
5. Per tile, overlaps go to the higher score, and an object left with fewer than
   `min_size_px` pixels is dropped (pathotrain's `cellseg.prompted.paint`).

| Output | Shape | Holds |
|---|---|---|
| `labels` | (N, T, T) int32 | Instance map at tile size, 0 = none |
| `class_id` | (N, K) int64 | Class of instance id `1..K`, 0 = padding |
| `score` | (N, K) float32 | Detection score of instance id `1..K` |

K is the batch's largest instance count. The runtime runs each batch whole rather than
in fixed-size chunks: eager PyTorch needs no fixed shape, and K differs between chunks.
The engine's loader already caps a batch at `runtime.batch_size`.

## Stitching

`stitch/instance.py` handles both instance tasks. HoVer-Net outputs go through the
watershed first (`hovernet_columns`); SAM 3's instance maps go straight on
(`label_columns`). From the instance map on, both share `owned_columns`:

- An object is kept by the tile whose core holds its centroid, so it is reported once.
- Polygons come from `post/vectorise.py`, as for every task.
- Per-tile work runs in a worker pool (`promptable.workers`).

A SAM 3 row's `score` is its detection score, and its only measurement is
`perimeter_um`. Rows are QuPath detections, as for the instance task, and the writers
are unchanged.

## Config

The `promptable` section (`examples/promptable.yaml`):

| Key | Default | Meaning |
|---|---|---|
| `prompts` | `null` | Vocabulary phrases to prompt (each with its synonyms); `null` prompts all. A synonym or unknown phrase is a `validate` error |
| `threshold` | `0.5` | Detection score kept from |
| `mask_threshold` | `0.5` | Mask probability cut |
| `min_size_px` | `10` | Objects left with fewer model pixels after overlaps are dropped |
| `simplify_px`, `smooth` | `1.0`, `2` | Polygon shaping, as for `instance` |
| `workers` | `4` | Processes for per-tile polygons; never changes the output |

The section enters `settings_hash` only for promptable runs. Other tasks' hashes, and
so their resume markers, are unchanged.

## Step 2: box prompts (sketch)

`Sam3Runtime.segment_boxes(tile, boxes) -> (masks, iou_scores)` will run the tracker
half of the same folder on one tile's level-0 boxes. Grounding reads a crop around each
box at the card's mpp, as `vlm_grounding.md` decides. It drops boxes whose predicted IoU
falls below a threshold, then reuses `owned_columns`.

## Open question: tile size

The concept model trained on 256 px tiles, each enlarged to 1008 px, so a slide costs
one ViT-L pass per 256 px tile. Running 1008 px tiles natively would cost about 16x
less encoder time per slide area, but differs from training. Measure both with
`scripts/bench_infer.py` and pathosam's PQ before changing a card's `tile_size`.

## Tests

- **`tests/fixtures/tiny_sam3.py`:** builds a randomly initialised two-layer
  `Sam3Model` (112 px input, about 1 MB) with a real `Sam3Processor` and a letter-level
  CLIP tokenizer, offline, in a test's temporary folder. Nothing is downloaded or
  committed.
- **`tests/registry/test_model_card.py`:** the card parses. Unknown classes, duplicate
  phrases, `hf` with another task and the old export's fields are refused.
- **`tests/runtime/test_sam3.py`:** phrases and synonyms, overlap painting, output
  shapes and padding, results independent of batch, and Triton refused.
- **`tests/stitch/test_instance.py`:** instance maps on seams and corners are owned
  once, keep their classes and scores, and run in the worker pool.
- **`tests/engine/test_pipeline.py`:** a synthetic slide end to end, and `validate`
  refusing a synonym as a prompt.

The SAM 3 tests skip without transformers, so CI (`[onnx,serve]`) covers the card and
stitcher and skips the runtime.
