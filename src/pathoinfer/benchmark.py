"""Compare the formats one model can run in: speed, latency, memory and accuracy::

    python -m pathoinfer.benchmark MODEL_DIR --slides "val/*.tif" \\
        --calibration-slides "train/*.tif" [--exclude trt onnx_fp8] [--dry-run]

``MODEL_DIR`` is the fp32 ONNX model folder, the baseline. Its variants (``FORMATS``) are
looked up by their cards in ``--models`` (default: the folder ``MODEL_DIR`` is in), and the
missing ones are converted into it first, kept for next time: ``<name>_fp16``, ``_trt``,
``_fp16_trt``, ``_fp8`` and ``_fp8_trt``. FP8 is calibrated on ``--calibration-slides``;
without them a missing FP8 model is skipped. ``--keep-fp32`` is ``convert fp16``'s. For other
settings convert it yourself (``pathoinfer convert``): an existing variant is used as it is.

This measures the model alone (preprocessing and the copy to the GPU included), on tissue
tiles of ``--slides``, not a whole run: reading, stitching and writing add to that
(``scripts/perf_report.py``). Each run is a new process, in shuffled order, timed from its
first batch; the model files are read once before, so load times exclude the disk.
Accuracy is ``convert parity``'s comparison with the baseline, worst class per metric, on
windows of ``--slides``. It says how far a variant moved from the baseline, not how good
the model is. One format failing never stops the others.

``--config run.yaml`` adds whole slides: every format also runs ``--slides`` through
``pathoinfer run``'s code with that file's settings, for a second table of seconds per slide
and stage. The model is often a small part of a slide's time, so a format's speedup there can
be far below its speedup alone. The file's model, slides, device, batch size, ``resume`` and
output folder are replaced; outputs go to a temporary folder and are deleted. Model loading is
not in the slide times. Stages overlap in a run: ``read`` and ``stitch wait`` are time spent
waiting, not how fast those stages are.
"""

import argparse
import csv
import gc
import importlib.util
import json
import multiprocessing
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from pathoinfer.config import (
    CalibrationConfig,
    ParityConfig,
    QuantConfig,
    RunConfig,
    RuntimeConfig,
    expand_slides,
    load_config,
)
from pathoinfer.convert.common import CARD_FILE, calibration_tiles
from pathoinfer.convert.parity import score, stitched, windows
from pathoinfer.engine.scheduler import Timings
from pathoinfer.registry.loader import load_model
from pathoinfer.registry.model_card import ModelCard, parse_card
from pathoinfer.runtime.base import check_finite, resolve_device
from pathoinfer.runtime.factory import make_runtime

Row = dict[str, Any]


@dataclass(frozen=True)
class Format:
    framework: str
    precision: str
    parent: str | None  # the format it is converted from
    suffix: str  # of its folder's name
    size: float  # rough size relative to the fp32 ONNX model


FORMATS = {
    "onnx": Format("onnx", "fp32", None, "", 1.0),
    "onnx_fp16": Format("onnx", "fp16", "onnx", "_fp16", 0.5),
    "trt": Format("tensorrt", "fp32", "onnx", "_trt", 1.0),
    "trt_fp16": Format("tensorrt", "fp16", "onnx_fp16", "_fp16_trt", 0.5),
    "onnx_fp8": Format("onnx", "fp8", "onnx", "_fp8", 0.5),
    "trt_fp8": Format("tensorrt", "fp8", "onnx_fp8", "_fp8_trt", 0.5),
}


@dataclass(frozen=True)
class Plan:
    folders: dict[str, Path]  # every format to measure or convert
    measure: list[str]
    convert: list[str]  # in order: a format follows its parent
    skipped: dict[str, str]  # format -> why


def find_variants(source: ModelCard, models: Path) -> dict[str, Path]:
    """Folders in ``models`` holding a variant of ``source``, by format. A variant has the
    source's name, training run and classes, and a version derived from its version."""
    by_kind = {(f.framework, f.precision): name for name, f in FORMATS.items() if f.parent}
    found: dict[str, Path] = {}
    for path in sorted(models.glob(f"*/{CARD_FILE}")):
        try:
            card = parse_card(json.loads(path.read_text()))
        except ValueError:  # another kind of model, e.g. a VLM
            continue
        name = by_kind.get((card.framework, card.precision))
        if (
            name
            and card.name == source.name
            and card.version.startswith(f"{source.version}+")
            and card.provenance.training_run_id == source.provenance.training_run_id
            and card.classes == source.classes
        ):
            found.setdefault(name, path.parent)
    return found


def make_plan(
    source: Path,
    models: Path,
    exclude: Collection[str] = (),
    calibrated: bool = False,
    device: str = "auto",
) -> Plan:
    """What to measure, convert and skip. ``calibrated``: FP8 can be made if missing."""
    card, _ = load_model(str(source))
    if card.framework != "onnx" or card.precision != "fp32":
        raise ValueError(f"expected an fp32 ONNX model, got {card.framework} {card.precision}")
    if unknown := set(exclude) - (set(FORMATS) - {"onnx"}):
        raise ValueError(f"cannot exclude {sorted(unknown)}; choose from {list(FORMATS)[1:]}")
    found = {"onnx": source} | find_variants(card, models)
    folders = {n: found.get(n, models / f"{source.name}{f.suffix}") for n, f in FORMATS.items()}
    cuda = resolve_device(device).type == "cuda"
    measure, convert, skipped = [], [], {}
    for name, fmt in FORMATS.items():
        chain = _missing(name, found)
        if name in exclude:
            skipped[name] = "excluded"
        elif not cuda and (fmt.framework == "tensorrt" or fmt.precision == "fp8"):
            skipped[name] = "needs a CUDA GPU"
        elif fmt.framework == "tensorrt" and importlib.util.find_spec("tensorrt") is None:
            skipped[name] = "needs TensorRT: pip install 'pathoinfer[trt]'"
        elif "onnx_fp8" in chain and not calibrated:
            skipped[name] = "no FP8 model found, and no --calibration-slides to make one"
        else:
            measure.append(name)
            convert += [n for n in chain if n not in convert]
    for name in convert:
        if folders[name].exists():
            raise FileExistsError(
                f"{folders[name]} exists but is not {name} of this model (another training run "
                "or version?); delete it or choose another --models folder"
            )
    return Plan(folders, measure, convert, skipped)


def _missing(name: str, found: Collection[str]) -> list[str]:
    """The conversions that lead to ``name``, first one first."""
    parent = FORMATS[name].parent
    if name in found or parent is None:
        return []
    return [*_missing(parent, found), name]


def run_benchmark(
    source: Path,
    slides: str | list[str],
    *,
    models: Path | None = None,
    exclude: Collection[str] = (),
    calibration_slides: str | list[str] | None = None,
    keep_fp32: Collection[str] = (),
    batch_size: int = 32,
    batches: int = 120,
    warmup: int = 20,
    repeats: int = 3,
    config: Path | None = None,
    slide_repeats: int = 1,
    device: str = "auto",
    out: Path | None = None,
    dry_run: bool = False,
) -> tuple[list[Row], list[str]]:
    """One row per format measured, and the formats that failed (logged). ``out``: also
    write the rows to this new CSV file. ``config``: a run config; also run the whole slides
    with its settings, ``slide_repeats`` times per format. ``dry_run``: log the plan and do nothing."""
    if not 0 <= warmup < batches or min(repeats, slide_repeats, batch_size) < 1:
        raise ValueError("need 0 <= warmup < batches, and repeats and batch size >= 1")
    if out is not None and out.exists():
        raise FileExistsError(f"{out} exists; choose a new file")
    source = source.resolve()
    models = source.parent if models is None else models
    paths = _slides(slides)
    calibration = [] if calibration_slides is None else _slides(calibration_slides)
    plan = make_plan(source, models, exclude, bool(calibration), device)
    run = None if config is None else _slide_config(config, source, paths, batch_size, device)
    _log_plan(plan, source, models)
    if run is not None:
        logger.info("then {} whole slides per format, x{}", len(paths), slide_repeats)
    if {p.resolve() for p in paths} & {p.resolve() for p in calibration}:
        logger.warning("FP8 is calibrated on slides it is scored on: its accuracy will look better")
    if dry_run:
        return [], []

    start = time.perf_counter()
    timings = Timings()
    failed: list[str] = []
    for name in plan.convert:
        parent = FORMATS[name].parent
        with timings.stage("convert"):
            if parent in failed or not _attempt(
                f"converting {name}",
                _convert,
                name,
                plan.folders[str(parent)],
                plan.folders[name],
                [str(p) for p in calibration],
                list(keep_fp32),
                batch_size,
                device,
            ):
                failed.append(name)

    names = [n for n in plan.measure if n not in failed]
    runs: dict[str, list[Row]] = {n: [] for n in names}
    with tempfile.TemporaryDirectory() as tmp:
        tiles_file = Path(tmp) / "tiles.npy"
        card, _ = load_model(str(source))
        count = -(-64 // batch_size) * batch_size  # whole batches, at least 64 tiles
        with timings.stage("read_tiles"):
            tiles, _ = calibration_tiles(card, paths, count)
            np.save(tiles_file, np.resize(tiles, (count, *tiles.shape[1:])))  # repeats if short
        order = [n for n in names for _ in range(repeats)]
        random.Random(0).shuffle(order)
        for name in order:
            if name in failed:
                continue
            with timings.stage("measure"):
                row = _attempt(
                    f"measuring {name}",
                    _measure,
                    plan.folders[name],
                    tiles_file,
                    batch_size,
                    batches,
                    warmup,
                    device,
                )
            if row is None:
                failed.append(name)
                continue
            runs[name].append(row)
            logger.info("{}: {:.0f} tiles/s", name, row["tiles_per_s"])
    done = [n for n in names if n not in failed]
    accuracy: dict[str, Row] = {}
    if "onnx" in done and len(done) > 1:
        parity = ParityConfig(
            slides=[str(p) for p in paths],
            reference_device=device,
            candidate=RuntimeConfig(device=device, batch_size=batch_size, tensorrt=False),
        )
        folders = {n: plan.folders[n] for n in done if n != "onnx"}
        with timings.stage("accuracy"):
            accuracy = _attempt("comparing accuracy", _accuracy, source, folders, parity) or {}
        failed += [n for n in folders if n not in accuracy]
    whole: dict[str, Row] = {}
    if run is not None and done:
        with timings.stage("whole_slides"):
            folders = {n: plan.folders[n] for n in done}
            whole = _slide_rows(_run_slides(run, paths, folders, slide_repeats))
        failed += [n for n in done if n not in whole and n not in failed]
    rows = [
        _summary(name, runs[name], runs.get("onnx", []), plan.folders[name])
        | accuracy.get(name, {})
        | whole.get(name, {})
        for name in done
    ]
    logger.info("batch {}, median of {} runs\n{}", batch_size, repeats, table(rows))
    if whole:
        logger.info("whole slides, seconds per slide\n{}", slide_table(rows))
    wall = time.perf_counter() - start
    logger.info("benchmark finished in {:.1f} s: {}", wall, timings.summary(wall))
    if out is not None and rows:
        _write_csv(rows, out)
    if failed:
        logger.error("failed: {} (see the errors above)", ", ".join(failed))
    return rows, failed


def _slides(slides: str | list[str]) -> list[Path]:
    paths = expand_slides(slides)
    if not paths or (missing := [p for p in paths if not p.is_file()]):
        raise FileNotFoundError(f"no such slides: {missing if paths else slides}")
    return paths


def _slide_config(
    path: Path, source: Path, slides: list[Path], batch_size: int, device: str
) -> RunConfig:
    """The run config at ``path``, set to run ``slides`` as the benchmark does."""
    cfg = load_config(path)
    card, _ = load_model(str(source))
    if cfg.task != card.task:
        raise ValueError(f"{path} is for {cfg.task}, but {source} is a {card.task} model")
    if cfg.runtime.triton_url is not None:
        raise ValueError(f"{path} sets runtime.triton_url; the benchmark runs models locally")
    runtime = {"device": device, "batch_size": batch_size, "tensorrt": False}
    return cfg.model_copy(
        update={
            "slides": [str(p) for p in slides],
            "resume": False,
            "runtime": cfg.runtime.model_copy(update=runtime),
        }
    )


def _run_slides(
    cfg: RunConfig, slides: list[Path], folders: dict[str, Path], repeats: int
) -> dict[str, list[list[Row]]]:
    """Per format, each repeat's row per slide. A format that fails on a slide is left out:
    its times would cover other slides than the rest's."""
    # shortcut: one file per slide; formats with side folders (.mrxs) are read cold by the first
    _read(slides)
    runs: dict[str, list[list[Row]]] = {n: [] for n in folders}
    order = [n for n in folders for _ in range(repeats)]
    random.Random(0).shuffle(order)
    for name in order:
        if name not in runs:
            continue
        rows = _attempt(
            f"running whole slides with {name}",
            _time_slides,
            cfg.model_copy(update={"model": str(folders[name])}),
            slides,
        )
        if rows is None:
            del runs[name]
        else:
            runs[name].append(rows)
    return runs


def _time_slides(cfg: RunConfig, slides: list[Path]) -> list[Row]:
    """Run each slide as ``pathoinfer run`` does; its tiles, wall time and stages."""
    from pathoinfer.engine.pipeline import load, run_slide

    with tempfile.TemporaryDirectory() as tmp:
        cfg = cfg.model_copy(update={"outputs": cfg.outputs.model_copy(update={"dir": Path(tmp)})})
        model = load(cfg)
        results = [run_slide(cfg, path, model) for path in slides]
    return [{"tiles": r.tiles, "wall": r.wall_s, **r.timings} for r in results]


def _slide_rows(runs: dict[str, list[list[Row]]]) -> dict[str, Row]:
    """Per format: seconds per slide, in all and by stage (the median over the repeats of
    each slide, then the mean over slides), and the speedup over ``onnx``, for all slides
    together and of the slides that gained least and most."""

    def seconds(repeats: list[list[Row]], key: str) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.asarray(np.median([[r.get(key, 0.0) for r in rows] for rows in repeats], axis=0))

    base = seconds(runs["onnx"], "wall") if "onnx" in runs else None
    out: dict[str, Row] = {}
    for name, repeats in runs.items():
        wall = seconds(repeats, "wall")
        stages = dict.fromkeys(k for rows in repeats for row in rows for k in row)
        ratio = None if base is None else base / wall
        out[name] = {
            "slides": len(wall),
            "tiles_per_slide": round(float(seconds(repeats, "tiles").mean()), 1),
            "slide_s": round(float(wall.mean()), 3),
            "slide_speedup": None if base is None else round(float(base.sum() / wall.sum()), 3),
            "slide_speedup_min": None if ratio is None else round(float(ratio.min()), 3),
            "slide_speedup_max": None if ratio is None else round(float(ratio.max()), 3),
        } | {
            f"slide_{k}_s": round(float(seconds(repeats, k).mean()), 3)
            for k in stages
            if k not in ("tiles", "wall")
        }
    return out


def _read(files: Iterable[Path]) -> None:
    """Read ``files`` once, into the page cache."""
    for path in files:
        with path.open("rb") as f:
            while f.read(1 << 26):
                pass


def _log_plan(plan: Plan, source: Path, models: Path) -> None:
    logger.info("measuring {}", ", ".join(plan.measure))
    for name, why in plan.skipped.items():
        logger.info("skipping {}: {}", name, why)
    for name in plan.measure:
        if name not in plan.convert:
            logger.info("using {}: {}", name, plan.folders[name])
    if not plan.convert:
        return
    gb = _folder_gb(source)
    needed = sum(FORMATS[n].size for n in plan.convert) * gb
    logger.info(
        "converting {} into {}: about {:.1f} GB (plans also stay in ~/.cache/pathoinfer/plans)",
        ", ".join(plan.convert),
        models,
        needed,
    )
    free = shutil.disk_usage(models).free / 1e9
    if free < needed:
        raise OSError(f"{models} has {free:.1f} GB free, the conversions need about {needed:.1f}")


def _attempt[T](what: str, job: Callable[..., T], *args: Any) -> T | None:
    """``job(*args)`` in a fresh process, which frees its memory and isolates a crash;
    None, with the error logged, if it fails. Logs how long it took."""
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            result = pool.submit(job, *args).result()
    except Exception:  # noqa: BLE001  reported; the other formats go on
        logger.exception("{} failed after {:.1f} s", what, time.perf_counter() - start)
        return None
    logger.info("{} took {:.1f} s", what, time.perf_counter() - start)
    return result


def _convert(
    name: str,
    source: Path,
    out: Path,
    calibration: list[str],
    keep_fp32: list[str],
    batch_size: int,
    device: str,
) -> bool:
    fmt = FORMATS[name]
    if fmt.framework == "tensorrt":
        from pathoinfer.convert.tensorrt import build_plan

        index = resolve_device(device).index or 0
        build_plan(source, out, max_batch=max(64, batch_size), device=index)
    elif fmt.precision == "fp16":
        from pathoinfer.convert.fp16 import to_fp16

        to_fp16(source, out, keep_fp32_ops=keep_fp32)
    else:
        from pathoinfer.convert.ptq import quantise

        tiles = CalibrationConfig(slides=calibration, tiles=128)
        quantise(source, out, QuantConfig(precision="fp8", calibration=tiles))
    return True


def _measure(
    folder: Path, tiles_file: Path, batch_size: int, batches: int, warmup: int, device: str
) -> Row:
    """Load the model and time every batch from the first one."""
    _read(folder.iterdir())
    config = RuntimeConfig(device=device, batch_size=batch_size, tensorrt=False)
    target = resolve_device(device)
    tiles = torch.from_numpy(np.load(tiles_file))
    if target.type == "cuda":
        tiles = tiles.pin_memory()

    def sync() -> None:
        if target.type == "cuda":
            torch.cuda.synchronize(target)

    start = time.perf_counter()
    card, model_dir = load_model(str(folder))
    runtime = make_runtime(card, model_dir, config)
    sync()
    load_s = time.perf_counter() - start
    chunks = tiles.split(batch_size)  # type: ignore[no-untyped-call]
    times = []
    for i in range(batches):
        start = time.perf_counter()
        outputs = runtime.predict(chunks[i % len(chunks)])
        sync()
        times.append((time.perf_counter() - start) * 1e3)
    check_finite(outputs)
    steady = np.array(times[warmup:])
    p50, p95, p99 = np.percentile(steady, [50, 95, 99])
    return {
        "tiles_per_s": batch_size * len(steady) / (steady.sum() / 1e3),
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "load_s": load_s,
        "first_batch_ms": times[0],
        "warmup_ms": sum(times[:warmup]) - warmup * p50,  # extra time before the steady state
        "peak_ram_gb": _peak_ram_gb(),
        "vram_gb": _vram_gb(target),
    }


def _peak_ram_gb() -> float | None:
    """This process's peak resident memory. Not ``getrusage``: its peak survives exec, so
    it would include the parent's."""
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:  # not Linux
        return None
    kb = next(line.split()[1] for line in status.splitlines() if line.startswith("VmHWM"))
    return int(kb) * 1024 / 1e9


def _vram_gb(device: torch.device) -> float | None:
    """GPU memory this process holds, every library's included. Read after the last batch:
    the runtimes keep what they allocate. None where NVML cannot tell (some containers)."""
    if device.type != "cuda":
        return None
    import pynvml

    from pathoinfer.engine.scheduler import _nvml_index

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(_nvml_index(device.index or 0))
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        used = [p.usedGpuMemory for p in processes if p.pid == os.getpid()]
    except pynvml.NVMLError:
        return None
    return used[0] / 1e9 if used and used[0] else None


def _accuracy(source: Path, folders: dict[str, Path], cfg: ParityConfig) -> dict[str, Row]:
    """Per format, the worst class of each parity metric against ``source``."""
    logger.disable("pathoinfer.stitch")  # a line per window and format would bury the table
    card, model_dir = load_model(str(source))
    config = cfg.candidate.model_copy(update={"device": cfg.reference_device})
    reference = make_runtime(card, model_dir, config)
    sets = list(windows(card, cfg))
    if not sets:
        raise ValueError("no tissue tiles in the slides")
    # Scored on the objects only, and the label maps are large.
    baseline = [replace(r, rasters={}) for r in stitched(card, reference, sets, cfg)]
    del reference
    out = {}
    for name, folder in folders.items():
        try:
            variant, variant_dir = load_model(str(folder))
            runtime = make_runtime(variant, variant_dir, cfg.candidate)
            metrics = score(card, baseline, stitched(card, runtime, sets, cfg), cfg)
        except Exception:  # noqa: BLE001  reported; the other formats go on
            logger.exception("comparing {} failed", name)
            continue
        row: Row = {}
        for metric, values in metrics.items():
            worst = (max if metric.endswith("_max") else min)(values, key=values.__getitem__)
            row |= {metric: values[worst], f"{metric}_class": worst}
        out[name] = row
        del runtime
        gc.collect()
        torch.cuda.empty_cache()
    return out


def _summary(name: str, runs: list[Row], baseline: list[Row], folder: Path) -> Row:
    """Medians over the runs, and the spread of the throughput."""
    rates = [r["tiles_per_s"] for r in runs]
    base = float(np.median([r["tiles_per_s"] for r in baseline])) if baseline else None
    medians = {
        k: None if runs[0][k] is None else round(float(np.median([r[k] for r in runs])), 3)
        for k in runs[0]
    }
    return {
        "format": name,
        "speedup": round(float(np.median(rates)) / base, 3) if base else None,
        **medians,
        "tiles_per_s_min": round(min(rates), 3),
        "tiles_per_s_max": round(max(rates), 3),
        "size_gb": round(_folder_gb(folder), 3),
    }


def _folder_gb(folder: Path) -> float:
    return sum(p.stat().st_size for p in folder.iterdir() if p.is_file()) / 1e9


def table(rows: list[Row]) -> str:
    """The rows as a Markdown table."""
    metrics = _metrics(rows)
    head = ["format", "tiles/s (min-max)", "speedup", "p50 ms", "p99 ms", "warmup ms"]
    head += ["load s", "RAM GB", "VRAM GB", "size GB", *(f"{m} (worst class)" for m in metrics)]
    lines = [head, ["---"] + ["---:"] * (len(head) - 1)]
    for r in rows:
        line = [
            r["format"],
            f"{r['tiles_per_s']:.0f} ({r['tiles_per_s_min']:.0f}-{r['tiles_per_s_max']:.0f})",
            _cell(r["speedup"], ".2f", "x"),
            *(_cell(r[k], ".1f") for k in ("p50_ms", "p99_ms", "warmup_ms")),
            *(_cell(r[k], ".1f") for k in ("load_s", "peak_ram_gb", "vram_gb", "size_gb")),
        ]
        line += [f"{r[m]:.3f} ({r[f'{m}_class']})" if m in r else "-" for m in metrics]
        lines.append(line)
    return _markdown(lines)


def slide_table(rows: list[Row]) -> str:
    """The whole-slide part of the rows as a Markdown table: each stage's seconds per slide
    and share of the slide's time."""
    rows = [r for r in rows if "slide_s" in r]
    stages = list(dict.fromkeys(k for r in rows for k in r if re.fullmatch(r"slide_\w+_s", k)))
    head = ["format", "slides", "tiles/slide", "s/slide", "speedup (min-max of a slide)"]
    head += [k[len("slide_") : -len("_s")].replace("_", " ") for k in stages]
    lines = [head, ["---"] + ["---:"] * (len(head) - 1)]
    for r in rows:
        low, high = (_cell(r[f"slide_speedup_{k}"], ".2f") for k in ("min", "max"))
        line = [r["format"], str(r["slides"]), f"{r['tiles_per_slide']:.0f}", f"{r['slide_s']:.1f}"]
        line.append(f"{_cell(r['slide_speedup'], '.2f', 'x')} ({low}-{high})")
        line += [f"{r[k]:.1f} ({100 * r[k] / max(r['slide_s'], 1e-9):.0f}%)" for k in stages]
        lines.append(line)
    return _markdown(lines)


def _markdown(lines: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _cell(value: float | None, spec: str, unit: str = "") -> str:
    return "-" if value is None else f"{value:{spec}}{unit}"


def _metrics(rows: Iterable[Row]) -> list[str]:
    return list(dict.fromkeys(k for r in rows for k in r if f"{k}_class" in r))


def _write_csv(rows: list[Row], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("wrote {}", out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pathoinfer.benchmark",
        description="Compare the formats one model can run in: speed, memory and accuracy.",
    )
    parser.add_argument("source", type=Path, metavar="MODEL_DIR", help="fp32 ONNX model folder")
    parser.add_argument(
        "--slides", nargs="+", required=True, help="slides to measure on: paths, globs or lists"
    )
    parser.add_argument(
        "--calibration-slides", nargs="+", help="other slides, to make a missing FP8 model"
    )
    parser.add_argument(
        "--models", type=Path, help="folder holding the variants (default: MODEL_DIR's parent)"
    )
    parser.add_argument("--exclude", nargs="+", default=[], choices=list(FORMATS)[1:])
    parser.add_argument(
        "--keep-fp32",
        nargs="+",
        default=[],
        metavar="OP",
        help="op types to keep in FP32 when making a missing FP16 model",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, default=120, help="per run, warmup included")
    parser.add_argument("--warmup", type=int, default=20, help="batches left out of the speed")
    parser.add_argument("--repeats", type=int, default=3, help="runs per format")
    parser.add_argument(
        "--config",
        type=Path,
        metavar="RUN_YAML",
        help="also run the whole slides with this run config's settings, for time per stage",
    )
    parser.add_argument(
        "--slide-repeats", type=int, default=1, help="whole-slide runs per format (default 1)"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--out", type=Path, default=Path("benchmark.csv"), help="new CSV file")
    parser.add_argument("--dry-run", action="store_true", help="show the plan only")
    args = vars(parser.parse_args(argv))
    try:
        _, failed = run_benchmark(args.pop("source"), args.pop("slides"), **args)
    except (ValueError, OSError) as error:
        logger.error("{}", error)
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
