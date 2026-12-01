"""DuckDB queries over many slides' Parquet outputs, returned as Polars frames.

Arguments are paths or globs, e.g. ``"out/*.objects.parquet"`` and
``"out/*.summary.parquet"``. Files are read by column name, so slides from different
models can share one query.

Classification runs write tiles and, over them, threshold regions; the queries count
tiles only, as the summary does. Files from before 0.2.0 have no ``object_type`` column
and hold no classification runs, so they count whole.
"""

from pathlib import Path

import duckdb
import polars as pl

from pathoinfer._logging import log_call


@log_call
def class_density(
    objects: str | Path, summaries: str | Path, min_score: float | None = None
) -> pl.DataFrame:
    """Objects per class per slide, and per mm² of tissue. Classes with no objects get 0.
    ``min_score`` drops scored objects (detections, and regions by their
    ``mean_probability``) below it; unscored objects always count."""
    return _query(
        f"""
        WITH counts AS (
            SELECT slide_id, class_id, count(*) AS count
            FROM read_parquet($objects, union_by_name = true)
            WHERE ($min_score IS NULL OR score IS NULL OR score >= $min_score)
              AND {_counted(objects)}
            GROUP BY ALL
        )
        SELECT s.slide_id, s.slide_name, s.class_id, s.class_name,
               coalesce(c.count, 0) AS count,
               s.tissue_area_um2 / 1e6 AS tissue_area_mm2,
               coalesce(c.count, 0) / (s.tissue_area_um2 / 1e6) AS per_mm2
        FROM read_parquet($summaries, union_by_name = true) s
        LEFT JOIN counts c USING (slide_id, class_id)
        ORDER BY s.slide_id, s.class_id
        """,
        objects=str(objects),
        summaries=str(summaries),
        min_score=min_score,
    )


@log_call
def score_histogram(objects: str | Path, bins: int = 10) -> pl.DataFrame:
    """Objects per score bin, per slide and class: ``bins`` equal bins over [0, 1]
    (a score of 1 falls in the last). Objects without a score are skipped, as are
    classification regions."""
    return _query(
        f"""
        SELECT slide_id, class_name,
               least(floor(score * $bins), $bins - 1)::INTEGER AS bin,
               bin / $bins AS lower, (bin + 1) / $bins AS upper,
               count(*) AS count
        FROM read_parquet($objects, union_by_name = true)
        WHERE score IS NOT NULL AND {_counted(objects)}
        GROUP BY ALL
        ORDER BY slide_id, class_name, bin
        """,
        objects=str(objects),
        bins=bins,
    )


def _counted(objects: str | Path) -> str:
    """SQL condition for the rows the queries count: not classification regions.
    Referencing ``object_type`` fails when no file has it (all pre-0.2.0)."""
    with duckdb.connect() as con:
        columns = con.sql(
            "DESCRIBE SELECT * FROM read_parquet($objects, union_by_name = true)",
            params={"objects": str(objects)},
        ).pl()["column_name"]
    if "object_type" not in columns:
        return "true"
    return "(task <> 'classification' OR object_type IS DISTINCT FROM 'annotation')"


def _query(sql: str, **params: object) -> pl.DataFrame:
    with duckdb.connect() as con:
        frame: pl.DataFrame = con.sql(sql, params=params).pl()
        return frame
