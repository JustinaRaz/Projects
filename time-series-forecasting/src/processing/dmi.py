import logging
from pathlib import Path

import polars as pl

from config.settings import get_settings
from src.config.logger_config import setup_logging
from src.models.data import DMI_PARAMETERS, DMI_SCHEMA

setup_logging()
logger = logging.getLogger(__name__)
settings = get_settings()


def prepare_dmi(folder_path: Path, year: int|str) -> None:
    """
    Load, transform, and save DMI weather observations.

    Processes individual NDJSON files and combines them
    into one yearly Parquet file.
    """
    logger.info(f"Preparing DMI weather data from {year}.")

    folder_path = Path(folder_path) / str(year)
    weather_files = sorted(folder_path.rglob("*.txt"))

    output_dir = settings.processed_weather_data_dir / str(year)
    output_dir.mkdir(parents=True, exist_ok=True)

    def transform(lf: pl.LazyFrame) -> pl.LazyFrame:
        props = pl.col("properties").struct
        coords = pl.col("geometry").struct.field("coordinates")

        return (
            lf
            .filter(
                props.field("parameterId").is_in(DMI_PARAMETERS)
            )
            .select(
                props.field("observed")
                    .str.to_datetime(
                        "%Y-%m-%dT%H:%M:%SZ",
                        time_zone="UTC",
                        strict=False,
                    )
                    .alias("TimeUTC"),
                props.field("stationId"),
                props.field("parameterId")
                    .cast(pl.Categorical),
                props.field("value"),
                coords.list.get(0).alias("longitude"),
                coords.list.get(1).alias("latitude"),
            )
        )

    for src in weather_files:
        dst = output_dir / f"{src.stem}.parquet"

        if dst.exists():
            continue

        tmp = dst.with_suffix(".tmp")

        (
            transform(
                pl.scan_ndjson(src, schema=DMI_SCHEMA)
            )
            .sink_parquet(tmp, compression="zstd")
        )

        tmp.replace(dst)

        logger.info("Combining individual files into one dataset.")

        master = output_dir / "dmi_master.parquet"
        master_tmp = master.with_suffix(".tmp")

        parts = sorted(p for p in output_dir.glob("*.parquet") if p != master)

        (
            pl.scan_parquet(parts)
            .sink_parquet(master_tmp, compression="zstd")
        )
        master_tmp.replace(master)

        for part in parts:
            part.unlink()

        logger.info(f"Saved {master} and removed {len(parts)} intermediate files.")