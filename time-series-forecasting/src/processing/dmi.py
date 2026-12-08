import logging
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pvlib

from config.settings import get_settings
from src.config.logger_config import setup_logging
from src.models.data import DMI_PARAMETERS, DMI_SCHEMA

setup_logging()
logger = logging.getLogger(__name__)
settings = get_settings()

DMI_INTERPOLATION = {
    "humidity": "linear",
    "pressure_at_sea": "linear",
    "temp_dew": "linear",
    "temp_dry": "linear",
    "cloud_cover": "linear",
    "radia_glob": "radiation",
    "wind_u": "linear",
    "wind_v": "linear",
}

def raw_to_parquet(raw_files: list, output_dir: Path):
    """Per-file conversion (from dmi raw to dmi parquet).
    """
    for raw_file in raw_files:
        parquet_file = output_dir / f"{raw_file.stem}.parquet"

        if parquet_file.exists():
            logger.debug(f"Data from {raw_file.stem} was already created. Skipping.")
            continue

        tmp = parquet_file.with_suffix(".tmp")

        transform(pl.scan_ndjson(raw_file, schema=DMI_SCHEMA)).sink_parquet(tmp, compression="zstd")
        
        tmp.replace(parquet_file)
        

def transform(lf: pl.LazyFrame, station_ids: list) -> pl.LazyFrame:
    """Transforms raw DMI observations into a clean LazyFrame."""

    properties = pl.col("properties").struct
    coords = pl.col("geometry").struct.field("coordinates")

    return (
        lf
        .filter(properties.field("parameterId").is_in(DMI_PARAMETERS))
        .select(
            properties.field("observed")
            .str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC", strict=False)
            .alias("TimeUTC"),

            properties.field("created")
            .str.to_datetime("%Y-%m-%dT%H:%M:%S%.fZ", time_zone="UTC", strict=False)
            .alias("created"),

            properties.field("stationId").alias("stationId"),
            properties.field("parameterId").cast(pl.Utf8).alias("parameterId"),
            properties.field("value"),
            coords.list.get(0).alias("longitude"),
            coords.list.get(1).alias("latitude"),
        )
        .filter(pl.col("stationId").is_in(station_ids))
    )
    
def interpolate_linear(series: pd.Series) -> pd.Series:
    """Performs linear interpolation.

    Args:
        series (pd.Series): _description_

    Returns:
        pd.Series: _description_
    """
    return series.interpolate(
        method="time", # considers timestamp spacing between valid observations
        limit_area="inside", # fills in missing values surrounded by valid values
        limit=4 # does not allow interpolation if data is missing for 4 consecutive timestamps (1 hour)
    )

def interpolate_radiation(series: pd.Series, latitude: float, longitude: float) -> pd.Series:

    solar_position = pvlib.solarposition.get_solarposition(
        time=series.index,
        latitude=latitude,
        longitude=longitude)

    solar_elevation = solar_position["apparent_elevation"]

    nighttime = solar_elevation <= 0 # bool values True/False when nighttime

    # Interpolate radiation during daylight only.
    interpolated = series.interpolate(method="time", limit_area="inside", limit=4)

    # Set nighttime radiation to zero.
    interpolated.loc[nighttime] = 0.0

    return interpolated

def interpolate_station(station_df: pd.DataFrame, interpolation_rules: dict[str, str]) -> pd.DataFrame:
    """_summary_

    Args:
        station_df (pd.DataFrame): _description_
        interpolation_rules (dict[str, str]): _description_

    Returns:
        pd.DataFrame: _description_
    """

    station_df = station_df.sort_values("TimeUTC")
    station_df = station_df.set_index("TimeUTC")

    resampled = station_df.resample("15min").mean(numeric_only=True) # resample to 15-min intervals

    # station coordinates - needed for solar radiation interpolation
    latitude = station_df["latitude"].iloc[0]
    longitude = station_df["longitude"].iloc[0]

    for column, method in interpolation_rules.items():

        if column not in resampled.columns:
            logger.warning(f"Parameter {column} doesn't exist in the dataset.")
            continue

        if method == "linear":
            resampled[column] = interpolate_linear(resampled[column])

        elif method == "radiation":
            resampled[column] = interpolate_radiation(resampled[column], latitude, longitude)

    return resampled.reset_index() #reset timestamp as a column
    
def interpolate(df: pd.DataFrame, interpolation_rules: dict[str, str], output_dir: Path) -> pd.DataFrame:
    """_summary_

    Args:
        df (pd.DataFrame): _description_
        interpolation_rules (dict[str, str]): _description_

    Returns:
        pd.DataFrame: _description_
    """

    interpolated_stations = []

    for station_id, station_df in df.groupby("stationId"):

        station_df = station_df.copy()

        # interpolation per station
        interpolated = interpolate_station(station_df, interpolation_rules)

        # restore station id
        interpolated["stationId"] = station_id

        # restore station coordinates
        interpolated["longitude"] = station_df["longitude"].iloc[0]
        interpolated["latitude"] = station_df["latitude"].iloc[0]

        interpolated_stations.append(interpolated)

    result = pd.concat(interpolated_stations, ignore_index=True)
    result = result.sort_values(["TimeUTC", "stationId"]).reset_index(drop=True)
    
    result.to_parquet(output_dir, index=False, compression="zstd")
    
    logger.info(f"Interpolated data saved at {output_dir}")
    
    return result
    

def aggregate(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """_summary_

    Args:
        df (pd.DataFrame): _description_

    Returns:
        pd.DataFrame: _description_
    """

    numeric_columns = [ # keep it like this will fix later
        "humidity",
        "pressure_at_sea",
        "temp_dew",
        "temp_dry",
        "cloud_cover",
        "radia_glob",
        "wind_u",
        "wind_v",
    ]

    aggregated = (df.groupby("TimeUTC")[numeric_columns].mean().reset_index())

    # Reconstruct regional wind speed.
    aggregated["wind_speed"] = np.sqrt(aggregated["wind_u"] ** 2 + aggregated["wind_v"] ** 2)

    # Reconstruct regional wind direction.
    aggregated["wind_dir"] = (np.degrees(np.arctan2(-aggregated["wind_u"], -aggregated["wind_v"])) + 360) % 360

    # Direction is undefined when the resultant wind is approximately zero.
    aggregated.loc[aggregated["wind_speed"] < 0.1, "wind_dir"] = np.nan
    
    aggregated.to_parquet(output_dir, index=False, compression="zstd")
    
    logger.info(f"Aggregated data saved at {output_dir}")


def prepare_dmi(folder_path: Path, year: int | str) -> None:

    logger.info(f"Preparing DMI weather data from {year}.")

    year = str(year)
    folder_path = Path(folder_path) / year

    output_dir = settings.processed_weather_data_dir / year
    output_dir.mkdir(parents=True, exist_ok=True)

    master = output_dir / "dmi_dk1_master.parquet"
    master_tmp = master.with_suffix(".tmp")

    logger.info("Loading DK1 stations.")

    dk1_stations = pl.read_parquet(settings.processed_weather_data_dir / "dk1_stations.parquet")

    station_ids = dk1_stations["stationId"].to_list()

    raw_files = sorted(folder_path.rglob("*.txt"))

    if not raw_files:
        logger.warning("No DMI raw files found.")
        return

    logger.info(f"Found {len(raw_files)} NDJSON files.")

    lf = pl.concat([pl.scan_ndjson(file, schema=DMI_SCHEMA) for file in raw_files],how="vertical")

    weather = (
        transform(lf, station_ids)
        .sort("created")
        .collect(engine="streaming")
        .pivot(
            on="parameterId",
            index=["TimeUTC", "stationId", "longitude", "latitude"],
            values="value",
            aggregate_function="last"
        )
        .sort(["TimeUTC", "stationId"])
    )

    logger.info("Saving DK1 master dataset.")

    weather.write_parquet(
        master_tmp,
        compression="lz4"
    )

    master_tmp.replace(master)

    logger.info(f"Saved master dataset: {master}")

    # Continue with interpolation.
    logger.info("Starting data interpolation.")

    weather = weather.to_pandas()

    rad = np.deg2rad(weather["wind_dir"])
    weather["wind_u"] = -weather["wind_speed"] * np.sin(rad)
    weather["wind_v"] = -weather["wind_speed"] * np.cos(rad)

    weather = interpolate(
        df=weather,
        interpolation_rules=DMI_INTERPOLATION,
        output_dir=output_dir / "dmi_dk1_interpolated.parquet"
    )

    aggregate(
        weather,
        output_dir=output_dir / "dmi_dk1_aggregated.parquet"
    )