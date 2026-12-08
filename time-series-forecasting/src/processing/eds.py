import logging
from pathlib import Path

import pandas as pd
from pandera.errors import SchemaError

from config.settings import get_settings
from src.config.logger_config import setup_logging
from src.models.data import (
    CO2_SCHEMA,
    DAY_AHEAD_SCHEMA,
    ELSPOT_SCHEMA,
    FORECAST_SCHEMA,
    SETTLEMENT_SCHEMA,
)

setup_logging()
logger = logging.getLogger(__name__)
settings = get_settings()


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes column names for data merging.
    """
    
    df = df.rename(columns={
        "HourUTC": "TimeUTC",
        "HourDK": "TimeDK",
        "Minutes5UTC": "TimeUTC",
        "Minutes5DK": "TimeDK",
        "SpotPriceEUR": "DayAheadPriceEUR",
        "SpotPriceDKK": "DayAheadPriceDKK",
    })
    
    return df

def transform_elspot(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unnecessary columns and standardise column names."""
    
    try:
        df = ELSPOT_SCHEMA.validate(df)
        logger.info("Elspotprices dataset validated.")

        df = rename_columns(df)
        
        return df
    
    except SchemaError as e:
        logger.error(f"Schema validation for Elspotprices failed: {e}")
        raise

def transform_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """Transforms forecasts of solar and wind data for future merging.

    Args:
        df (pd.DataFrame): Raw forecasts data.

    Returns:
        pd.DataFrame: Clean dataset ready for merging.
    """
    
    try:
        df = FORECAST_SCHEMA.validate(df)
        logger.info("Forecasts_5Min dataset validated.")
        
        df = df.drop(columns=["TimestampUTC", "TimestampDK"])
        
        df = rename_columns(df)
        
        df["ForecastType"] = df["ForecastType"].replace({
                "Offshore Wind": "OffshoreWind",
                "Onshore Wind": "OnshoreWind",
            })
        
        forecast_columns = [
            "ForecastDayAhead",
            "Forecast5Hour",
            "Forecast1Hour",
            "ForecastCurrent",
        ]
        
        df = df.pivot(
            index=["TimeUTC", "TimeDK", "PriceArea"],
            columns="ForecastType",
            values=forecast_columns,
        )
        
        df.columns = [
            f"{forecast_type}_{forecast}"
            for forecast, forecast_type in df.columns
        ]
        
        return df.reset_index()
    
    except SchemaError as e:
        logger.error(f"Schema validation for Forecasts_5Min failed: {e}")
        raise


def transform_settlement(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unnecessary columns and standardise column names."""
    
    try:
        df = SETTLEMENT_SCHEMA.validate(df)
        logger.info("ProductionConsumptionSettlement dataset validated.")

        df = df.drop(columns=["LocalPowerSelfConMWh"])
        df = rename_columns(df)
        
        return df
    
    except SchemaError as e:
        logger.error(f"Schema validation for ProductionConsumptionSettlement failed: {e}")
        raise
    

def validate_day_ahead(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unnecessary columns and standardise column names."""
    
    try:
        df = DAY_AHEAD_SCHEMA.validate(df)
        logger.info("DayAheadPrices dataset validated.")
        
        return df
    
    except SchemaError as e:
        logger.error(f"Schema validation for DayAheadPrices failed: {e}")
        raise
    
    
def transform_co2(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unnecessary columns and standardise column names."""
    
    try:
        df = CO2_SCHEMA.validate(df)
        logger.info("CO2Emis dataset validated.")
        
        df = rename_columns(df)
        
        return df
    
    except SchemaError as e:
        logger.error(f"Schema validation for CO2Emis failed: {e}")
        raise
    
def data_merge(day_ahead: pd.DataFrame,
               co2: pd.DataFrame,
               forecasts: pd.DataFrame,
               settlement: pd.DataFrame,
               year: int|str) -> pd.DataFrame:
    
    merge_columns = ["TimeUTC", "TimeDK", "PriceArea"]
    
    master_df = (day_ahead
                 .merge(co2, on=merge_columns, how="left")
                 .merge(forecasts, on=merge_columns, how="left")
                 .merge(settlement, on=merge_columns, how="left")
    )
    
    output_dir = settings.processed_energy_data_dir / str(year)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"EDS data merged and saved at: {output_dir}")
    
    master_df.to_parquet(output_dir / "eds_master.parquet", index=False)
    
    
def prepare_eds(folder_path: Path, year: int|str) -> None:
    
    folder_path = Path(folder_path) / str(year)
    
    
    day_ahead_df = pd.read_parquet(settings.raw_energy_data_dir / str(year) / 
                                f"{settings.data.eds.day_ahead}.parquet")
    co2_df = pd.read_parquet(settings.raw_energy_data_dir / str(year) / 
                                f"{settings.data.eds.co2}.parquet")
    forecast_df = pd.read_parquet(settings.raw_energy_data_dir / str(year) / 
                                f"{settings.data.eds.forecasts}.parquet")
    settlement_df = pd.read_parquet(settings.raw_energy_data_dir / str(year) / 
                                f"{settings.data.eds.settlement}.parquet")
    

    day_ahead_df = validate_day_ahead(day_ahead_df)
    co2_df = transform_co2(co2_df)
    forecast_df = transform_forecasts(forecast_df)
    settlement_df = transform_settlement(settlement_df)
    
    data_merge(day_ahead_df, co2_df, forecast_df, settlement_df, year)
    