import pandera.pandas as pa
import polars as pl
from pydantic import BaseModel


class EnergyDataSettings(BaseModel):
    production: str = "ElectricityProdex5MinRealtime"
    co2: str = "CO2Emis"
    forecasts: str = "Forecasts_5Min"
    day_ahead: str = "DayAheadPrices"
    settlement: str = "ProductionConsumptionSettlement"


class DataSettings(BaseModel):
    eds: EnergyDataSettings = EnergyDataSettings()
    
# EDS Data schemas:
    
DAY_AHEAD_SCHEMA = pa.DataFrameSchema(
    {
        "TimeUTC": pa.Column(str),
        "TimeDK": pa.Column(str),
        "PriceArea": pa.Column(str),
        "DayAheadPriceEUR": pa.Column(float),
        "DayAheadPriceDKK": pa.Column(float),
    }
)


CO2_SCHEMA = pa.DataFrameSchema(
    {
        "Minutes5UTC": pa.Column(str),
        "Minutes5DK": pa.Column(str),
        "PriceArea": pa.Column(str),
        "CO2Emission": pa.Column(float),
    }
)


FORECAST_SCHEMA = pa.DataFrameSchema(
    {
        "Minutes5UTC": pa.Column(str),
        "Minutes5DK": pa.Column(str),
        "PriceArea": pa.Column(str),
        "ForecastType": pa.Column(str),
        "ForecastDayAhead": pa.Column(float, nullable=True),
        "Forecast5Hour": pa.Column(float, nullable=True),
        "Forecast1Hour": pa.Column(float, nullable=True),
        "ForecastCurrent": pa.Column(float, nullable=True),
        "TimestampUTC": pa.Column(str),
        "TimestampDK": pa.Column(str),
    }
)


SETTLEMENT_SCHEMA = pa.DataFrameSchema(
    {
        "HourUTC": pa.Column(str),
        "HourDK": pa.Column(str),
        "PriceArea": pa.Column(str),
        "CentralPowerMWh": pa.Column(float),
        "LocalPowerMWh": pa.Column(float),
        "CommercialPowerMWh": pa.Column(float),
        "LocalPowerSelfConMWh": pa.Column(float, nullable=True),
        "OffshoreWindLt100MW_MWh": pa.Column(float),
        "OffshoreWindGe100MW_MWh": pa.Column(float),
        "OnshoreWindLt50kW_MWh": pa.Column(float),
        "OnshoreWindGe50kW_MWh": pa.Column(float),
        "HydroPowerMWh": pa.Column(float),
        "SolarPowerLt10kW_MWh": pa.Column(float),
        "SolarPowerGe10Lt40kW_MWh": pa.Column(float),
        "SolarPowerGe40kW_MWh": pa.Column(float),
        "SolarPowerSelfConMWh": pa.Column(float),
        "UnknownProdMWh": pa.Column(float),
        "ExchangeNO_MWh": pa.Column(float),
        "ExchangeSE_MWh": pa.Column(float),
        "ExchangeGE_MWh": pa.Column(float),
        "ExchangeNL_MWh": pa.Column(float),
        "ExchangeGB_MWh": pa.Column(float),
        "ExchangeGreatBelt_MWh": pa.Column(float),
        "GrossConsumptionMWh": pa.Column(float),
        "GridLossTransmissionMWh": pa.Column(float),
        "GridLossInterconnectorsMWh": pa.Column(float),
        "GridLossDistributionMWh": pa.Column(float),
        "PowerToHeatMWh": pa.Column(float),
    }
)

# Weather data - DMI - schemas

DMI_SCHEMA = {
    "properties": pl.Struct({
        "observed": pl.String,
        "stationId": pl.String,
        "parameterId": pl.String,
        "value": pl.Float64,
        "created": pl.String,
    }),
    "geometry": pl.Struct({"coordinates": pl.List(pl.Float64)}),
}

DMI_PARAMETERS = [
    "wind_speed",
    "wind_dir",
    "temp_dry",
    "radia_glob", 
    "cloud_cover",
    "temp_dew",
    "humidity",
    "pressure_at_sea",
]

DMI_INTERPOLATION = {
    "humidity": "linear",
    "pressure_at_sea": "linear",
    "temp_dew": "linear",
    "temp_dry": "linear",
    "wind_dir": "circular",
    "wind_speed": "linear",
    "cloud_cover": "linear",
    "radia_glob": "radiation",
    "wind_u": "linear",
    "wind_v": "linear",
}