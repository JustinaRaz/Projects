from pydantic import BaseModel


class EnergyDataSettings(BaseModel):
    production: str = "ElectricityProdex5MinRealtime"
    co2: str = "CO2Emis"
    forecasts: str = "Forecasts_5Min"
    day_ahead: str = "DayAheadPrices"
    settlement: str = "ProductionConsumptionSettlement"


class DataSettings(BaseModel):
    eds: EnergyDataSettings = EnergyDataSettings()