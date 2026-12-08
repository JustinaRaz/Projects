import json
import logging
from datetime import date

import pandas as pd
import requests

from config.settings import get_settings
from src.api.eds.requests import EnergyDataRequest
from src.config.logger_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

class EnergyDataClient:
    """
    Energi Data Service Client to download energy-related data.
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    def _download_dataset(self,
                          dataset: str,
                          request: EnergyDataRequest) -> pd.DataFrame:
        
        """Download a dataset and save it as a Parquet file."""

        url = f"{self.settings.energy_data_base_url}/{dataset}"
        
        params = {
            "start": request.start.isoformat(),
            "end": (request.end.isoformat() if isinstance(request.end, date)
                    else request.end),
            "filter": json.dumps({"PriceArea": request.price_areas}),
            "limit": 0
            }
        
        try:
            response = requests.get(
                url,
                params=params,
                timeout=self.settings.request_timeout,
            )

            response.raise_for_status()

        except requests.exceptions.HTTPError as error:
            logger.error(f"HTTP error downloading {dataset}: {error}")

            if response.status_code == 429:
                logger.warning(f"Rate limit response: {response.text}")

            raise

        records = response.json()["records"]
        df = pd.DataFrame(records)
        
        year_dir = self.settings.raw_energy_data_dir / str(request.start.year)
        year_dir.mkdir(parents=True, exist_ok=True)

        file_path = year_dir / f"{dataset}.parquet"

        df.to_parquet(file_path, index=False)

        logger.info(f"{dataset} dataset saved to {file_path}.")

        return df
    
    def download_settlement(self,
                            request: EnergyDataRequest) -> pd.DataFrame:
        
        """Download electricity production and consumption settlement data."""

        data = self._download_dataset(
                        dataset=self.settings.data.eds.settlement,
                        request = request
                    )
        
        return data
        

    def download_day_ahead_prices(self,
                                  request: EnergyDataRequest) -> pd.DataFrame:
        
        """Download day-ahead electricity prices."""

        data = self._download_dataset(
                                dataset=self.settings.data.eds.day_ahead,
                                request = request
                            )
                
        return data
    
    def download_elspot(self,
                        request: EnergyDataRequest) -> pd.DataFrame:
            
        """Download elspot electricity prices."""
    
        data = self._download_dataset(
                                dataset=self.settings.data.eds.elspot,
                                request = request
                            )
                    
        return data

    def download_production(self,
                            request: EnergyDataRequest) -> pd.DataFrame:
        """
        Download electricity production and exchange data.
        Contains electricity production in Denmark, updated at 5-minute intervals.
        
        Explains how much electricity and from which sources are generated.
        """

        data = self._download_dataset(
                                dataset=self.settings.data.eds.production,
                                request = request
                            )
                
        return data

    def download_co2_emissions(self,
                               request: EnergyDataRequest) -> pd.DataFrame:
        """
        Download electricity CO2 emissions.
        It helps to understand the carbon intensity of the electricity being generated.
        
        Higher values might indicate that a larger share of electricity is being generated using fossil fuels.
        
        High values - more fossil-fuel production. Low values - larger contribution from renewable energy.
        """

        data = self._download_dataset(
                                dataset=self.settings.data.eds.co2,
                                request = request
                            )
                
        return data

    def download_forecasts(self,
                           request: EnergyDataRequest) -> pd.DataFrame:
        """
        Download wind and solar production forecasts.
        
        Electricity production for these two sources. Every 5 min. Gives information on what is
        expected to be produced.
        """
        
        data = self._download_dataset(
                                dataset=self.settings.data.eds.forecasts,
                                request = request
                            )
                
        return data

    def download(self,
                     year: int,
                     price_areas: list[str] | None = None) -> dict[str, pd.DataFrame]:
        
        """Download Energi Data Service datasets for a given year."""

        if price_areas is None:
            price_areas = ["DK1"]

        request = EnergyDataRequest(
            start=date(year, 1, 1),
            end=date(year + 1, 1, 1),
            price_areas=price_areas,
        )

        self.download_settlement(request)
        if year < 2025:
            self.download_elspot(request)

        elif year == 2025:
            self.download_elspot(request)
            self.download_day_ahead_prices(request)

        else:
            self.download_day_ahead_prices(request)
        self.download_production(request)
        self.download_co2_emissions(request)
        self.download_forecasts(request)

        logger.info("The download of Energi Data Service datasets completed.")

        
client = EnergyDataClient()