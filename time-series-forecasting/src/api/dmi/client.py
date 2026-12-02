import logging
from pathlib import Path
from zipfile import ZipFile

import requests

from config.settings import get_settings
from src.config.logger_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


class DMIClient:
    """
    Client for downloading meteorological data from DMI.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.timeout = self.settings.request_timeout
        self.session = requests.Session()

    def _download_year(self, year: int, zip_path: Path) -> None:
        """
        Download the ZIP file for a given year.
        """

        url = f"{self.settings.dmi_base_url}/{year}/{year}.zip"

        logger.info(f"Starting download of meteorological data for {year}")

        # Request data
        with self.session.get(url,
                              stream=True,
                              timeout=self.timeout) as response:

            response.raise_for_status() # Raise an error if the server returns an unsuccessful status code.

            with zip_path.open("wb") as file: # Open the ZIP file in binary write mode.

                # Download the response in chunks to avoid loading everything into memory.
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    
                    if chunk: # If not empty, save
                        file.write(chunk)

        logger.info(f"Download completed: {zip_path}")

    def _unzip(self, zip_path: Path, year_dir: Path) -> None:
        """
        Extract the ZIP file and rename the extracted files.
        """

        with ZipFile(zip_path, "r") as archive:

            logger.info(f"Extracting {zip_path.name}")
            archive.extractall(year_dir)

        logger.info(f"Extraction completed for {zip_path.name}.")

    def download(self, year: int) -> Path:
        """
        Download and extract annual meteorological observations.
        """

        year_dir = self.settings.raw_weather_data_dir / str(year)
        year_dir.mkdir(parents=True, exist_ok=True)

        zip_path = year_dir / f"{year}.zip"

        try:
            self._download_year(year, zip_path)
            self._unzip(zip_path, year_dir)

            zip_path.unlink()

            logger.info(f"Meteorological data for {year} downloaded successfully.")


        except Exception:

            if zip_path.exists():
                zip_path.unlink()
            raise

    def close(self) -> None:
        """
        Close the HTTP session.
        """
        self.session.close()

client = DMIClient()
