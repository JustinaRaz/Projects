from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from src.models.data import DataSettings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API endpoints
    dmi_base_url: str = "https://opendataapi.dmi.dk/v2/metObs/bulk"
    energy_data_base_url: str = "https://api.energidataservice.dk/dataset"
    
    # Energy Data Service datasets
    data: DataSettings = DataSettings()

    # Request configuration
    request_timeout: int = 120
    
    # Base directories
    data_dir: Path = PROJECT_ROOT / "db"
    config_dir: Path = PROJECT_ROOT / "config"
    ntb_dir: Path = PROJECT_ROOT / "notebooks"
    scripts_dir: Path = PROJECT_ROOT / "scripts"
    src_dir: Path = PROJECT_ROOT / "src"
    tests_dir: Path = PROJECT_ROOT / "tests"
    
    # Data directories
    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"
    
    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"
    
    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"
    
    @property
    def raw_energy_data_dir(self) -> Path:
        return self.raw_data_dir / "eds"

    @property
    def raw_weather_data_dir(self) -> Path:
        return self.raw_data_dir / "dmi"
    
    @property
    def polygon_data(self) -> Path:
        return self.raw_data_dir / "polygons" / "gadm41_DNK.gpkg"
    
    @property
    def processed_energy_data_dir(self) -> Path:
        return self.processed_data_dir / "eds"

    @property
    def processed_weather_data_dir(self) -> Path:
        return self.processed_data_dir / "dmi"
    
    # Configuration of logging
    @property
    def logging_config_path(self) -> Path:
        return self.config_dir / "logger.yaml"

    def initialize_directories(self) -> None:
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_energy_data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_weather_data_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
