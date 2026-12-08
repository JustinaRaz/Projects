import argparse
import logging

import polars as pl

from config.settings import get_settings
from src.config.logger_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def main():
    
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--year",
        type=int,
        required=True,
    )
    
    args = parser.parse_args()
    
    settings = get_settings()
    
    eds = pl.read_parquet(settings.processed_energy_data_dir / str(args.year) / "eds_master.parquet")
    eds = eds.with_columns(pl.col("TimeUTC").str.to_datetime(time_zone="UTC"))
    
    dmi = pl.read_parquet(settings.processed_weather_data_dir / str(args.year) / "dmi_dk1_aggregated.parquet")
    
    master_df = (eds.join(dmi, on="TimeUTC", how="left").sort("TimeUTC"))
    
    output_dir = settings.processed_data_dir / "master"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    master_df.write_parquet(output_dir / f"master_{args.year}.parquet")
    
    logger.info(f"Master data for year {args.year} was saved to {output_dir}")

if __name__ == "__main__":
    main()