import argparse

from config.settings import get_settings
from src.processing.dmi import prepare_dmi


def main():
    
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--year",
        type=int,
        required=True,
    )
    
    args = parser.parse_args()
    
    settings = get_settings()
    
    prepare_dmi(settings.raw_weather_data_dir, args.year)

if __name__ == "__main__":
    main()