import argparse

from config.settings import get_settings
from src.processing.eds import prepare_eds


def main():
    
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--year",
        type=int,
        required=True,
    )
    
    args = parser.parse_args()
    
    settings = get_settings()
    
    prepare_eds(settings.raw_energy_data_dir, args.year)

if __name__ == "__main__":
    main()