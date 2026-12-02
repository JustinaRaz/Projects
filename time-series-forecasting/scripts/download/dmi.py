import argparse

from src.api.dmi.client import client as dmi_client


def main():
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--year",
        type=int,
        required=True,
    )
    
    args = parser.parse_args()
    
    dmi_client.download(args.year)

if __name__ == "__main__":
    main()