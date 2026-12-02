import argparse

from src.api.eds.client import client as eds_client


def main():
    
    parser = argparse.ArgumentParser()
        
    parser.add_argument(
        "--year",
        type=int,
        required=True,
    )
    
    args = parser.parse_args()
        
    eds_client.download(args.year)

if __name__ == "__main__":
    main()