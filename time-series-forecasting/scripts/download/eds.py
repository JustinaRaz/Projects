from src.api.eds.client import client as eds_client


def main():
    eds_client.download(year = 2026)

if __name__ == "__main__":
    main()