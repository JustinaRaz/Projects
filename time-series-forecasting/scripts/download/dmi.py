from src.api.dmi.client import client as dmi_client


def main():
    dmi_client.download(year = 2026)

if __name__ == "__main__":
    main()