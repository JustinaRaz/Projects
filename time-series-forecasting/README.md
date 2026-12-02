# Multivariate time-series forecasting project

Data

[DMI parameters](https://www.dmi.dk/friedata/dokumentation/meteorological-observations-data?)



Stage 1 — Understand electricity prices

Use your existing DayAheadPrices data.
- Plot prices over time.
- Investigate daily, weekly and seasonal patterns.
- Identify negative and extreme prices.
- Analyse autocorrelation.
- Compare DK1 and DK2 eventually.
Deliverable: An exploratory data analysis notebook.



Stage 2 — Add weather data
- Create a separate weather API client.
- Retrieve temperature, wind and solar radiation.
- Save raw data to Parquet.
- Explore relationships between weather and prices.
- Investigate different weather locations in Denmark.
Deliverable: A weather dataset and analysis notebook.



Stage 3 — Add electricity production and consumption
- Retrieve wind and solar production.
- Retrieve electricity consumption.
- Explore correlations and relationships.
- Investigate the effect of renewable production on prices.
Deliverable: A combined electricity-market dataset.



Stage 4 — Feature engineering
- Combine all datasets.
- Create lagged price features.
- Create calendar features.
- Create rolling statistics.
- Handle missing values and timestamp alignment.
Deliverable: A modelling-ready dataset.



Stage 5 — Forecasting
- Establish baseline models.
- Experiment with regression.
- Implement Random Forest and XGBoost.
- Compare performance.
- Analyse prediction errors.
Deliverable: A model comparison and forecasting evaluation.



Stage 6 — Make it reproducible
- Automate data collection.
- Store model results.
- Save trained models.
- Create a dashboard using Streamlit.
- Visualise actual versus predicted prices.

```
time-series-forecasting/
│
├── .github/
│   └── workflows/
│       ├── tests.yml
│       └── lint.yml
│
├── config/
│   ├── datasets/
│   │   ├── electricity.yaml
│   │   └── weather.yaml
│   │
│   ├── logging.yaml
│   └── project.yaml
│
├── db/
│   ├── raw/
│   │   ├── eds/
│   │   │   ├── day_ahead_prices/
│   │   │   ├── co2_emissions/
│   │   │   ├── wind_power/
│   │   │   └── solar_power/
│   │   │
│   │   └── dmi/
│   │       ├── observations/
│   │       ├── forecasts/
│   │       └── historical/
│   │
│   ├── interim/
│   │   ├── electricity/
│   │   ├── weather/
│   │   └── combined/
│   │
│   ├── processed/
│   │   ├── electricity/
│   │   │   ├── day_ahead_prices/
│   │   │   ├── co2_emissions/
│   │   │   └── production/
│   │   │
│   │   ├── weather/
│   │   │   ├── observations/
│   │   │   └── forecasts/
│   │   │
│   │   └── combined/
│   │
│   └── features/
│       ├── electricity_prices/
│       └── forecasting/
│
├── docs/
│   ├── architecture.md
│   ├── data_sources.md
│   ├── data_dictionary.md
│   ├── data_pipeline.md
│   ├── database.md
│   ├── forecasting.md
│   └── development.md
│
├── notebooks/
│   ├── exploration/
│   │   ├── electricity/
│   │   └── weather/
│   │
│   ├── processing/
│   │   ├── electricity/
│   │   └── weather/
│   │
│   └── forecasting/
│       ├── baselines/
│       └── experiments/
│
├── scripts/
│   ├── download/
│   │   ├── download_electricity.py
│   │   └── download_weather.py
│   │
│   ├── processing/
│   │   ├── process_electricity.py
│   │   └── process_weather.py
│   │
│   ├── database/
│   │   ├── initialize_database.py
│   │   └── update_database.py
│   │
│   └── maintenance/
│       ├── validate_datasets.py
│       └── inspect_data.py
│
├── src/
│   └── time_series_forecasting/
│       ├── __init__.py
│       │
│       ├── api/
│       │   ├── __init__.py
│       │   ├── base_client.py
│       │   │
│       │   ├── eds/
│       │   │   ├── __init__.py
│       │   │   ├── client.py
│       │   │   ├── endpoints.py
│       │   │   └── requests.py
│       │   │
│       │   └── dmi/
│       │       ├── __init__.py
│       │       ├── client.py
│       │       ├── endpoints.py
│       │       └── requests.py
│       │
│       ├── config/
│       │   ├── __init__.py
│       │   ├── settings.py
│       │   ├── paths.py
│       │   └── loader.py
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   │
│       │   ├── api/
│       │   │   ├── __init__.py
│       │   │   ├── eds.py
│       │   │   └── dmi.py
│       │   │
│       │   ├── datasets/
│       │   │   ├── __init__.py
│       │   │   ├── electricity.py
│       │   │   └── weather.py
│       │   │
│       │   ├── database/
│       │   │   ├── __init__.py
│       │   │   └── schemas.py
│       │   │
│       │   └── common.py
│       │
│       ├── pipelines/
│       │   ├── __init__.py
│       │   │
│       │   ├── ingestion/
│       │   │   ├── __init__.py
│       │   │   ├── electricity.py
│       │   │   └── weather.py
│       │   │
│       │   ├── preprocessing/
│       │   │   ├── __init__.py
│       │   │   ├── electricity.py
│       │   │   └── weather.py
│       │   │
│       │   └── forecasting/
│       │       ├── __init__.py
│       │       ├── day_ahead_prices.py
│       │       └── electricity_demand.py
│       │
│       ├── processing/
│       │   ├── __init__.py
│       │   ├── cleaning.py
│       │   ├── validation.py
│       │   ├── transformations.py
│       │   ├── aggregation.py
│       │   │
│       │   └── datasets/
│       │       ├── __init__.py
│       │       ├── electricity.py
│       │       ├── weather.py
│       │       └── forecasts.py
│       │
│       ├── storage/
│       │   ├── __init__.py
│       │   ├── file_manager.py
│       │   ├── parquet.py
│       │   ├── database.py
│       │   ├── paths.py
│       │   │
│       │   └── repositories/
│       │       ├── __init__.py
│       │       ├── electricity.py
│       │       └── weather.py
│       │
│       ├── services/
│       │   ├── __init__.py
│       │   ├── dataset_service.py
│       │   ├── database_service.py
│       │   └── reporting_service.py
│       │
│       ├── forecasting/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── evaluation.py
│       │   ├── metrics.py
│       │   │
│       │   ├── models/
│       │   │   ├── __init__.py
│       │   │   ├── naive.py
│       │   │   ├── seasonal_naive.py
│       │   │   └── statistical.py
│       │   │
│       │   └── features/
│       │       ├── __init__.py
│       │       ├── calendar.py
│       │       └── lag_features.py
│       │
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── logging.py
│       │   ├── datetime.py
│       │   └── exceptions.py
│       │
│       ├── cli.py
│       └── main.py
│
├── tests/
│   ├── conftest.py
│   │
│   ├── unit/
│   │   ├── api/
│   │   ├── processing/
│   │   ├── storage/
│   │   └── forecasting/
│   │
│   ├── integration/
│   │   ├── test_api_clients.py
│   │   ├── test_database.py
│   │   └── test_storage.py
│   │
│   └── pipelines/
│       ├── test_ingestion.py
│       └── test_preprocessing.py
│
├── .env
├── .env.example
├── .gitignore
├── .python-version
├── justfile
├── pyproject.toml
├── README.md
└── uv.lock
```