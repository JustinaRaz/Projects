# Multivariate time-series forecasting project

<p align="center">
  <img src="notebooks/images/maps/dk1.png" width="600">
</p>

The project utilizes relevant data from the following regions of Denmark: Midtjylland, Nordjylland, Syddanmark.

## Data sources

| Source | Provider | Data | Resolution
|---|---|---|---|
| [Energi Data Service](https://www.energidataservice.dk/) | Energinet | Electricity prices, production, consumption and CO2 | 15 min–hourly |
| DMI Open Data | Danish Meteorological Institute | Weather observations, more on parameters: [DMI parameters](https://www.dmi.dk/friedata/dokumentation/meteorological-observations-data?) | 10 min–hourly |
| [GADM Data](https://gadm.org/download_country.html) | GADM | Administrative areas of all countries |  |

Energi Data Service offers `Day-Ahead Prices` dataset with electricity prices every 15 minutes. However, electricity price data before *2025-09-30* is in `Elspot Prices` dataset, with a resolution of 1 hour. As such, the latter data is used to retrieve electricity prices for previous years.

## Forecasting models

| Model | Library | Description | Status |
|---|---|---|---|
| Naive forecast | Custom | Baseline using previous observations | Planned |
| Seasonal naive | Custom | Uses prices from the previous day/week | Planned |
| Linear Regression | scikit-learn | Linear relationship between explanatory variables and prices | Planned |
| Random Forest | scikit-learn | Tree-based ensemble regression | Planned |
| XGBoost | XGBoost | Gradient boosting for tabular data | Planned |


