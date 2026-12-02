## Notebooks

The `notebooks/` directory contains Jupyter notebooks used for exploratory analysis, testing and experimentation during development.

Notebooks provide an interactive environment for:
- Testing API requests and data retrieval.
- Exploring and inspecting raw datasets.
- Developing and testing data cleaning and transformation logic.
- Experimenting with different approaches before implementing them in the main application.
- Visualising data and evaluating results.

Once functionality has been tested and refined, reusable code is moved into the appropriate modules under `src/` and `scripts/`.

**The notebooks are intended for development and experimentation, while `src/` contains the reusable and structured application code. Check `justfile` for commands on how to run the scripts.**