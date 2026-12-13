# Design notes

The solution separates synthetic data generation and validation (`data.py`), modelling and silhouette plotting (`model.py`), and command-line orchestration (`cli.py`). The scaler is fit to the supplied feature matrix and the same transformed matrix is used for candidate K-Means models. `config.json` holds run settings outside source code. The default demo is deterministic through a fixed random seed. Outputs are generated locally and can be excluded from source control if they contain sensitive data.
