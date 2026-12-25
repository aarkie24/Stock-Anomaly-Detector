# Stock Anomaly Detector

Two exploratory notebooks flag unusual stock observations. **Start with the Isolation Forest notebook** to run an example using the included data. The LSTM experiment requires a missing source dataset and has evaluation leakage.

| Notebook | What it does | Reproduction status |
| --- | --- | --- |
| [Isolation Forest](stock_Anomoly_Detector.ipynb) | Standardizes nine engineered features, scores rows with Isolation Forest and plots flagged observations against price and returns. | Runs with [dataset raw+feature.csv](dataset%20raw%2Bfeature.csv). |
| [LSTM and SHAP](LSTM%2BSHAP.ipynb) | Predicts the next closing price from 30 observations, flags large absolute errors and uses Gradient SHAP to inspect forecast inputs. | Saved outputs are available for inspection. The original input CSV is missing. |

## Run the included example

```bash
git clone https://github.com/aarkie24/Stock-Anomaly-Detector.git
cd Stock-Anomaly-Detector
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. From the repository root, run

```bash
python -m pip install jupyterlab pandas numpy matplotlib scikit-learn
python -m jupyterlab
```

Open `stock_Anomoly_Detector.ipynb` and run the cells in order. Rows marked `-1` are candidate anomalies. The model scores the same rows it fits, with `contamination=0.05` determining the cutoff. The flagged fraction cannot measure detection accuracy. The notebook cleans missing entries after fitting, so its current cell order assumes numeric, complete input.

## LSTM experiment and missing data

The first cells read `big_league_sequence_dataset.csv`. They expect timestamped OHLCV data grouped by ticker, with engineered return, volatility, momentum, spread and volume features. The notebook also imports `ta`, TensorFlow/Keras and SHAP. Running it writes intermediate indicators, a model and `Explainable_Anomalies.csv`.

[master_engineered_stocks_2years.csv](master_engineered_stocks_2years.csv) is another tracked dataset. Its equivalence to the missing input is unverified. The saved [Keras model](multi_stock_lstm.keras) alone cannot reconstruct the training data, ticker-specific scalers or split.

## How to interpret the results

- **Scaling leaks future information.** Each ticker's feature and target scalers learn their ranges from the entire series before the split.
- **The time boundary varies by ticker.** The notebook concatenates ticker-specific windows and takes the last 20% without shuffling. This can put whole tickers on one side of the split and mix overlapping dates across the two sets.
- **The test data guides training and detection.** Early stopping and learning-rate scheduling use test loss. The anomaly threshold also comes from the test residuals, using their mean plus two standard deviations.
- **SHAP explains the forecast.** A feature attribution describes model behavior. It cannot establish the market cause of an unusual observation.

Treat the saved MAE, RMSE and anomaly plots as exploratory outputs. A future evaluation would need a documented source dataset, chronological training, validation and test periods, training-only scalers, and a threshold fixed on validation data before scoring the held-out period.
