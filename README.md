# Forex Currency Prediction
Original assignment: https://github.com/furkhan67/forex-currency-predictor

## Run
1. The supplied dataset is already included. Its content is CSV despite the .xls extension.
2. Use Python 3.13. `python -m venv .venv`, activate it, then `python -m pip install -r requirements.txt`.
3. Open `analysis.ipynb` with Jupyter and Run All, or run `python train.py` to train without plots.
4. `streamlit run app.py`; open http://localhost:8501.
5. With Docker running, execute `docker build -t forex-predictor .` and `docker run --rm -p 8501:8501 forex-predictor`.

## Method
Separate models per numeric positive series, chronological last 60 observations holdout, recursive multi-step evaluation without observing holdout values. Lowest holdout RMSE selects winner; refit on all available data. Holdout scores are model-selection scores, not independent final validation. Forward filling uses only earlier observations; inspect series names and units before interpreting. Future dates are weekdays, not exchange-specific holidays. Predictions start after the dataset's last date, not today's date. Naive baseline, ARIMA(1,1,1), random forest and XGBoost. No live data.

## Status
Real-data training completed: 5,217 rows, 22 currency series, 88 successful evaluations, 22 saved winners. All saved models were loaded and tested for 30-weekday forecasts. Winners: Random Forest 11, XGBoost 6, Naive 4, ARIMA 1. Dataset ends 2019-12-31. The notebook itself has not been executed end-to-end; its training functions and equivalent plotting operations were executed. Docker and Streamlit have not been runtime-tested here. Only load trusted model files.
