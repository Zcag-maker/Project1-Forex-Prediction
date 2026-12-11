from pathlib import Path
import numpy as np
import pandas as pd
import joblib
ROOT = Path(__file__).resolve().parent
LAGS = 10

def features(history):
    a = np.asarray(history, dtype=float)
    return np.r_[a[-LAGS:][::-1], a[-5:].mean(), a[-10:].mean()]

def forecast(bundle, days):
    history = list(bundle['history'])
    kind = bundle['kind']
    if kind == 'ARIMA':
        values = np.asarray(bundle['model'].forecast(steps=days))
    elif kind == 'Naive':
        values = np.repeat(history[-1], days)
    else:
        values = []
        for _ in range(days):
            value = float(bundle['model'].predict(features(history).reshape(1,-1))[0])
            values.append(value)
            history.append(value)
    dates = pd.bdate_range(pd.Timestamp(bundle['last_date']) + pd.offsets.BDay(), periods=days)
    return pd.DataFrame({'Date':dates, 'Forecast':values})

def make_forecast(currency, days):
    manifest = pd.read_csv(ROOT/'results'/'best_models.csv')
    row = manifest.loc[manifest.currency == currency].iloc[0]
    return forecast(joblib.load(ROOT/'models'/row.filename), days)
