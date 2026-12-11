from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor
from forecast import ROOT, LAGS, features, forecast

def read_raw(path):
    try:
        return pd.read_excel(path)
    except ValueError:
        return pd.read_csv(path)

def load_data(path):
    raw = read_raw(path)
    date_col = next((c for c in raw if 'date' in str(c).lower() or 'time' in str(c).lower()), raw.columns[0])
    dates = pd.to_datetime(raw[date_col], format='%d-%m-%Y', errors='coerce')
    data = raw.drop(columns=date_col).loc[:, lambda d: ~d.columns.str.startswith("Unnamed")].apply(pd.to_numeric, errors='coerce')
    data.index = dates
    data = data.loc[data.index.notna()].sort_index()
    data = data.groupby(level=0).last()
    data = data.loc[:, data.notna().sum() >= 100]
    data = data.where(data > 0).ffill()
    return data

def fit(kind, series):
    a = series.to_numpy(dtype=float)
    model = None
    if kind == 'ARIMA':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = ARIMA(a, order=(1,1,1)).fit(method_kwargs={"maxiter": 25})
    elif kind != 'Naive':
        X = np.array([features(a[:i]) for i in range(LAGS,len(a))]); y = a[LAGS:]
        model = RandomForestRegressor(n_estimators=30, min_samples_leaf=3, random_state=42, n_jobs=2) if kind == 'Random Forest' else XGBRegressor(n_estimators=60,max_depth=3,learning_rate=.05,objective='reg:squarederror',n_jobs=2,random_state=42)
        model.fit(X,y)
    return dict(kind=kind,model=model,history=a.tolist(),last_date=str(series.index[-1]))

def run(data, holdout=60):
    for folder in ('models','results'): (ROOT/folder).mkdir(exist_ok=True)
    metrics=[]; winners=[]; predictions=[]
    for i, currency in enumerate(data.columns):
        s=data[currency].dropna()
        print(currency, flush=True)
        if len(s)<holdout+LAGS+20: continue
        train,test=s.iloc[:-holdout],s.iloc[-holdout:]
        scores=[]
        for kind in ['Naive','ARIMA','Random Forest','XGBoost']:
            try:
                b=fit(kind,train); pred=forecast(b,len(test)).Forecast.to_numpy()
                mae=mean_absolute_error(test,pred); rmse=np.sqrt(mean_squared_error(test,pred)); mape=np.mean(np.abs((test.to_numpy()-pred)/test.to_numpy()))*100
                row=dict(currency=currency,model=kind,MAE=mae,RMSE=rmse,MAPE=mape,status='ok'); metrics.append(row); scores.append((rmse,kind,pred))
            except Exception as e:
                metrics.append(dict(currency=currency,model=kind,status=str(e)))
        for rmse,kind,pred in sorted(scores,key=lambda x:x[0]):
            try: final=fit(kind,s); break
            except Exception: continue
        else: continue
        filename=f'{i:02d}_{re.sub(r"[^a-zA-Z0-9]+","_",str(currency))[:60]}_model.pkl'
        joblib.dump(final,ROOT/'models'/filename)
        winners.append(dict(currency=currency,model=kind,RMSE=rmse,filename=filename,last_date=s.index[-1]))
        predictions.append(pd.DataFrame(dict(currency=currency,Date=test.index,Actual=test.to_numpy(),Forecast=pred)))
    if not winners: raise ValueError('No eligible currency series found. Check input file.')
    m=pd.DataFrame(metrics); w=pd.DataFrame(winners); p=pd.concat(predictions,ignore_index=True)
    m.to_csv(ROOT/'results'/'metrics.csv',index=False); w.to_csv(ROOT/'results'/'best_models.csv',index=False); p.to_csv(ROOT/'results'/'test_predictions.csv',index=False)
    return m,w,p

if __name__=='__main__':
    run(load_data(ROOT/'data'/'Foreign_Exchange_Rates.xls'))
