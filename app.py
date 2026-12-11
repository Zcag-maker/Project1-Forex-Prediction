import pandas as pd
import streamlit as st
from forecast import ROOT, make_forecast
st.set_page_config(page_title='Forex Currency Predictor',layout='wide')
st.title('Forex Currency Predictor')
st.caption('Historical-data forecasts for educational use; not live exchange rates.')
path=ROOT/'results'/'best_models.csv'
if not path.exists():
    st.error('Run analysis.ipynb or python train.py first.'); st.stop()
m=pd.read_csv(path)
currency=st.selectbox('Currency',m.currency.tolist())
days=st.number_input('Forecast horizon (weekdays)',1,180,30)
if st.button('Generate forecast'):
    row=m.loc[m.currency==currency].iloc[0]
    st.write(f"Selected model: {row.model}; historical holdout RMSE: {row.RMSE:.6g}; last observation: {row.last_date}")
    result=make_forecast(currency,int(days))
    st.line_chart(result.set_index('Date')); st.dataframe(result,use_container_width=True)
    st.download_button('Download CSV',result.to_csv(index=False),'forecast.csv','text/csv')
