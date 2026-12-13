import numpy as np
from generate_data import series
HISTORY=390
def wmape(y,p):
    y=np.asarray(y); return float(np.abs(y-np.asarray(p)).sum()/max(np.abs(y).sum(),1e-9))
def baseline(y,h,method='moving_average'):
    y=np.asarray(y)
    if method=='moving_average': return np.repeat(y[-28:].mean(),h)
    if method=='arima':
        from statsmodels.tsa.arima.model import ARIMA
        return np.maximum(0,ARIMA(y,order=(2,0,1)).fit().forecast(h))
    if method=='ets':
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        return np.maximum(0,ExponentialSmoothing(y,trend='add',seasonal='add',seasonal_periods=7).fit().forecast(h))
    raise ValueError(method)
def forecast(sku,dc,h=30,method='seasonal'):
    if h not in (7,14,30): raise ValueError('Horizon must be 7, 14 or 30')
    df=series(sku,dc); hist=df.iloc[:HISTORY]; future=df.iloc[HISTORY:HISTORY+h]
    y=hist.sales.to_numpy()
    if method=='tft':
        from tft_model import predict
        q=predict(hist,future)
        label='TFT'
    else:
        if method=='seasonal':
            # Seasonal naive + known promotional adjustment; empirical residual intervals.
            p=np.resize(y[-7:]/(1+.4*hist.promo.to_numpy()[-7:]),h)*(1+.4*future.promo.to_numpy())
            residual=y[7:]-y[:-7]
        else:
            p=baseline(y,h,method); residual=y[28:]-np.convolve(y,np.ones(28)/28,'valid')[:-1]
        q=np.stack([np.maximum(0,p+np.quantile(residual,.1)),p,np.maximum(0,p+np.quantile(residual,.9))],axis=1)
        label=method+' (non-TFT)'
    q=np.sort(np.maximum(0,q),axis=1)
    return dict(model=label,synthetic=True,dates=future.date.dt.strftime('%Y-%m-%d').tolist(),p10=q[:,0].round(2).tolist(),p50=q[:,1].round(2).tolist(),p90=q[:,2].round(2).tolist(),history=hist.sales.tail(60).tolist(),history_dates=hist.date.tail(60).dt.strftime('%Y-%m-%d').tolist(),stock=int(hist.inventory.iloc[-1]),lead_time=5)
def inventory(f):
    lead=min(f['lead_time'],len(f['p50'])); demand=sum(f['p50'][:lead]); upper=sum(f['p90'][:lead]); stock=f['stock']
    target=sum(f['p50'][:min(14,len(f['p50']))])+max(0,upper-demand)
    return dict(stock=stock,lead_time_demand=round(demand,1),safety_stock=round(max(0,upper-demand),1),reorder_quantity=int(np.ceil(max(0,target-stock))),status='Stockout risk' if stock<demand else 'Excess' if stock>2*target else 'Healthy')
