from fastapi import FastAPI,HTTPException,Query
from fastapi.responses import Response
from pathlib import Path
import time
from generate_data import catalog
from forecasting_engine import forecast,inventory
from database import save,history,delete
from drift_detection import detect
app=FastAPI(title='DemandCast',version='1.0')
ROOT=Path(__file__).parent
try:
    from prometheus_client import Counter,Histogram,Gauge,generate_latest,CONTENT_TYPE_LATEST
    requests=Counter('demandcast_requests_total','Forecast requests',['model'])
    latency=Histogram('demandcast_forecast_seconds','Forecast latency')
    drift=Gauge('demandcast_drift_trigger','Drift threshold exceeded')
except ImportError:requests=latency=drift=None
def validate(sku, dc):
    if sku not in set(catalog().sku) or dc not in [
        f'DC{i:02}' for i in range(50)
    ]:
        raise HTTPException(
            404, 'Unknown SKU or distribution center'
        )


@app.get('/')
def home():
    return {
        "message": "DemandCast API is running",
        "frontend": "Streamlit",
        "status": "ok"
    }


@app.get('/catalog')
def products(q: str = ''):
    df = catalog()

    return df[
        df.astype(str).apply(
            lambda x: x.str.contains(
                q, case=False, regex=False
            )
        ).any(axis=1)
    ].to_dict('records')
@app.get('/forecast')
def predict(sku:str='SKU0000',dc:str='DC00',h:int=30,model:str='seasonal',record:bool=True):
    validate(sku,dc)
    if model not in ['seasonal','moving_average','arima','ets','tft']:raise HTTPException(400,'Invalid model')
    start=time.perf_counter()
    try:f=forecast(sku,dc,h,model)
    except (ValueError,RuntimeError,ImportError) as e:raise HTTPException(400,str(e))
    f['inventory']=inventory(f)
    if record:f['id']=save(sku,dc,f)
    if requests is not None:requests.labels(model).inc();latency.observe(time.perf_counter()-start)
    return f
@app.get('/history')
def records():return history()
@app.delete('/history/{id}')
def remove(id:int):return {'deleted':delete(id)}
@app.delete('/history')
def clear(confirm:bool=False):
    if not confirm:raise HTTPException(400,'Confirmation required')
    return {'deleted':delete()}
@app.get('/drift')
def check(sku:str='SKU0000',dc:str='DC00'):
    validate(sku,dc);r=detect(sku,dc)
    if drift is not None:drift.set(int(r['trigger']))
    return r
@app.get('/explain')
def explanation(sku:str='SKU0000',dc:str='DC00',kind:str='shap'):
    validate(sku,dc)
    try:
        if kind=='tft':
            from generate_data import series
            from tft_model import predict
            df=series(sku,dc);return {'model':'TFT','interpretation':predict(df.iloc[:390],df.iloc[390:],True)}
        from explainability import explain
        return explain(sku,dc)
    except (ImportError,RuntimeError) as e:raise HTTPException(400,str(e))
@app.get('/benchmark')
def metrics():
    import json
    p=ROOT/'models/benchmark.json';return json.loads(p.read_text()) if p.exists() else {'message':'Run python benchmark.py'}
@app.get('/metrics')
def prometheus():
    if requests is None:raise HTTPException(503,'Install prometheus-client')
    return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
@app.get('/health')
def health():return {'status':'ok','synthetic':True}
