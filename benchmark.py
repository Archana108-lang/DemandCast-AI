import json,time
from generate_data import series
from forecasting_engine import wmape,baseline
def run():
    results={}
    for horizon in [7,14,30]:
        scores={}
        for method in ['moving_average','arima','ets','seasonal']:
            ys=[];ps=[];start=time.perf_counter()
            try:
                for i in range(6):
                    df=series(f'SKU{i:04}','DC00');y=df.sales.to_numpy();cut=360
                    p=__import__('numpy').resize(y[cut-7:cut]/(1+.4*df.promo.to_numpy()[cut-7:cut]),horizon)*(1+.4*df.promo.to_numpy()[cut:cut+horizon]) if method=='seasonal' else baseline(y[:cut],horizon,method)
                    ys.extend(y[cut:cut+horizon]);ps.extend(p)
                scores[method]={'wmape':wmape(ys,ps),'seconds':round(time.perf_counter()-start,3)}
            except ImportError as e:scores[method]={'unavailable':str(e)}
        try:
            from tft_model import predict
            ys=[];ps=[]
            for i in range(6):
                df=series(f'SKU{i:04}','DC00');q=predict(df.iloc[:360],df.iloc[360:360+horizon]);ys.extend(df.sales.iloc[360:360+horizon]);ps.extend(q[:,1])
            scores['tft']={'wmape':wmape(ys,ps),'relative_improvement_vs_ma':1-wmape(ys,ps)/scores['moving_average']['wmape']}
        except Exception as e:scores['tft']={'unavailable':str(e)}
        results[horizon]=scores
    return results
if __name__=='__main__':
    from pathlib import Path
    r=run();print(json.dumps(r,indent=2));(Path(__file__).parent/'models/benchmark.json').write_text(json.dumps(r,indent=2))
