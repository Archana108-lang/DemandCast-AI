import numpy as np
from generate_data import series
def detect(sku='SKU0000',dc='DC00'):
    df=series(sku,dc).iloc[:390];scores={}
    for c in ['sales','search','competitor','inventory','inflation']:
        a=df[c].iloc[-90:-30].to_numpy();b=df[c].iloc[-30:].to_numpy()
        scores[c]=round(float(abs(a.mean()-b.mean())/max(a.std(),1e-6)),3)
    return {'scores':scores,'threshold':1.5,'trigger':any(x>1.5 for x in scores.values()),'synthetic':True}
