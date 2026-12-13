"""Deterministic synthetic data; no real retailer records."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CATEGORIES=['Dairy','Grocery','Beverages','Personal care','Household','Snacks']
ITEMS=[['Milk','Yogurt','Cheese','Butter'],['Rice','Flour','Lentils','Oil'],['Tea','Coffee','Juice','Water'],['Shampoo','Soap','Toothpaste','Lotion'],['Detergent','Cleaner','Tissues','Dishwash'],['Biscuits','Chips','Nuts','Crackers']]
def catalog():
    return pd.DataFrame([dict(sku=f'SKU{i:04}',name=f'{["Aster","Cedar","Lotus","Nova","Meadow"][i%5]} {ITEMS[i%6][(i//6)%4]} {100+100*(i//24)}g/ml',category=CATEGORIES[i%6],brand=["Aster","Cedar","Lotus","Nova","Meadow"][i%5]) for i in range(520)])
def series(sku,dc,days=390):
    i=int(sku[3:]); j=int(dc[2:]); rng=np.random.default_rng(i*100+j)
    t=np.arange(days+30); date=pd.date_range('2025-01-01',periods=len(t))
    price=round(25+(i%70)*4.2,2); promo=((t+i+j)%29<4).astype(int)
    holiday=((date.month==12)&(date.day>=20)).astype(int)
    competitor=price*(1+.06*np.sin(t/17+j)); search=50+15*promo+12*holiday+8*np.sin(t/12)
    inflation=4+.4*np.sin(t/60); base=15+i%75+j%11
    mu=base*(1+.19*np.sin(t*2*np.pi/7)+.12*np.sin(t/58)+.40*promo+.25*holiday+.6*(competitor/price-1)+.003*(search-50))
    demand=rng.poisson(np.maximum(mu,1)).astype(float)
    stock=np.maximum(0,np.round(base*5+base*2*np.sin(t/13+j)))
    sales=np.minimum(demand,stock)
    df=pd.DataFrame(dict(date=date,time_idx=t,sku=sku,dc=dc,category=CATEGORIES[i%6],price=price,promo=promo,holiday=holiday,competitor=competitor,search=search,inflation=inflation,inventory=stock,sales=sales,demand=demand))
    return df
def panel(n_skus=12,n_dc=3,days=390):
    return pd.concat([series(f'SKU{i:04}',f'DC{j:02}',days) for i in range(n_skus) for j in range(n_dc)],ignore_index=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');p.add_argument('--days',type=int,default=390);a=p.parse_args()
    catalog().to_csv(ROOT/'data/catalog.csv',index=False)
    # Stream groups to avoid holding 10M rows in memory.
    target=ROOT/'data/history.csv'
    for i in range(520 if a.full else 12):
        df=pd.concat([series(f'SKU{i:04}',f'DC{j:02}',a.days).iloc[:a.days] for j in range(50 if a.full else 3)])
        df.to_csv(target,mode='w' if i==0 else 'a',header=i==0,index=False)
    print(target)
