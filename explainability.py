from generate_data import series
def explain(sku,dc):
    """SHAP explains a separate fitted tree demand model, not the TFT."""
    import shap
    from sklearn.ensemble import RandomForestRegressor
    df=series(sku,dc).iloc[:390].copy()
    df['lag7']=df.sales.shift(7);df=df.dropna()
    cols=['lag7','price','promo','holiday','competitor','search','inflation','inventory']
    X=df[cols]; model=RandomForestRegressor(n_estimators=60,random_state=42).fit(X.iloc[:-30],df.sales.iloc[:-30])
    values=shap.TreeExplainer(model).shap_values(X.tail(1))[0]
    return {'model':'Random Forest explanatory model (not TFT)','contributions':dict(zip(cols,map(float,values)))}
