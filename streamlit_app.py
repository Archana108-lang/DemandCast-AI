"""DemandCast dashboard — uses the existing FastAPI service."""
import os
import numpy as np
import pandas as pd
import requests
import streamlit as st
import altair as alt

st.set_page_config(page_title="DemandCast", page_icon="📈", layout="wide")
URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
st.markdown("""<style>
[data-testid="stSidebar"] {background:#12353f;}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p {color:#e0f2ef;}
[data-testid="stMetric"] {border:1px solid #d7e5e5;border-radius:12px;padding:15px;}
</style>""", unsafe_allow_html=True)

def request(path, method="GET", **params):
    response = requests.request(method, URL + path, params=params, timeout=180)
    if not response.ok:
        try:
            message = response.json().get("detail", response.text)
        except ValueError:
            message = response.text
        raise RuntimeError(f"API {response.status_code}: {message}")
    return response.json()

def load_result(key, path, params):
    try:
        with st.spinner("Calculating model output..."):
            result = request(path, **params)
        st.session_state[key] = (params.copy(), result)
    except Exception as exc:
        st.error(str(exc))

def title_case(x):
    names = {"lag7":"Sales 7 days earlier","promo":"Promotion",
             "price":"Selling price","competitor":"Competitor price",
             "search":"Search trends","inflation":"Inflation rate",
             "holiday":"Holiday","inventory":"Inventory"}
    return names.get(x, x.replace("_", " ").title())

def bars(df, axis, signed=False):
    chart = alt.Chart(df).mark_bar().encode(
        y=alt.Y("Feature:N", sort=alt.SortField("Magnitude", order="descending")),
        x=alt.X("Value:Q", title=axis),
        color=alt.Color("Direction:N", scale=alt.Scale(
            domain=["Increases", "Decreases", "Weight"],
            range=["#087b72", "#c45c49", "#087b72"]), legend=None),
        tooltip=["Feature", alt.Tooltip("Value:Q", format=".6g")]
    )
    st.altair_chart(chart, use_container_width=True)

def shap_view(data):
    st.subheader("SHAP · demand drivers")
    st.caption(data.get("model", "Random Forest explanatory model"))
    values = data.get("contributions", {})
    if not values:
        st.warning("No SHAP contributions returned.")
        return
    df = pd.DataFrame([{"Feature":title_case(k), "Value":float(v)}
                       for k,v in values.items()])
    df["Magnitude"] = df.Value.abs()
    df["Direction"] = np.where(df.Value >= 0, "Increases", "Decreases")
    df = df.sort_values("Magnitude", ascending=False)
    bars(df, "Signed SHAP contribution (sales units)", True)
    top = df.iloc[0]
    st.info(f"Largest absolute contribution: {top.Feature} ({top.Value:+.4g} units). "
            "Positive values raise the separate model prediction relative to its baseline; negative values lower it.")
    st.dataframe(df[["Feature","Value","Direction"]], hide_index=True, use_container_width=True)
    st.caption("This explains a separate Random Forest model at the latest historical observation, not the TFT forecast. Contributions are not causal effects.")

def tft_view(data):
    st.subheader("TFT · temporal attention and variable selection")
    result = data.get("interpretation", {})
    attention = np.asarray(result.get("attention", []), dtype=float).squeeze()
    if attention.ndim == 0 and attention.size:
        attention = attention.reshape(1)
    if attention.ndim == 1 and attention.size:
        df = pd.DataFrame({"Position":np.arange(-len(attention),0), "Attention":attention})
        df = df.replace([np.inf,-np.inf],np.nan).dropna()
        if not df.empty:
            st.markdown("**Historical attention**")
            st.altair_chart(alt.Chart(df).mark_line(point=True, color="#087b72").encode(
                x=alt.X("Position:Q", title="Relative historical position (negative = earlier)"),
                y=alt.Y("Attention:Q", title="Reported attention weight"),
                tooltip=["Position",alt.Tooltip("Attention:Q",format=".6g")]), use_container_width=True)
            st.caption("Larger weights indicate positions receiving more attention in this interpretation; they do not prove causal influence.")
    else:
        st.info("No one-dimensional attention series returned. Inspect the optional diagnostic output.")
    names = result.get("feature_names", {})
    for key, heading in [("static_variables","Static features"),
                         ("encoder_variables","Historical encoder features"),
                         ("decoder_variables","Future decoder features")]:
        a = np.asarray(result.get(key, []),dtype=float).squeeze()
        if a.ndim == 0 and a.size:
            a = a.reshape(1)
        if a.ndim != 1 or a.size == 0:
            continue
        labels = names.get(key, [])
        if len(labels) != len(a):
            labels = [f"Variable {i+1}" for i in range(len(a))]
            st.caption(f"{heading}: feature names unavailable; positions shown without guessing.")
        df = pd.DataFrame({"Feature":[title_case(x) for x in labels], "Value":a})
        df = df.replace([np.inf,-np.inf],np.nan).dropna()
        if df.empty:
            continue
        df["Magnitude"] = df.Value.abs()
        df["Direction"] = "Weight"
        st.markdown(f"**{heading}**")
        bars(df,"Reported selection weight")
        st.dataframe(df[["Feature","Value"]],hide_index=True,use_container_width=True)
    st.caption("TFT uses its trained 30-day decoder for interpretation. Attention and selection weights are not SHAP values or signed demand effects.")

st.title("DemandCast | Inventory Intelligence")
st.caption("Synthetic retail data · Local deployment · 15–20% relative WMAPE reduction is a business target, not a measured result")
try:
    products = request("/catalog")
except Exception as exc:
    st.error(f"Start FastAPI at {URL}: {exc}")
    st.stop()
a,b,c = st.columns(3)
a.metric("Product catalog", len(products))
b.metric("Distribution centers", 50)
c.metric("Forecast horizons", "7 / 14 / 30 days")
with st.sidebar:
    st.header("DemandCast")
    st.caption("Connected to " + URL)
    q = st.text_input("Search products")
    matches = [p for p in products if q.lower() in str(p).lower()]
    if not matches:
        st.warning("No matching products")
        st.stop()
    product = st.selectbox("Product", matches, format_func=lambda p:p["sku"]+" · "+p["name"])
    dc = st.selectbox("Distribution center", [f"DC{i:02}" for i in range(50)])
    h = st.selectbox("Forecast horizon", [7,14,30])
    model = st.selectbox("Forecast model", ["seasonal","tft","moving_average","arima","ets"])
    st.caption(f"{product['category']} · {product['brand']} · Synthetic product")
p = dict(sku=product["sku"],dc=dc,h=h,model=model)
base = dict(sku=p["sku"],dc=dc)
forecast_tab, explain_tab, monitor_tab, history_tab = st.tabs(
    ["Demand forecast","Explainable AI","Model performance","Forecast history"])

with forecast_tab:
    st.subheader(product["name"])
    if st.button("Generate forecast", type="primary"):
        load_result("forecast","/forecast",p)
    if "forecast" in st.session_state:
        context,f = st.session_state["forecast"]
        st.caption(f"{context['sku']} · {context['dc']} · {context['h']} days · {f['model']}")
        if context != p:
            st.warning("Showing the previous forecast. Generate again for current selections.")
        st.metric("Total predicted sales (sum of daily P50)", f"{sum(f['p50']):,.1f} units")
        history = pd.DataFrame({"Date":pd.to_datetime(f["history_dates"]),"Sales":f["history"]})
        future = pd.DataFrame({"Date":pd.to_datetime(f["dates"]),"P10":f["p10"],"P50":f["p50"],"P90":f["p90"]})
        band = alt.Chart(future).mark_area(color="#9ad9cd",opacity=.5).encode(
            x="Date:T",y=alt.Y("P10:Q",title="Units/day"),y2="P90:Q")
        past = alt.Chart(history).mark_line(color="#64748b").encode(x="Date:T",y="Sales:Q",tooltip=["Date:T","Sales:Q"])
        median = alt.Chart(future).mark_line(color="#087b72",point=True).encode(
            x="Date:T",y="P50:Q",tooltip=["Date:T","P10:Q","P50:Q","P90:Q"])
        st.altair_chart((band+past+median).properties(height=340),use_container_width=True)
        st.caption("Gray: historical sales · Teal: P50 · Shaded: daily P10–P90 interval")
        inv = f["inventory"]
        st.subheader("Inventory intelligence")
        status = inv["status"]
        (st.error if status=="Stockout risk" else st.warning if status=="Excess" else st.success)(status)
        cols=st.columns(4)
        for col,key in zip(cols,["stock","lead_time_demand","safety_stock","reorder_quantity"]):
            col.metric(title_case(key),f"{inv[key]:,.1f}")
        with st.expander("Daily forecast values"):
            st.dataframe(future,hide_index=True,use_container_width=True)

with explain_tab:
    st.caption(f"Selected product: {p['sku']} · {dc}")
    a,b=st.columns(2)
    if a.button("SHAP explanation"):
        load_result("shap","/explain",{**base,"kind":"shap"})
    if b.button("TFT interpretation"):
        load_result("tft","/explain",{**base,"kind":"tft"})
    for key,renderer in [("shap",shap_view),("tft",tft_view)]:
        if key in st.session_state:
            context,data=st.session_state[key]
            st.caption(f"Explanation for {context['sku']} · {context['dc']}")
            if any(context[k]!=base[k] for k in base):
                st.warning("Previous selection — click the explanation button to update.")
            try:
                renderer(data)
            except (ValueError,TypeError,KeyError) as exc:
                st.warning(f"Could not visualize this response: {exc}")
            with st.expander(f"{key.upper()} diagnostic data"):
                st.json(data)

with monitor_tab:
    a,b=st.columns(2)
    if a.button("Check data drift"):
        load_result("drift","/drift",base)
    if b.button("Benchmark results"):
        load_result("benchmark","/benchmark",{})
    if "drift" in st.session_state:
        context,d=st.session_state["drift"]
        st.caption(f"Drift for {context['sku']} · {context['dc']}")
        (st.warning if d.get("trigger") else st.success)("Retraining threshold exceeded" if d.get("trigger") else "No threshold breach")
        st.caption(f"Threshold: {d.get('threshold','Unavailable')} standardized mean shift")
        st.dataframe(pd.DataFrame(list(d.get("scores",{}).items()),columns=["Feature","Drift score"]),hide_index=True)
    if "benchmark" in st.session_state:
        _,d=st.session_state["benchmark"]
        rows=[]
        missing=[]
        for horizon,models in d.items():
            if not isinstance(models,dict):
                st.info(str(models))
                continue
            for name,m in models.items():
                if isinstance(m,dict) and "wmape" in m:
                    rows.append(dict(Horizon=str(horizon),Model=name,WMAPE=100*m["wmape"]))
                elif isinstance(m,dict):
                    missing.append(f"{horizon} days / {name}: {m.get('unavailable','Not measured')}")
        if rows:
            df=pd.DataFrame(rows)
            st.altair_chart(alt.Chart(df).mark_bar().encode(
                x=alt.X("Horizon:N",sort=["7","14","30"]),xOffset="Model:N",
                y=alt.Y("WMAPE:Q",title="WMAPE (%)"),color="Model:N",tooltip=["Horizon","Model","WMAPE"]),use_container_width=True)
            st.dataframe(df,hide_index=True)
        if missing:
            with st.expander("Unavailable benchmark results"):
                for line in missing: st.write(line)

with history_tab:
    st.caption("Shared SQLite records from both HTML and Streamlit dashboards.")
    st.button("Refresh history")
    try:
        records=request("/history")
        if records:
            st.dataframe(pd.DataFrame([{**{k:v for k,v in r.items() if k!="payload"},"model":r.get("payload",{}).get("model")} for r in records]),hide_index=True,use_container_width=True)
            rid=st.selectbox("Record ID",[r["id"] for r in records])
            if st.button("Delete selected"):
                request(f"/history/{rid}","DELETE")
                st.rerun()
            if st.checkbox("Confirm deletion of all records") and st.button("Delete all"):
                request("/history","DELETE",confirm=True)
                st.rerun()
        else:
            st.info("No forecast records yet.")
    except Exception as exc:
        st.error(str(exc))
