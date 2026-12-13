# DemandCast — Multi-Horizon Demand Forecasting & Inventory Intelligence
Local educational FMCG platform. All products, prices, sales, promotions, search trends, inventory and economic indicators are synthetic. No AWS, paid APIs or external credentials required. Internet is needed once to install packages or download Docker images.

## Windows / VS Code (Python 3.11 recommended)
Extract the ZIP, open DemandCast in VS Code, then open PowerShell:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python generate_data.py
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 for the HTML dashboard or /docs for API documentation. In a second terminal activate the same environment and run:
```powershell
streamlit run streamlit_app.py
```
Open http://localhost:8501. The default seasonal model runs without training; it is NOT a TFT. Select TFT after training:
```powershell
python train_model.py --epochs 3
python benchmark.py
python -m unittest discover -s tests -v
python retrain.py
```
If PowerShell blocks activation, use .venv\Scripts\python.exe directly. If ports are occupied, close the other local server or adjust both client and API URLs.

## Data and training
520 catalog entries, 50 centers (26,000 potential series), deterministic daily generator with 390 historical days and 30 future calendar days. The bundled catalog and sample history cover all 520 products and 36 training series respectively; each SKU-center combination can be generated on demand through the API. To generate all 10,140,000 historical rows, run python generate_data.py --full. This can consume gigabytes of disk. The training pipeline regenerates the deterministic panel in memory rather than reading the CSV. Laptop training uses 12 SKUs x 3 DCs, 60-day encoder, 30-day decoder, 3 epochs, CPU. Full training (python train_model.py --full --epochs 10) is very memory intensive and may require a workstation; not recommended for a typical laptop. The laptop TFT has not learned every product/center; unknown groups may be rejected by the library or produce unreliable forecasts. Use default seasonal mode for full catalog exploration until full training is validated.

Known future covariates: calendar, planned promotions, product price. Unknown future covariates: sales, inventory, competitor price, search trends, inflation; only historical values feed the TFT encoder. Future values are masked with placeholders for prediction. Model forecasts recorded sales, not latent demand, so stockout-censored sales can understate actual demand. Data is simulated, not real. History dates are fixed simulated dates, not today's date.

## Forecasts and interpretation
7, 14, 30-day horizons; P10/P50/P90 quantiles. Baselines: 28-day moving average, ARIMA(2,0,1), additive ETS with weekly seasonality. Seasonal demo uses weekly sales and planned promotion adjustment; empirical residual quantiles are heuristic and not calibrated. TFT uses quantile loss and static product/warehouse/category inputs. SHAP explains a separate Random Forest explanatory model (not TFT); TFT interpretation endpoint returns attention/variable selection tensors. Reorder recommendation uses five-day lead demand, approximate summed daily upper quantiles for safety stock and up to 14-day replenishment target. Summed quantiles are not a calibrated joint lead-time quantile. No purchases are placed.

## Monitoring
Run benchmark.py to write models/benchmark.json; dashboard shows those results. WMAPE = sum absolute errors / sum absolute actuals. Target is 15–20% relative improvement against moving average. Benchmark uses six SKU series at DC00 and historical cutoff day 360; final 30 days are excluded from TFT training and used for validation/benchmark, so independent future testing is still required. Drift checks standardized mean shifts in recent synthetic observations; retrain.py --watch checks the representative SKU/DC daily by default and triggers lightweight retraining if threshold exceeded. This prototype is not production-grade model governance; it does not ingest real live records or evaluate every series for drift. Forecast history stored in data/history.db; individual and confirmed bulk deletion supported. No authentication; bind locally only.

## Docker (optional)
With Docker running: docker compose up --build. API 8000, Streamlit 8501, Prometheus 9090, Grafana 3000 (default initial login admin/admin; change password). Optional retraining worker: docker compose --profile retraining up --build. Train inside API container with docker compose exec api python train_model.py. Metrics are emitted on API requests; request /drift to update drift gauge. Docker images are free to use for this local project subject to their licenses; no cloud resources created. Docker configuration has not been executed here.

## Validation status
Five core unit tests and FastAPI smoke checks passed in the build environment. Python compilation passed. See TEST_RESULTS.txt and models/benchmark.json for measured results. PyTorch/PyTorch Forecasting, statsmodels, SHAP, Streamlit, Prometheus client and Docker were not available for execution here; the corresponding source/configurations are included but require local dependency installation and validation. No trained checkpoint is bundled. The seasonal demo did not outperform the moving average on the small measured benchmark. No claimed business savings or achieved TFT accuracy. Frontend browser rendering was not tested here.

## Main files
- generate_data.py: synthetic catalog and series generator
- forecasting_engine.py: baselines, forecast and replenishment logic
- tft_model.py / train_model.py: TFT pipeline
- explainability.py: SHAP
- drift_detection.py / retrain.py: drift and retraining
- benchmark.py: measured accuracy
- api.py / database.py: local REST service and SQLite
- static/index.html / streamlit_app.py: dashboards
- Dockerfile / docker-compose.yml / prometheus.yml / grafana/: monitoring and deployment
