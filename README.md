
# DemandCast AI
### Multi-Horizon Demand Forecasting & Inventory Intelligence Platform

**Predict demand · Optimize inventory · Prevent stockouts**

![Python](https://img.shields.io/badge/Python-3.11-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C) ![TFT](https://img.shields.io/badge/Forecasting-TFT-783c56) ![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple) ![SQLite](https://img.shields.io/badge/Database-SQLite-003B57) ![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)

[Overview](#01--project-overview) · [Features](#02--core-features) · [Screenshots](#03--application-screenshots) · [Setup](#07--getting-started) · [Models](#10--models-and-datasets) · [Explainability](#11--explainable-ai)

> **Prototype notice:** DemandCast AI is an educational research prototype developed using synthetic retail data. The 15–20% WMAPE improvement is a business target, not a verified performance result.

## 01 · Project overview

DemandCast AI is a local deep learning application for multi-horizon demand forecasting and inventory intelligence. It combines Temporal Fusion Transformer forecasting, statistical models, probabilistic predictions, SHAP explanations and inventory recommendations in an interactive Streamlit dashboard.

It is designed to demonstrate intelligent supply chain management workflows without paid cloud services.

## 02 · Core features

| Feature | Description |
|---|---|
| Product catalog | 520 synthetic FMCG products |
| Distribution network | 50 distribution centers |
| Demand forecasting | 7, 14 and 30-day predictions |
| Deep learning | Temporal Fusion Transformer |
| Baseline models | Moving Average, ARIMA and ETS |
| Probabilistic forecasting | P10, P50 and P90 quantiles |
| Inventory intelligence | Safety stock, stockout risk and reorder recommendations |
| Explainable AI | SHAP contributions and TFT interpretation |
| Dashboard | Interactive Streamlit interface |
| Forecast history | SQLite records with deletion controls |
| Model evaluation | WMAPE benchmarking |
| Monitoring | Data drift detection, Prometheus and Grafana |
| Retraining | Automated retraining triggers |
| Local execution | CPU-based forecasting without paid cloud services |

## 03 · Application screenshots

Add screenshots of your running application to `docs/images/` and uncomment the corresponding image references.

### 3.1 Overview dashboard
<!-- ![Overview](docs/images/dashboard.png) -->

### 3.2 Demand forecasting
<!-- ![Forecasting](docs/images/forecast.png) -->

### 3.3 Inventory intelligence
<!-- ![Inventory](docs/images/inventory.png) -->

### 3.4 SHAP explanation
<!-- ![SHAP](docs/images/shap.png) -->

### 3.5 TFT interpretation
<!-- ![TFT](docs/images/tft.png) -->

### 3.6 Model performance
<!-- ![Performance](docs/images/performance.png) -->

### 3.7 Forecast history
<!-- ![History](docs/images/history.png) -->

## 04 · Technology stack

| Layer | Technology |
|---|---|
| Programming | Python |
| Backend | FastAPI, Uvicorn |
| Deep learning | PyTorch, PyTorch Forecasting |
| Forecasting | Temporal Fusion Transformer, Statsmodels |
| Machine learning | Scikit-learn |
| Data processing | Pandas, NumPy |
| Explainability | SHAP, TFT Interpretation |
| Visualization | Altair |
| Frontend | Streamlit |
| Database | SQLite |
| Monitoring | Prometheus, Grafana |
| Deployment | Docker, Docker Compose |
| Development | VS Code, Git, GitHub |

## 05 · System architecture

```mermaid
flowchart TD
    A[Streamlit Dashboard] --> B[FastAPI]
    B --> C[Synthetic Retail Dataset]
    C --> D[Data Processing]
    D --> E{Forecasting Model}
    E --> F[Temporal Fusion Transformer]
    E --> G[Moving Average, ARIMA, ETS]
    F --> H[Probabilistic Forecasts]
    G --> H
    H --> I[Inventory Intelligence]
    I --> A
    D --> J[Random Forest SHAP]
    F --> K[TFT Interpretation]
    J --> A
    K --> A
    B --> L[(SQLite Forecast History)]
    L --> B
    B --> M[Prometheus]
    M --> N[Grafana]
    D --> O[Data Drift Detection]
    O --> P[Retraining Pipeline]
    P --> F
```

## 06 · Project structure

```text
DemandCast-AI/
├── api.py                  # FastAPI application
├── streamlit_app.py        # Streamlit dashboard
├── generate_data.py        # Synthetic dataset generation
├── forecasting_engine.py   # Forecasting and inventory logic
├── tft_model.py            # TFT training and interpretation
├── train_model.py          # Model training
├── explainability.py       # SHAP explanations
├── drift_detection.py      # Data drift monitoring
├── retrain.py              # Automated retraining
├── benchmark.py            # Forecast accuracy evaluation
├── database.py             # SQLite history management
├── prometheus.yml          # Monitoring configuration
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
├── .gitignore
├── README.md
├── data/                   # Synthetic retail datasets
├── models/                 # Checkpoints and benchmark results
├── grafana/                # Monitoring dashboards
└── tests/                  # Application tests
```

Generated historical datasets, trained checkpoints and local database files can be excluded from Git.

## 07 · Getting started

### Prerequisites

Python 3.11, Git, VS Code and sufficient local memory and disk space for dataset generation and model training. Docker is optional.

### Windows PowerShell setup

```powershell
git clone https://github.com/YOUR_USERNAME/DemandCast-AI.git
cd DemandCast-AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install altair
```

Replace `YOUR_USERNAME` with the repository owner's GitHub username.

## 08 · Running the application

Generate the synthetic dataset and train the TFT model before using TFT inference.

```powershell
python generate_data.py
python train_model.py --epochs 3
```

### Terminal 1 — FastAPI backend

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

### Terminal 2 — Streamlit dashboard

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run streamlit_app.py
```

Open http://127.0.0.1:8501 in your browser.

Keep both terminals running while using the application.

| Service | URL |
|---|---|
| Streamlit dashboard | http://127.0.0.1:8501 |
| FastAPI backend | http://127.0.0.1:8000 |
| API documentation | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/health |
| Prometheus metrics | http://127.0.0.1:8000/metrics |

## 09 · Application workflow

1. Search and select a product from the catalog.
2. Select a distribution center.
3. Choose a forecasting horizon.
4. Select a forecasting model.
5. Generate the demand forecast.
6. Analyze historical and predicted sales.
7. Review inventory and replenishment recommendations.
8. Explore SHAP explanations and TFT interpretation.
9. Evaluate model performance and data drift.
10. Review and manage forecast history.

## 10 · Models and datasets

| Model | Architecture | Purpose |
|---|---|---|
| TFT | Temporal Fusion Transformer | Multi-horizon demand forecasting |
| Moving Average | Statistical baseline | Historical demand estimation |
| ARIMA | Autoregressive integrated moving average | Time-series forecasting |
| ETS | Exponential smoothing | Trend and seasonal forecasting |
| Seasonal model | Seasonal demonstration baseline | Lightweight forecasting |
| Random Forest | Ensemble regression | SHAP explanatory model |

The dataset contains 520 synthetic FMCG products and supports 50 distribution centers.

Dataset attributes include historical sales, product names, categories, brands, selling prices, competitor prices, promotional activities, holidays, search trends, inventory levels and inflation indicators.

### Probabilistic forecasting

| Quantile | Description |
|---|---|
| P10 | Lower demand estimate |
| P50 | Median demand estimate |
| P90 | Upper demand estimate |

The P10–P90 range represents a nominal 80% prediction interval. Actual coverage requires calibration and evaluation.

### Dataset generation and model training

```powershell
python generate_data.py
python train_model.py --epochs 3
```

For full-scale dataset generation:

```powershell
python generate_data.py --full
```

The lightweight training configuration uses a subset of product and distribution center combinations. Full-scale training requires additional computational resources.

All retail data is synthetic and does not represent actual retailer transactions.

## 11 · Explainable AI

### SHAP explanation

SHAP identifies the contribution of individual input features to demand predictions generated by a separate Random Forest explanatory model.

Positive SHAP values indicate an increase in the model prediction, while negative values indicate a decrease relative to its baseline.

SHAP explanations in this implementation do not directly explain TFT predictions.

### TFT interpretation

The Temporal Fusion Transformer provides interpretation through:

- Temporal attention weights.
- Static variable importance.
- Encoder variable importance.
- Decoder variable importance.

These visualizations describe the model's attention and feature weighting patterns. They do not establish causal relationships.

## 12 · API documentation

Interactive API documentation: http://127.0.0.1:8000/docs

| Method | Route | Dashboard purpose |
|---|---|---|
| GET | `/` | Backend status |
| GET | `/catalog` | Retrieve product catalog |
| GET | `/forecast` | Generate demand forecast |
| GET | `/explain` | SHAP and TFT interpretation |
| GET | `/drift` | Detect data drift |
| GET | `/benchmark` | Retrieve benchmark results |
| GET | `/history` | Retrieve forecast records |
| DELETE | `/history/{id}` | Delete individual record |
| DELETE | `/history?confirm=true` | Clear forecast history |
| GET | `/health` | Application health |
| GET | `/metrics` | Prometheus monitoring metrics |

Verify available routes against the running backend's OpenAPI documentation.

## 13 · Testing and evaluation

### Measured baseline results

Forecasting performance is evaluated using Weighted Mean Absolute Percentage Error (WMAPE).

| Forecast horizon | Moving Average | Seasonal model |
|---|---:|---:|
| 7 days | 19.52% | 24.69% |
| 14 days | 21.65% | 28.33% |
| 30 days | 20.84% | 30.69% |

These results were obtained from an initial synthetic-data benchmark involving six product series.

The seasonal model did not outperform the Moving Average baseline. The target of a 15–20% relative WMAPE reduction and improved TFT accuracy have not been verified.

### Benchmarking

```powershell
python benchmark.py
```

### Data drift and retraining

```powershell
python retrain.py
```

For continuous monitoring:

```powershell
python retrain.py --watch
```

Verify forecasting, interpretation charts, inventory recommendations, history refresh and deletion against the running application.

### Docker deployment

```powershell
docker compose up --build
```

Docker deployment is optional. Ensure the Docker configuration reflects the Streamlit-only frontend.

## 14 · Security and privacy

- Uses synthetic retail data without real customer information.
- Stores forecast history locally using SQLite.
- Keep credentials, virtual environments, databases and large model checkpoints out of Git.
- No paid cloud services or external API subscriptions are required.
- The prototype is not designed for public production deployment.

## 15 · Limitations

- Uses synthetic rather than real-world retail datasets.
- Lightweight TFT training covers a subset of product and warehouse combinations.
- Full-scale model training requires additional computational resources.
- Forecast accuracy depends on training quality and data characteristics.
- SHAP explains a separate Random Forest model.
- Prediction intervals require further calibration.
- Inventory recommendations require real-world validation.
- The target WMAPE improvement has not been verified.

## 16 · Future enhancements

- Integrate real-world retail datasets.
- Enable real-time sales data streaming.
- Improve forecasting accuracy and quantile calibration.
- Optimize multi-warehouse inventory allocation.
- Integrate enterprise resource planning systems.
- Add supplier performance analysis.
- Improve automated model monitoring and retraining.
- Introduce role-based authentication.

## 17 · Contributing

Fork the repository, create a feature branch, make changes, test locally and submit a pull request.

Do not include confidential business data, credentials or unnecessary generated files in contributions.

## 18 · License

No license is specified here. Add a license if you intend to grant reuse permissions.

---

**DemandCast AI — Intelligent demand forecasting for smarter inventory management.**
