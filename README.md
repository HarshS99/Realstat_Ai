# RealEstate AI – Intelligent Property Price Prediction & Market Analyst

An end-to-end Machine Learning, Business Intelligence, Autonomous AI Agent, and Document RAG platform built with Python, Scikit-learn, XGBoost, SHAP, Sentence Transformers, FAISS, Groq LLM API, and Streamlit.

## Live Repository

- GitHub: [HarshS99/Realstat_Ai](https://github.com/HarshS99/Realstat_Ai)
- Application entry point: [frontend/app.py](frontend/app.py)

## Features

- Modern responsive Streamlit dashboard with animated 3D property-city graphics
- Leakage-safe ML training and model comparison
- Calibrated 80% property price prediction intervals
- Global and local SHAP explainability
- Autonomous Groq real-estate analyst with property tools
- FAISS document search for PDF, TXT, and DOCX files
- Citation-backed RAG responses

## 1. Architecture Overview

```text
+-------------------------------------------------------------------+
|                     Streamlit UI (frontend/app.py)                |
|  Home | Predict | Model Compare | EDA | AI Analyst | RAG | Upload |
+--------------------+---------------------------+------------------+
                     |                           |
         +-----------v-----------+   +-----------v-----------+
         |  ML Pipeline & SHAP   |   |  Autonomous Groq      |
         |  (models/train.py)    |   |  Analyst Agent        |
         |  - 5-Fold CV          |   |  (agents/analyst_     |
         |  - Ridge/Lasso/LR/    |   |   agent.py)           |
         |    RF/XGBoost         |   +-----------+-----------+
         |  - OOF 80% Intervals  |               | Tool Calling
         +-----------+-----------+   +-----------v-----------+
                     |               |  5 Property Tools     |
                     +-------------->|  (tools/property_     |
                                     |   tools.py)           |
                                     +-----------------------+
         +---------------------------------------------------+
         |  Document RAG Engine (rag/rag_engine.py)          |
         |  PDF/TXT/DOCX -> RecursiveTextSplitter ->         |
         |  all-MiniLM-L6-v2 -> FAISS -> Groq LLM w/ Cites   |
         +---------------------------------------------------+
```

## 2. Minimal Modular Project Structure

```text
RealEstate_AI/
├── .env.example              # Environment variable template (GROQ_API_KEY)
├── .gitignore                # Excludes .env, .venv, caches, and vectorstore
├── requirements.txt          # Python dependencies
├── README.md                 # Architecture, setup, and deployment guide
├── data/
│   └── housing.csv           # Real residential housing dataset (545 rows, 13 columns)
├── utils/
│   ├── config.py             # Paths, schema, logging, and masked API key helpers
│   └── preprocessing.py      # Validation, EDA, IQR outliers, feature engineering, ColumnTransformer
├── models/
│   ├── train.py              # Leakage-free CV training, model selection, SHAP, prediction
│   └── artifacts/            # Persisted best_model.joblib, model_metrics.json, shap_summary.json
├── tools/
│   └── property_tools.py     # 5 real tools + Groq function-calling schemas
├── agents/
│   └── analyst_agent.py      # Autonomous Groq tool-calling Real Estate Analyst Agent
├── rag/
│   └── rag_engine.py         # PDF/TXT/DOCX parser, FAISS index, SentenceTransformers, Groq Q&A
├── frontend/
│   └── app.py                # Modern 8-page Streamlit application
└── tests/
    └── test_realestate_ai.py # Automated unit and integration tests
```

## 3. Dataset Setup & Download Instructions

This project uses the real **Housing Prices Dataset** (545 residential records, 13 columns: `price`, `area`, `bedrooms`, `bathrooms`, `stories`, `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `parking`, `prefarea`, `furnishingstatus`).

1. **Automatic download**: `utils/preprocessing.py` automatically downloads `housing.csv` into `data/housing.csv` if missing.
2. **Manual download**:
   - Download `Housing.csv` from Kaggle (`yasserh/housing-prices-dataset`) or via curl:
     ```bash
     curl -fSL "https://cdn.jsdelivr.net/gh/letisalba/Data_621@master/Final_Project/csv/Housing.csv" -o data/housing.csv
     ```

## 4. Machine Learning Pipeline & Methodology

- **Leakage Prevention**: Data is split into stratified 80% train / 20% held-out test sets (`pd.qcut` on price quintiles). Imputation (`SimpleImputer`), domain feature engineering (`FeatureEngineer`), ordinal/one-hot encoding, and numeric scaling (`StandardScaler` for linear models; unscaled numeric features for tree models) execute strictly inside `sklearn.pipeline.Pipeline` during 5-fold cross-validation (`KFold`).
- **Models Evaluated**:
  1. Linear Regression
  2. Ridge Regression (tuned via `GridSearchCV`)
  3. Lasso Regression (tuned via `GridSearchCV`)
  4. Random Forest Regressor (tuned via `GridSearchCV`)
  5. XGBoost Regressor (tuned via `GridSearchCV`)
- **Model Selection**: Selected strictly by 5-fold nested CV validation RMSE (`Ridge Regression`, Nested CV RMSE `1,091,996.06`, Test R² `0.7026`).
- **Uncertainty & Limitations**: Out-of-fold validation relative residuals calibrate a price-scaled empirical 80% prediction interval (85.3% coverage on held-out test split), and predictions include out-of-range extrapolation checks plus explicit disclaimers that ML predictions are not guaranteed selling prices.
- **Explainability**: Global and per-prediction feature contributions are computed with **SHAP**.

## 5. Local Setup & Running the App

### Prerequisites
- Python 3.11+
- A Groq API key from [https://console.groq.com](https://console.groq.com) (required for the AI Analyst Agent and RAG Chatbot).

### Installation
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GROQ_API_KEY=your_actual_groq_key
```

### Train Models (Optional — Pre-trained Artifacts Included / Auto-Trains if Missing)
```bash
python -m models.train
```

### Launch Streamlit Application
```bash
streamlit run frontend/app.py
```

### Run Unit & Integration Tests
```bash
python -m pytest -v
```

## 6. Deployment Instructions

### Option A: Streamlit Community Cloud
1. Push this repository to GitHub (`.env` and `rag/vectorstore/` are excluded by `.gitignore`).
2. Create a new app on [https://share.streamlit.io](https://share.streamlit.io) pointing to `frontend/app.py` with Python 3.11.
3. Add `GROQ_API_KEY` (and optional `GROQ_MODEL`) under **App Settings → Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_..."
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```

### Option B: Docker / Cloud VM (Render, AWS EC2, Railway)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m models.train
EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```
Set `GROQ_API_KEY` as a runtime environment secret on your hosting platform.
