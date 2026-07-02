<div align="center">

# 📊 AdEase — Wikipedia Page Views Forecasting

### Time Series Forecasting for Ad Placement Optimization

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Prophet](https://img.shields.io/badge/Facebook-Prophet-1877F2?style=for-the-badge&logo=meta&logoColor=white)](https://facebook.github.io/prophet/)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-ARIMA%2FSARIMAX-4B8BBE?style=for-the-badge)](https://www.statsmodels.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

*Forecasting daily page views for 145,000+ Wikipedia articles across 7 languages using ARIMA, SARIMAX, and Prophet to optimize digital ad placement for AdEase clients.*

---

</div>

## 📑 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset Description](#-dataset-description)
- [Analysis & Methodology](#-analysis--methodology)
- [Stationarity Analysis](#-stationarity-analysis)
- [Modeling Approaches](#-modeling-approaches)
- [Results — Model Comparison](#-results--model-comparison)
- [Questionnaire Answers](#-questionnaire-answers)
- [Business Recommendations](#-business-recommendations)
- [Tools & Technologies](#-tools--technologies)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Author](#-author)

---

## 🎯 Problem Statement

**AdEase** is an ad infrastructure company with 3 AI modules (Design, Dispense, Decipher) providing end-to-end digital advertising solutions.

**Objective:** Forecast daily page view counts for ~145,000 Wikipedia articles across 7 languages to predict and optimize ad placement — enabling clients to place ads where **cost-per-click is minimized** and **reach is maximized**.

---

## 📊 Dataset Description

| File | Records | Description |
|------|---------|-------------|
| `train_1.csv` | 145,063 pages × 551 cols | Page name + 550 daily view counts |
| `Exog_Campaign_eng.csv` | 550 rows | Binary campaign flag (1 = campaign day) |

| Metric | Value |
|--------|-------|
| **Total Pages** | 145,063 |
| **Date Range** | 2015-07-01 → 2016-12-31 (550 days) |
| **Total Data Cells** | ~79.8 million |
| **Null Values** | 6,192,931 (7.76%) |
| **Languages** | EN, JA, DE, FR, ZH, RU, ES |

### Page Name Format
```
TITLE_LANGUAGE.wikipedia.org_ACCESS_TYPE_ACCESS_ORIGIN
Example: Eiffel_Tower_en.wikipedia.org_all-access_all-agents
```

---

## 🔬 Analysis & Methodology

### Language Distribution

| Language | Pages | Avg Views/Page/Day | Null % |
|----------|-------|-------------------|--------|
| 🇺🇸 EN (English) | 24,108 | 4,624 | 7.5% |
| 🇯🇵 JA (Japanese) | 20,431 | 820 | 5.2% |
| 🇩🇪 DE (German) | 18,547 | 911 | 6.1% |
| 🇫🇷 FR (French) | 17,802 | 679 | 4.7% |
| 🇨🇳 ZH (Chinese) | 17,229 | 393 | 10.8% |
| 🇷🇺 RU (Russian) | 15,022 | 1,034 | 4.7% |
| 🇪🇸 ES (Spanish) | 14,069 | 1,266 | 3.9% |

### Key Inferences

1. **English dominates** — 5× more valuable per page than any other language (4,624 views/day)
2. **Mobile ≈ Desktop** — Traffic splits nearly 50-50, enabling device-specific targeting
3. **Chinese has highest uncertainty** — 10.8% null rate, lowest traffic, conservative bidding recommended

---

## 📉 Stationarity Analysis

| Transformation | ADF Statistic | p-value | Stationary? |
|---------------|--------------|---------|-------------|
| Raw series | -22.985 | 0.0000 | ✅ YES |
| Log-transformed | -5.741 | 0.0000 | ✅ YES |
| Log + 1st difference | -10.249 | 0.0000 | ✅ YES |

**Recommended:** `d = 1` (first differencing on log-transformed series)

### Decomposition (Additive, Period=7)

| Component | Captures | AdEase Insight |
|-----------|---------|---------------|
| **Trend** | Long-run drift | Growing/declining page audiences |
| **Seasonal** | Weekly pattern (period=7) | Mid-week peaks for reference pages |
| **Residual** | Unexplained noise | Event spikes → campaign variable |

---

## 🧠 Modeling Approaches

### 1️⃣ ARIMA(1, 1, 1)
- Grid search over p ∈ {0,1,2}, d=1, q ∈ {0,1,2} using AIC
- Best order: **(1, 1, 1)** — consistent with ACF/PACF analysis

### 2️⃣ SARIMAX(1,1,1)(1,0,1,7)
- Adds seasonal components at period s=7 (weekly)
- Campaign exogenous variable for English pages

### 3️⃣ Facebook Prophet
- `weekly_seasonality=True`, `yearly_seasonality=True`
- `changepoint_prior_scale=0.05` (conservative)
- Campaign as additional regressor for English

---

## 📈 Results — Model Comparison

| Language | ARIMA MAPE | SARIMAX MAPE | Prophet MAPE | 🏆 Best |
|----------|-----------|-------------|-------------|---------|
| 🇺🇸 EN | 18.02% | 19.98% | 29.91% | **ARIMA** |
| 🇩🇪 DE | 56.49% | 55.65% | 34.23% | **Prophet** |
| 🇫🇷 FR | 147.35% | 143.72% | 31.16% | **Prophet** |
| 🇯🇵 JA | 31.22% | 22.73% | 27.48% | **SARIMAX** |
| 🇨🇳 ZH | 110.48% | 111.83% | 99.70% | **Prophet** |
| 🇷🇺 RU | 10.02% | 10.22% | 12.99% | **ARIMA** |
| 🇪🇸 ES | 127.97% | 108.80% | 26.55% | **Prophet** |

**Key Finding:** Prophet excels on **bursty, non-EN pages**. ARIMA outperforms on **stable, smooth** series (EN, RU).

---

## 📝 Questionnaire Answers

| # | Question | Answer |
|---|----------|--------|
| 1 | Problem statement & extensions? | Forecast 145K Wikipedia page views for ad optimization. Extensions: sentiment-aware, cross-page correlation, real-time bidding, device segmentation |
| 2 | 3 inferences from visualizations? | EN is 5× more valuable; weekly seasonality is universal; ZH has highest null rate & lowest traffic |
| 3 | What does decomposition do? | Splits series into Trend + Seasonal + Residual components |
| 4 | Level of differencing? | **d = 1** on log-transformed series |
| 5 | ARIMA vs SARIMA vs SARIMAX? | ARIMA: no seasonality → SARIMA: + seasonal at period s → SARIMAX: + exogenous variables |
| 6 | Compare views across languages? | EN >> ES/RU > DE/JA > FR > ZH. Priority: EN → ES/RU → DE/JA → FR → ZH |
| 7 | Methods other than grid search? | Auto-ARIMA, Bayesian Optimization (Optuna), AIC/BIC sweep, Rolling-window CV, STL+ETS |

---

## 💼 Business Recommendations

| # | Finding | Recommendation |
|---|---------|---------------|
| 1 | English is 5× higher traffic | Allocate majority of client ad budget to EN Wikipedia pages |
| 2 | Weekly seasonality in all languages | Schedule campaigns mid-week (Tue–Thu) for reference pages; weekends for entertainment |
| 3 | Prophet outperforms for bursty pages | Use model-selection pipeline: run both, serve lower-MAPE model |
| 4 | Campaign exog improves EN forecasting | Integrate event calendars as exogenous regressors across all languages |
| 5 | ZH and FR highest uncertainty | Use wider confidence intervals and conservative bids |
| 6 | ES and RU punch above their weight | Good secondary markets — higher hit-rate per placement than DE or FR |

---

## 🛠️ Tools & Technologies

| Category | Tools |
|----------|-------|
| **Language** | Python 3.11 |
| **Data Analysis** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Time Series** | Statsmodels (ARIMA, SARIMAX), Facebook Prophet |
| **ML** | scikit-learn (MAPE, metrics) |
| **Statistical Tests** | ADF Test, ACF/PACF |
| **Notebook** | Jupyter Notebook |

---

## 📁 Project Structure

```
AdEase-TimeSeries-Forecasting/
│
├── 📓 AdEase_TimeSeries_Forecasting.ipynb   # Main analysis notebook
├── 📄 AdEase_TimeSeries_Forecasting.py      # Python script version
├── 📋 requirements.txt                      # Dependencies
├── 📝 README.md                             # This file
├── 🚫 .gitignore
│
├── 📂 data/
│   ├── train_1.csv                          # 145K pages × 550 days
│   └── Exog_Campaign_eng.csv                # Campaign flag
│
└── 📂 images/                               # Saved visualizations
```

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/PritamPalit-official/AdEase-TimeSeries-Forecasting.git
cd AdEase-TimeSeries-Forecasting

# Download the dataset (train_1.csv is 278MB, not included in repo)
# Download from: https://drive.google.com/drive/folders/1mdgQscjqnCtdg7LGItomyK0abN6lcHBb
# Place train_1.csv in the data/ folder

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook AdEase_TimeSeries_Forecasting.ipynb
```

---

## 🛠️ Development & Testing

To maintain production-ready code quality, this repository includes dev dependencies, unit testing configurations, and automated CI pipelines:

### 📦 Setup Developer Dependencies
Install the required development and testing packages:
```bash
pip install -r requirements-dev.txt
```

### 🧪 Run Unit Tests Locally
Run the test suite using Python's built-in `unittest` runner:
```bash
python -m unittest discover -s tests -p "test_*.py"
```

### ⚙️ Continuous Integration (CI)
A GitHub Actions workflow is configured in `.github/workflows/ci.yml`. On every `push` and `pull_request` to the repository, it automatically:
1. Provisions an Ubuntu runner with Python 3.10.
2. Installs dependencies from both `requirements.txt` and `requirements-dev.txt`.
3. Runs the test suite to verify code integrity and prevent regressions.

---

## 👤 Author

<div align="center">

**Pritam Palit**

*Data Analyst | Time Series Forecasting | Business Intelligence*

[![GitHub](https://img.shields.io/badge/GitHub-PritamPalit--official-181717?style=for-the-badge&logo=github)](https://github.com/PritamPalit-official)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Pritam_Palit-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/pritam-palit-77b2071b4/)

</div>

---

<div align="center">
⭐ **If you found this project helpful, please give it a star!** ⭐
</div>
