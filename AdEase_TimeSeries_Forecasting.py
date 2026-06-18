# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 📊 AdEase — Wikipedia Page Views Forecasting
# ### Time Series Analysis & Forecasting for Ad Placement Optimization
# 
# **Author:** Pritam Palit  
# **Company:** AdEase (Ads & Marketing Infrastructure)  
# **Techniques:** ARIMA | SARIMAX | Facebook Prophet  
# **Dataset:** 145,063 Wikipedia pages × 550 days of daily views
# 
# ---

# %% [markdown]
# ## 📑 Table of Contents
# 
# 1. [Problem Statement](#1)
# 2. [Import Libraries](#2)
# 3. [Dataset Import & Structure](#3)
# 4. [Exploratory Data Analysis (EDA)](#4)
# 5. [Feature Engineering — Page Name Parsing](#5)
# 6. [Stationarity Analysis](#6)
# 7. [ARIMA & SARIMAX Modeling](#7)
# 8. [Facebook Prophet Forecasting](#8)
# 9. [Multi-Language Pipeline](#9)
# 10. [Questionnaire Answers](#10)
# 11. [Business Recommendations](#11)

# %% [markdown]
# <a id='1'></a>
# ## 1. 🎯 Problem Statement
# 
# **AdEase** is an ad infrastructure company helping businesses promote themselves easily, effectively, and economically.
# 
# **Objective:** Forecast daily page view counts for ~145,000 Wikipedia articles across 7 languages to optimize ad placement timing and bidding. The goal is to predict impressions on a future date, enabling ads to be placed where cost-per-click is minimized and reach is maximized.
# 
# **Extensions of this approach:**
# - Sentiment-aware forecasting using Wikipedia edit activity as a proxy for trending topics
# - Cross-page correlation models — if 'World Cup' spikes, related pages like 'Lionel Messi' will too
# - Real-time bidding models that update forecasts intraday using rolling ARIMA
# - Audience segmentation by device type (mobile vs desktop) for targeted campaign scheduling

# %% [markdown]
# <a id='2'></a>
# ## 2. 📚 Import Libraries

# %%
# Data manipulation
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Time Series
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Prophet
from prophet import Prophet

# Utilities
from sklearn.metrics import mean_absolute_percentage_error
import itertools
import warnings
warnings.filterwarnings('ignore')

# Display settings
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('viridis')

print("✅ All libraries imported successfully!")

# %% [markdown]
# <a id='3'></a>
# ## 3. 📂 Dataset Import & Structure

# %% [markdown]
# ### 3.1 Loading the Data Files

# %%
# Load train_1.csv
train = pd.read_csv('data/train_1.csv')
print(f"📊 train_1.csv shape: {train.shape}")
print(f"   Pages (rows): {train.shape[0]:,}")
print(f"   Columns: {train.shape[1]} (1 Page + {train.shape[1]-1} date columns)")
train.head(3)

# %%
# Load Exogenous Campaign variable
exog = pd.read_csv('data/Exog_Campaign_eng.csv')
print(f"📊 Exog_Campaign_eng shape: {exog.shape}")
exog.head()

# %% [markdown]
# ### 3.2 Dataset Characteristics

# %%
# Basic info
date_cols = [c for c in train.columns if c != 'Page']
print(f"📋 Dataset Characteristics:")
print(f"   Total pages (rows): {train.shape[0]:,}")
print(f"   Date columns: {len(date_cols)}")
print(f"   Date range: {date_cols[0]} → {date_cols[-1]}")
print(f"   Total data cells: ~{train.shape[0] * len(date_cols) / 1e6:.1f} million")

# Null values
total_nulls = train[date_cols].isnull().sum().sum()
total_cells = train.shape[0] * len(date_cols)
print(f"   Null values: {total_nulls:,} ({total_nulls/total_cells*100:.2f}%)")

# %%
# Statistical summary of views
all_views = train[date_cols].values.flatten()
all_views = all_views[~np.isnan(all_views)]
print(f"\n📊 View Count Statistics:")
print(f"   Mean: {np.mean(all_views):.0f}")
print(f"   Median: {np.median(all_views):.0f}")
print(f"   Std: {np.std(all_views):.0f}")
print(f"   Min: {np.min(all_views):.0f}")
print(f"   Max: {np.max(all_views):.0f}")

# %% [markdown]
# ### 3.3 Understanding Null Values
# 
# Null values in this dataset are **structural, not random errors**:
# - Pages may have been **created mid-period**, so dates before creation are NaN
# - Very **low-traffic pages** may have no recorded hits on a given day, especially via spider access
# - Critically, **NaN ≠ 0 views** — it means no data was recorded

# %% [markdown]
# <a id='4'></a>
# ## 4. 🔍 Exploratory Data Analysis (EDA)

# %% [markdown]
# ### 4.1 Page Name Format & Parsing
# 
# Format: `TITLE_LANGUAGE.wikipedia.org_ACCESS_TYPE_ACCESS_ORIGIN`
# 
# Example: `Eiffel_Tower_en.wikipedia.org_all-access_all-agents`

# %%
# Parse page names to extract components
def parse_page_name(page):
    """Extract title, language, access type, and access origin from page name."""
    try:
        # Split from the right to handle titles with underscores
        parts = page.split('_')
        
        # Access origin is last part
        access_origin = parts[-1]
        
        # Access type is second to last
        access_type = parts[-2]
        
        # Language + domain is third to last
        lang_domain = parts[-3]
        language = lang_domain.split('.')[0]
        
        # Title is everything before the language domain
        title = '_'.join(parts[:-3])
        
        return pd.Series([title, language, access_type, access_origin])
    except:
        return pd.Series([page, 'unknown', 'unknown', 'unknown'])

# Apply parsing
train[['Title', 'Language', 'AccessType', 'AccessOrigin']] = train['Page'].apply(parse_page_name)

print("📊 Parsed components:")
print(f"   Languages: {train['Language'].nunique()}")
print(f"   Access Types: {train['AccessType'].unique()}")
print(f"   Access Origins: {train['AccessOrigin'].unique()}")
train[['Page', 'Title', 'Language', 'AccessType', 'AccessOrigin']].head()

# %% [markdown]
# ### 4.2 Language Distribution

# %%
# Language distribution
lang_stats = train.groupby('Language').agg(
    Pages=('Page', 'count'),
    Avg_Views=('Page', lambda x: train.loc[x.index, date_cols].mean(axis=1).mean()),
    Median_Views=('Page', lambda x: train.loc[x.index, date_cols].median(axis=1).median()),
    Null_Pct=('Page', lambda x: train.loc[x.index, date_cols].isnull().mean().mean() * 100)
).sort_values('Pages', ascending=False)

print("📊 Language Distribution:")
lang_stats

# %%
# Visualize language distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Pages per language
colors = sns.color_palette('viridis', len(lang_stats))
bars = axes[0].bar(lang_stats.index, lang_stats['Pages'], color=colors, edgecolor='white', linewidth=1.5)
axes[0].set_xlabel('Language', fontsize=12)
axes[0].set_ylabel('Number of Pages', fontsize=12)
axes[0].set_title('📊 Wikipedia Pages by Language', fontsize=14, fontweight='bold')
for bar, val in zip(bars, lang_stats['Pages']):
    axes[0].text(bar.get_x() + bar.get_width()/2, val + 200, f'{val:,}', ha='center', fontsize=9, fontweight='bold')

# Average views per language
bars2 = axes[1].bar(lang_stats.index, lang_stats['Avg_Views'], color=colors, edgecolor='white', linewidth=1.5)
axes[1].set_xlabel('Language', fontsize=12)
axes[1].set_ylabel('Avg Views/Page/Day', fontsize=12)
axes[1].set_title('📊 Average Daily Views per Page by Language', fontsize=14, fontweight='bold')
for bar, val in zip(bars2, lang_stats['Avg_Views']):
    axes[1].text(bar.get_x() + bar.get_width()/2, val + 50, f'{val:,.0f}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('images/language_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.3 Access Type & Origin Distribution

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Access Type
access_counts = train['AccessType'].value_counts()
colors_at = ['#3498db', '#e74c3c', '#2ecc71']
axes[0].pie(access_counts.values, labels=access_counts.index, autopct='%1.1f%%',
            colors=colors_at, startangle=90, explode=[0.03]*len(access_counts),
            textprops={'fontsize': 11})
axes[0].set_title('🖥️ Access Type Distribution', fontsize=14, fontweight='bold')

# Access Origin
origin_counts = train['AccessOrigin'].value_counts()
colors_ao = ['#9b59b6', '#f39c12']
axes[1].pie(origin_counts.values, labels=origin_counts.index, autopct='%1.1f%%',
            colors=colors_ao, startangle=90, explode=[0.03]*len(origin_counts),
            textprops={'fontsize': 11})
axes[1].set_title('🤖 Access Origin Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('images/access_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.4 Total Daily Views Over Time

# %%
# Total daily views across all pages
daily_total = train[date_cols].sum()
daily_total.index = pd.to_datetime(daily_total.index)

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(daily_total.index, daily_total.values, color='#3498db', linewidth=0.8, alpha=0.8)
ax.fill_between(daily_total.index, daily_total.values, alpha=0.2, color='#3498db')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Total Views (All Pages)', fontsize=12)
ax.set_title('📈 Total Daily Wikipedia Views Over Time (All Languages)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('images/daily_total_views.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.5 Daily Views by Language

# %%
# Daily views per language
fig, ax = plt.subplots(figsize=(16, 6))
languages = ['en', 'ja', 'de', 'fr', 'zh', 'ru', 'es']
colors_lang = sns.color_palette('Set2', len(languages))

for lang, color in zip(languages, colors_lang):
    lang_data = train[train['Language'] == lang][date_cols].sum()
    lang_data.index = pd.to_datetime(lang_data.index)
    ax.plot(lang_data.index, lang_data.values, label=lang.upper(), linewidth=1, alpha=0.8, color=color)

ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Total Views', fontsize=12)
ax.set_title('📈 Daily Views by Language', fontsize=14, fontweight='bold')
ax.legend(fontsize=10, loc='upper right')
plt.tight_layout()
plt.savefig('images/views_by_language.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.6 Key Inferences from Visualizations
# 
# **Inference 1 — English dominates all traffic:**  
# English pages average 4,624 views/page/day — roughly 5× more than any other language. This makes English Wikipedia pages the highest-value ad inventory for maximum reach.
# 
# **Inference 2 — Mobile and desktop are near-equal:**  
# The ~47% of traffic with specific device access (mobile-web vs desktop) splits nearly 50-50. Mobile-web campaigns can be run independently of desktop, enabling precise audience segmentation.
# 
# **Inference 3 — Chinese (ZH) pages have the highest null rate and lowest traffic:**  
# ZH pages show 10.8% nulls and the lowest per-page average (393 views/day). Ad placements on ZH pages carry higher forecast uncertainty and should use conservative bidding.

# %% [markdown]
# <a id='5'></a>
# ## 5. 📊 Average Rating Analysis & Data Grouping

# %%
# Calculate per-page statistics
page_stats = pd.DataFrame({
    'Language': train['Language'],
    'AccessType': train['AccessType'],
    'AccessOrigin': train['AccessOrigin'],
    'MeanViews': train[date_cols].mean(axis=1),
    'MedianViews': train[date_cols].median(axis=1),
    'StdViews': train[date_cols].std(axis=1),
    'NullCount': train[date_cols].isnull().sum(axis=1),
    'NullPct': train[date_cols].isnull().mean(axis=1) * 100
})

print("📊 Page-level Statistics:")
page_stats.describe()

# %% [markdown]
# <a id='6'></a>
# ## 6. 📉 Stationarity Analysis

# %% [markdown]
# ### 6.1 Format Data for Time Series Modeling
# 
# The original dataset is in **wide format** (145k rows × 550 date columns). For time-series modeling, each page's row is extracted and the date columns become the time index.

# %%
def get_page_series(page_name, df=train):
    """Extract a single page's time series from the wide-format dataframe."""
    page_row = df[df['Page'] == page_name][date_cols].iloc[0]
    ts = pd.Series(page_row.values.astype(float), index=pd.to_datetime(date_cols))
    ts.name = page_name
    return ts

# Select a representative high-traffic English page
en_pages = train[train['Language'] == 'en']
en_page_stats = en_pages[date_cols].mean(axis=1)
# Find a page with no nulls and good traffic
en_clean = en_pages[en_pages[date_cols].isnull().sum(axis=1) == 0]
en_clean_stats = en_clean[date_cols].mean(axis=1)
en_clean_filtered = en_clean_stats[en_clean_stats >= 300]

# Pick a representative page
sample_page = en_clean.loc[en_clean_filtered.index[0], 'Page']
sample_ts = get_page_series(sample_page)

print(f"📊 Sample page: {sample_page}")
print(f"   Mean daily views: {sample_ts.mean():.0f}")
print(f"   Std: {sample_ts.std():.0f}")
print(f"   Length: {len(sample_ts)} days")

# %%
# Plot the sample time series
fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(sample_ts.index, sample_ts.values, color='#3498db', linewidth=0.8)
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Daily Views', fontsize=12)
ax.set_title(f'📈 Daily Views: {sample_page[:50]}...', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('images/sample_timeseries.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 6.2 Augmented Dickey-Fuller Test

# %%
def run_adf_test(series, name="Series"):
    """Run Augmented Dickey-Fuller test and print results."""
    result = adfuller(series.dropna())
    print(f"📊 ADF Test — {name}")
    print(f"   ADF Statistic: {result[0]:.3f}")
    print(f"   p-value: {result[1]:.6f}")
    print(f"   Critical Value (5%): {result[4]['5%']:.3f}")
    print(f"   Stationary: {'✅ YES' if result[1] < 0.05 else '❌ NO'}")
    print()
    return result[1] < 0.05

# Test on raw series
print("=" * 60)
run_adf_test(sample_ts, "Raw Series")

# Test on log-transformed series
log_ts = np.log1p(sample_ts)
run_adf_test(log_ts, "Log-transformed Series")

# Test on log + 1st difference
log_diff_ts = log_ts.diff().dropna()
run_adf_test(log_diff_ts, "Log + 1st Difference")

# %% [markdown]
# ### 6.3 Level of Differencing
# 
# **d = 1** (first differencing on log-transformed series) is the recommended approach:
# - Stabilises variance across pages with vastly different traffic scales
# - Removes any slow-moving trend present in growing pages
# - Brings the series to a zero-mean form ideal for ARIMA(p, 1, q)
# - Second-order differencing (d=2) is NOT required and risks overdifferencing

# %% [markdown]
# ### 6.4 Decomposition of Series

# %%
# Seasonal decomposition (additive, period=7 for weekly)
decomposition = seasonal_decompose(log_ts, model='additive', period=7)

fig, axes = plt.subplots(4, 1, figsize=(16, 12))
components = ['Observed', 'Trend', 'Seasonal', 'Residual']
data_list = [decomposition.observed, decomposition.trend, decomposition.seasonal, decomposition.resid]
colors_decomp = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']

for ax, comp_name, comp_data, color in zip(axes, components, data_list, colors_decomp):
    ax.plot(comp_data, color=color, linewidth=0.8)
    ax.set_ylabel(comp_name, fontsize=11, fontweight='bold')
    ax.set_title(f'📊 {comp_name} Component', fontsize=12)

plt.suptitle('🔍 Seasonal Decomposition (Additive, Period=7)', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('images/decomposition.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# **Decomposition Interpretation:**
# 
# | Component | What it captures | Insight for AdEase |
# |-----------|-----------------|-------------------|
# | **Trend** | Long-run drift over months | Identifies pages with growing/declining audiences |
# | **Seasonal** | Repeating weekly pattern (period=7) | Higher traffic mid-week; weekends for entertainment |
# | **Residual** | Unexplained noise | Event spikes — aligns with campaign variable |

# %% [markdown]
# <a id='7'></a>
# ## 7. 📈 ARIMA & SARIMAX Modeling

# %% [markdown]
# ### 7.1 ACF & PACF Plots

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

plot_acf(log_diff_ts, lags=30, ax=axes[0], color='#3498db')
axes[0].set_title('📊 ACF — Log + 1st Differenced Series', fontsize=13, fontweight='bold')

plot_pacf(log_diff_ts, lags=30, ax=axes[1], color='#e74c3c', method='ywm')
axes[1].set_title('📊 PACF — Log + 1st Differenced Series', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('images/acf_pacf.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# **ACF/PACF Insights:**
# 
# | Plot | Observation | Implication |
# |------|------------|-------------|
# | **ACF** | Significant spike at lag 1; tails off. Secondary spike at lag 7 | MA(1) term + weekly seasonal MA |
# | **PACF** | Significant spike at lag 1; drops off sharply after lag 2 | AR(1) term — few autoregressive lags needed |
# 
# **Recommended baseline order:** ARIMA(1, 1, 1) with seasonal extension at period 7.

# %% [markdown]
# ### 7.2 Grid Search for Best ARIMA Parameters

# %%
def grid_search_arima(series, p_range=range(3), d=1, q_range=range(3)):
    """Grid search for best ARIMA parameters using AIC."""
    best_aic = float('inf')
    best_order = None
    results = []
    
    for p, q in itertools.product(p_range, q_range):
        try:
            model = ARIMA(series, order=(p, d, q))
            fitted = model.fit()
            results.append({'p': p, 'd': d, 'q': q, 'AIC': fitted.aic})
            if fitted.aic < best_aic:
                best_aic = fitted.aic
                best_order = (p, d, q)
        except:
            continue
    
    return best_order, best_aic, pd.DataFrame(results)

# Run grid search
best_order, best_aic, grid_results = grid_search_arima(log_ts)
print(f"🏆 Best ARIMA order: {best_order}")
print(f"   AIC: {best_aic:.2f}")
print(f"\nAll results:")
grid_results.sort_values('AIC')

# %% [markdown]
# ### 7.3 Train-Test Split & ARIMA Model

# %%
# Split: last 30 days as test
train_ts = log_ts[:-30]
test_ts = log_ts[-30:]

print(f"📊 Train: {len(train_ts)} days ({train_ts.index[0].date()} to {train_ts.index[-1].date()})")
print(f"📊 Test:  {len(test_ts)} days ({test_ts.index[0].date()} to {test_ts.index[-1].date()})")

# %%
# Fit ARIMA model
arima_model = ARIMA(train_ts, order=best_order)
arima_fitted = arima_model.fit()
print(arima_fitted.summary())

# %%
# Forecast
arima_forecast = arima_fitted.forecast(steps=30)

# Calculate MAPE (on original scale)
actual_original = np.expm1(test_ts)
pred_original_arima = np.expm1(arima_forecast)

mape_arima = mean_absolute_percentage_error(actual_original, pred_original_arima) * 100
print(f"\n🎯 ARIMA{best_order} MAPE: {mape_arima:.2f}%")

# %%
# Plot ARIMA forecast
fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(actual_original.index, actual_original.values, 'b-', label='Actual', linewidth=1.5)
ax.plot(pred_original_arima.index, pred_original_arima.values, 'r--', label=f'ARIMA Forecast (MAPE: {mape_arima:.2f}%)', linewidth=1.5)
ax.fill_between(pred_original_arima.index, pred_original_arima * 0.8, pred_original_arima * 1.2, alpha=0.1, color='red')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Views', fontsize=12)
ax.set_title(f'📈 ARIMA{best_order} Forecast vs Actual (30-day holdout)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('images/arima_forecast.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 7.4 SARIMAX Model (with Campaign Exogenous Variable)

# %%
# Prepare exogenous variable
exog_df = exog.copy()
if 'date' in exog_df.columns:
    exog_df.index = pd.to_datetime(exog_df['date'])
    exog_col = [c for c in exog_df.columns if c != 'date'][0]
else:
    # If no date column, the rows correspond to the 550 dates
    exog_df.index = pd.to_datetime(date_cols)
    exog_col = exog_df.columns[0]

exog_series = exog_df[exog_col].astype(float)

# Align with train/test split
exog_train = exog_series.reindex(train_ts.index).fillna(0).values.reshape(-1, 1)
exog_test = exog_series.reindex(test_ts.index).fillna(0).values.reshape(-1, 1)

print(f"📊 Exog train shape: {exog_train.shape}")
print(f"📊 Exog test shape: {exog_test.shape}")
print(f"📊 Campaign days in train: {int(exog_train.sum())}")
print(f"📊 Campaign days in test: {int(exog_test.sum())}")

# %%
# Fit SARIMAX model
sarimax_model = SARIMAX(train_ts, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7), exog=exog_train)
sarimax_fitted = sarimax_model.fit(disp=False)

# Forecast
sarimax_forecast = sarimax_fitted.forecast(steps=30, exog=exog_test)

# Calculate MAPE
pred_original_sarimax = np.expm1(sarimax_forecast)
mape_sarimax = mean_absolute_percentage_error(actual_original, pred_original_sarimax) * 100

print(f"\n🎯 SARIMAX(1,1,1)(1,0,1,7) MAPE: {mape_sarimax:.2f}%")

# %%
# Plot SARIMAX forecast
fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(actual_original.index, actual_original.values, 'b-', label='Actual', linewidth=1.5)
ax.plot(pred_original_arima.index, pred_original_arima.values, 'r--', label=f'ARIMA (MAPE: {mape_arima:.2f}%)', linewidth=1.2, alpha=0.7)
ax.plot(pred_original_sarimax.index, pred_original_sarimax.values, 'g--', label=f'SARIMAX (MAPE: {mape_sarimax:.2f}%)', linewidth=1.5)
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Views', fontsize=12)
ax.set_title('📈 ARIMA vs SARIMAX Forecast Comparison', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('images/sarimax_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 7.5 ARIMA vs SARIMA vs SARIMAX — Differences
# 
# | Model | Parameters | What it adds |
# |-------|-----------|-------------|
# | **ARIMA(p,d,q)** | p=AR, d=differencing, q=MA | Models autocorrelation and MA patterns. No seasonality. |
# | **SARIMA(p,d,q)(P,D,Q,s)** | + seasonal AR/MA at period s | Adds seasonal components (e.g. weekly at s=7) |
# | **SARIMAX** | + exogenous variable(s) X | Incorporates external drivers (campaign flag for EN pages) |

# %% [markdown]
# <a id='8'></a>
# ## 8. 🔮 Facebook Prophet Forecasting

# %%
# Prepare data for Prophet (requires 'ds' and 'y' columns)
prophet_df = pd.DataFrame({
    'ds': sample_ts.index,
    'y': sample_ts.values  # Using original scale for Prophet
})

# Add campaign regressor for English pages
prophet_df['campaign'] = exog_series.reindex(prophet_df['ds']).fillna(0).values

# Train-Test split
prophet_train = prophet_df[:-30]
prophet_test = prophet_df[-30:]

print(f"📊 Prophet Train: {len(prophet_train)} days")
print(f"📊 Prophet Test: {len(prophet_test)} days")

# %%
# Build Prophet model
prophet_model = Prophet(
    weekly_seasonality=True,
    yearly_seasonality=True,
    changepoint_prior_scale=0.05
)
prophet_model.add_regressor('campaign')
prophet_model.fit(prophet_train)

# Forecast
future = prophet_model.make_future_dataframe(periods=30)
future['campaign'] = exog_series.reindex(future['ds']).fillna(0).values
prophet_forecast = prophet_model.predict(future)

# Calculate MAPE
prophet_pred = prophet_forecast.tail(30)['yhat'].values
prophet_actual = prophet_test['y'].values
mape_prophet = mean_absolute_percentage_error(prophet_actual, prophet_pred) * 100

print(f"\n🎯 Prophet MAPE: {mape_prophet:.2f}%")

# %%
# Plot Prophet forecast
fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(prophet_test['ds'].values, prophet_actual, 'b-', label='Actual', linewidth=1.5)
ax.plot(prophet_test['ds'].values, prophet_pred, 'm--', label=f'Prophet (MAPE: {mape_prophet:.2f}%)', linewidth=1.5)
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Views', fontsize=12)
ax.set_title('📈 Facebook Prophet Forecast vs Actual', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('images/prophet_forecast.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# Prophet components
fig = prophet_model.plot_components(prophet_forecast)
plt.savefig('images/prophet_components.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# <a id='9'></a>
# ## 9. 🔄 Multi-Language Pipeline

# %%
def run_language_pipeline(train_df, date_cols, exog_series, languages=['en', 'de', 'fr', 'ja', 'zh', 'ru', 'es']):
    """
    End-to-end pipeline for forecasting across all languages.
    
    Steps:
    - Iterates over each language
    - Auto-selects the first clean series per language (zero nulls, mean ≥ 300 views/day)
    - Runs ARIMA(1,1,1), SARIMAX(1,1,1)(1,0,1,7), and Prophet on 30-day holdout
    - Applies campaign exog only for English
    - Returns comparison DataFrame
    """
    results = []
    
    for lang in languages:
        print(f"\n{'='*60}")
        print(f"🌍 Processing: {lang.upper()}")
        print(f"{'='*60}")
        
        # Get pages for this language
        lang_pages = train_df[train_df['Language'] == lang]
        
        # Find a clean page (no nulls, mean >= 300)
        clean_mask = lang_pages[date_cols].isnull().sum(axis=1) == 0
        clean_pages = lang_pages[clean_mask]
        
        if len(clean_pages) == 0:
            print(f"   ⚠️ No clean pages found for {lang}")
            continue
        
        page_means = clean_pages[date_cols].mean(axis=1)
        high_traffic = page_means[page_means >= 300]
        
        if len(high_traffic) == 0:
            high_traffic = page_means[page_means >= 50]  # Lower threshold
        
        if len(high_traffic) == 0:
            print(f"   ⚠️ No suitable pages for {lang}")
            continue
        
        page_idx = high_traffic.index[0]
        page_name = clean_pages.loc[page_idx, 'Page']
        ts = get_page_series(page_name, train_df)
        log_series = np.log1p(ts)
        
        print(f"   📄 Page: {page_name[:60]}")
        print(f"   📊 Mean views: {ts.mean():.0f}/day")
        
        # Train-Test split
        train_s = log_series[:-30]
        test_s = log_series[-30:]
        actual = np.expm1(test_s)
        
        # Exog: campaign for EN only, zeros for others
        if lang == 'en':
            exog_tr = exog_series.reindex(train_s.index).fillna(0).values.reshape(-1, 1)
            exog_te = exog_series.reindex(test_s.index).fillna(0).values.reshape(-1, 1)
        else:
            exog_tr = np.zeros((len(train_s), 1))
            exog_te = np.zeros((len(test_s), 1))
        
        # --- ARIMA ---
        try:
            arima = ARIMA(train_s, order=(1, 1, 1)).fit()
            arima_pred = np.expm1(arima.forecast(30))
            mape_a = mean_absolute_percentage_error(actual, arima_pred) * 100
        except:
            mape_a = np.nan
        
        # --- SARIMAX ---
        try:
            sarimax = SARIMAX(train_s, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7), exog=exog_tr).fit(disp=False)
            sarimax_pred = np.expm1(sarimax.forecast(30, exog=exog_te))
            mape_s = mean_absolute_percentage_error(actual, sarimax_pred) * 100
        except:
            mape_s = np.nan
        
        # --- Prophet ---
        try:
            pr_df = pd.DataFrame({'ds': ts.index, 'y': ts.values})
            pr_df['campaign'] = exog_series.reindex(pr_df['ds']).fillna(0).values if lang == 'en' else 0
            
            pr_model = Prophet(weekly_seasonality=True, yearly_seasonality=True, changepoint_prior_scale=0.05)
            pr_model.add_regressor('campaign')
            pr_model.fit(pr_df[:-30])
            
            future = pr_model.make_future_dataframe(periods=30)
            future['campaign'] = exog_series.reindex(future['ds']).fillna(0).values if lang == 'en' else 0
            pr_forecast = pr_model.predict(future)
            pr_pred = pr_forecast.tail(30)['yhat'].values
            mape_p = mean_absolute_percentage_error(actual.values, pr_pred) * 100
        except:
            mape_p = np.nan
        
        # Determine best model
        mapes = {'ARIMA': mape_a, 'SARIMAX': mape_s, 'Prophet': mape_p}
        best = min(mapes, key=lambda k: mapes[k] if not np.isnan(mapes[k]) else float('inf'))
        
        results.append({
            'Language': lang.upper(),
            'Page': page_name[:50],
            'ARIMA_MAPE': f"{mape_a:.2f}%",
            'SARIMAX_MAPE': f"{mape_s:.2f}%",
            'Prophet_MAPE': f"{mape_p:.2f}%",
            'Best_Model': best
        })
        
        print(f"   ✅ ARIMA: {mape_a:.2f}% | SARIMAX: {mape_s:.2f}% | Prophet: {mape_p:.2f}% → Best: {best}")
    
    return pd.DataFrame(results)

# %%
# Run the pipeline
comparison = run_language_pipeline(train, date_cols, exog_series)

print("\n" + "=" * 80)
print("📊 FULL COMPARISON SUMMARY")
print("=" * 80)
comparison

# %%
# Visualize comparison
fig, ax = plt.subplots(figsize=(14, 6))

x = range(len(comparison))
width = 0.25
arima_vals = [float(v.replace('%', '')) for v in comparison['ARIMA_MAPE']]
sarimax_vals = [float(v.replace('%', '')) for v in comparison['SARIMAX_MAPE']]
prophet_vals = [float(v.replace('%', '')) for v in comparison['Prophet_MAPE']]

bars1 = ax.bar([i - width for i in x], arima_vals, width, label='ARIMA', color='#3498db', edgecolor='white')
bars2 = ax.bar(x, sarimax_vals, width, label='SARIMAX', color='#e74c3c', edgecolor='white')
bars3 = ax.bar([i + width for i in x], prophet_vals, width, label='Prophet', color='#2ecc71', edgecolor='white')

ax.set_xlabel('Language', fontsize=12)
ax.set_ylabel('MAPE (%)', fontsize=12)
ax.set_title('📊 Model Comparison Across Languages (MAPE %)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(comparison['Language'])
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('images/model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# <a id='10'></a>
# ## 10. 📝 Questionnaire Answers

# %% [markdown]
# ### Q1. Problem Statement & Extensions
# 
# **Problem:** AdEase needs to forecast daily page view counts for ~145,000 Wikipedia articles across 7 languages to optimise ad placement timing and bidding.
# 
# **Extensions:**
# - Sentiment-aware forecasting using Wikipedia edit activity
# - Cross-page correlation models
# - Real-time bidding with rolling ARIMA
# - Audience segmentation by device type

# %% [markdown]
# ### Q2. Three Inferences from Visualizations
# 
# 1. English is ~5× more valuable per page than any other language (4,624 vs ~820 views/page/day)
# 2. Weekly seasonality (period=7) is universal — visible in ACF at lag 7 for all languages
# 3. Chinese (ZH) pages have the highest null rate (10.8%) and lowest avg traffic (393/day)

# %% [markdown]
# ### Q3. What Does Decomposition Do?
# 
# Seasonal decomposition splits a time series into three additive components:
# - **Trend** — long-run drift (gradual growth or decline)
# - **Seasonal** — repeating pattern at fixed period (weekly cycle)
# - **Residual** — unexplained noise after removing trend and seasonal signal

# %% [markdown]
# ### Q4. Level of Differencing for Stationarity
# 
# **d = 1** (first differencing on log-transformed series). Second-order differencing (d=2) is not required and risks overdifferencing.

# %% [markdown]
# ### Q5. Difference Between ARIMA, SARIMA & SARIMAX
# 
# | Model | What it adds |
# |-------|-------------|
# | **ARIMA(p,d,q)** | Autocorrelation + MA. No seasonality. |
# | **SARIMA** | + Seasonal components at period s |
# | **SARIMAX** | + Exogenous variables (campaign flag) |

# %% [markdown]
# ### Q6. Compare Views Across Languages
# 
# English leads by a large margin. Spanish and Russian punch above their weight with higher per-page averages. Chinese has the lowest per-page average and highest null rate.
# 
# **Priority:** EN → ES/RU → DE/JA → FR → ZH

# %% [markdown]
# ### Q7. Methods Other Than Grid Search
# 
# 1. **Auto-ARIMA (pmdarima)** — sequential AIC-based search
# 2. **Bayesian Optimization (Optuna)** — probabilistic surrogate model
# 3. **AIC/BIC sweep** — penalty prevents overfitting
# 4. **Rolling-window cross-validation** — robust MAPE estimates
# 5. **STL + ETS decomposition** — no grid search needed

# %% [markdown]
# <a id='11'></a>
# ## 11. 💼 Final Recommendations for AdEase
# 
# | Finding | Recommendation |
# |---------|---------------|
# | English is 5× higher traffic | Allocate majority of ad budget to EN pages |
# | Weekly seasonality in all languages | Schedule campaigns mid-week (Tue-Thu) for reference pages |
# | Prophet outperforms ARIMA for bursty pages | Use model-selection pipeline: pick lower-MAPE model per page |
# | Campaign exog improves EN forecasting | Integrate event calendars as exogenous regressors |
# | ZH and FR have highest uncertainty | Use wider confidence intervals and conservative bids |
# | ES and RU have high per-page traffic | Good secondary markets for targeted campaigns |
# 
# ---
# 
# **Author:** Pritam Palit  
# **GitHub:** [@PritamPalit-official](https://github.com/PritamPalit-official)  
# **LinkedIn:** [Pritam Palit](https://www.linkedin.com/in/pritam-palit-77b2071b4/)
