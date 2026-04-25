# ⬡ Retail Sales Intelligence System

> **A production-grade ML analytics platform built on the UCI Online Retail dataset.**  
> End-to-end pipeline: data ingestion → cleaning → feature engineering → EDA → RFM segmentation → predictive modelling → premium interactive dashboard.

---

## 📐 Architecture Overview

```
retail_intelligence.py          app.py
┌─────────────────────────┐    ┌──────────────────────────────┐
│  DataLoader             │    │  Tab 1 · Sales Prediction    │
│  DataCleaner            │ ──▶│  Tab 2 · Insights Dashboard  │
│  FeatureEngineer        │    │  Tab 3 · RFM Segmentation    │
│  DescriptiveAnalytics   │    │  Tab 4 · Business Recs       │
│  EDA                    │    └──────────────────────────────┘
│  RFMSegmentation        │          ▲
│  ParetoAnalysis         │    outputs/
│  PredictiveModel        │    ├── retail_model.pkl
│  BusinessIntelligence   │    ├── processed_retail.csv
│  RetailIntelligencePipe │    ├── rfm_segments.csv
└─────────────────────────┘    └── pareto_products.csv
```

---

## 🛠 Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.10+ | Core runtime |
| **Data Wrangling** | Pandas 2.x, NumPy | Cleaning, feature engineering, aggregations |
| **Machine Learning** | Scikit-Learn 1.3+ | Modelling, GridSearchCV, metrics |
| **Model Persistence** | Joblib | Saving / loading trained models (.pkl) |
| **Static Visualisation** | Matplotlib 3.7+, Seaborn 0.12+ | Charts saved to disk (PNG) |
| **Interactive Visualisation** | Plotly 5.15+ | Interactive HTML charts, Gradio embeds |
| **Dashboard UI** | Gradio 4.x (Blocks API) | Web-based analytics interface |
| **Excel Parsing** | openpyxl, xlrd | UCI .xlsx dataset loading |
| **Environment** | Google Colab / local Python | Dual compatibility |

---

## 🗂 Project Structure

```
retail-intelligence/
│
├── retail_intelligence.py   # Core ML pipeline
├── app.py                   # Gradio dashboard
├── requirements.txt         # Python dependencies
├── README.md                # This file
│
├── outputs/                 # Auto-created at runtime
│   ├── retail_model.pkl     # Trained Random Forest model
│   ├── processed_retail.csv # Cleaned + engineered dataset
│   ├── rfm_segments.csv     # RFM customer scores
│   └── pareto_products.csv  # Revenue-ranked product list
│
└── charts/                  # Auto-created at runtime
    ├── revenue_dist.png / .html
    ├── boxplots.png
    ├── top_products.png / .html
    ├── monthly_trend.png / .html
    ├── country_sales.png / .html
    ├── correlation_heatmap.png / .html
    ├── rfm_segments.png / .html
    ├── pareto.png
    └── feature_importance.png
```

---

## ⚡ Quick Start

### Option A — Google Colab (Recommended)

```python
# 1. Upload files to Colab
# 2. Install dependencies
!pip install -r requirements.txt

# 3. Run the ML pipeline (triggers file upload dialog)
%run retail_intelligence.py

# 4. Launch the dashboard
%run app.py
```

### Option B — Local Python

```bash
# Clone / download the project
git clone <repo-url>
cd retail-intelligence

# Create virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run pipeline (pass your CSV/XLSX path)
python retail_intelligence.py

# Launch dashboard
python app.py
# → Opens at http://localhost:7860
```

---

## 📊 Dataset

**UCI Online Retail Dataset**  
Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/online+retail)

| Field | Description |
|---|---|
| `InvoiceNo` | Unique invoice identifier (prefix 'C' = cancellation) |
| `StockCode` | Product/item code |
| `Description` | Product name |
| `Quantity` | Units per transaction |
| `InvoiceDate` | Transaction timestamp |
| `UnitPrice` | Price per unit (GBP) |
| `CustomerID` | Unique customer identifier |
| `Country` | Customer country |

**Scope**: ~541,000 transactions, 38 countries, Dec 2010 – Dec 2011.

---

## 🔬 Methodology

### 1. Data Cleaning
A multi-step filtering pipeline removes noise before any analysis:

- **Cancellation removal**: invoices starting with `C` represent returns, not sales.
- **Non-positive filtering**: negative/zero `Quantity` or `UnitPrice` indicate errors or adjustments.
- **Missing CustomerID**: anonymous transactions are excluded for customer-level analytics.
- **Deduplication**: exact row duplicates removed.
- **Type coercion**: `InvoiceDate` → `datetime64`; `CustomerID` → `int`; text fields normalised to UPPERCASE.

> **Significance**: Dirty data directly corrupts model training and BI metrics. This step is non-negotiable in production.

---

### 2. Feature Engineering
Raw transactional columns are transformed into analytics-ready signals:

| Feature | Formula / Logic | Why It Matters |
|---|---|---|
| `Revenue` | `Quantity × UnitPrice` | Primary KPI for all downstream analysis |
| `Year / Month / Day / Hour` | datetime extraction | Captures seasonality patterns |
| `Weekday` | `dt.dayofweek` | Identifies peak trading days |
| `BasketSize` | items per InvoiceNo | Proxy for customer intent / order complexity |
| `TotalSpend` | sum(Revenue) per CustomerID | Customer lifetime value proxy |
| `PurchaseFrequency` | nunique(InvoiceNo) per CustomerID | Loyalty signal |
| `AvgOrderValue` | mean(Revenue) per CustomerID | Segment differentiation |

> **Significance**: Feature engineering is where domain knowledge is encoded into the model. These derived features routinely contribute more predictive power than raw columns.

---

### 3. Descriptive Analytics
For each key numeric column (`Revenue`, `Quantity`, `UnitPrice`), we compute:
- **Central tendency**: mean, median, mode
- **Spread**: standard deviation, IQR
- **Five-number summary**: min, Q1, median, Q3, max
- **Expected value**: E[X] = Σ(xᵢ · P(xᵢ)) — treated as the discrete uniform probability

> **Significance**: Before modelling, you must understand the distributional shape to choose appropriate algorithms and detect anomalies.

---

### 4. Exploratory Data Analysis (EDA)
Six chart types generated in both interactive (Plotly HTML) and static (Matplotlib PNG) formats:

| Chart | Insight Provided |
|---|---|
| Revenue Distribution (histogram + violin) | Skewness, outlier prevalence |
| Boxplots | Outlier quantification per variable |
| Top 10 Products (horizontal bar) | Pareto-driven focus items |
| Monthly Trend (line + fill) | Seasonality, growth trajectory |
| Country Sales (bar) | Geographic revenue concentration |
| Correlation Heatmap | Inter-feature relationships for modelling |

> **Significance**: EDA is the discovery phase — it validates assumptions, uncovers patterns, and guides which features to include in predictive models.

---

### 5. RFM Segmentation
A classic CRM framework scoring each customer on three axes (quintile-scaled 1–5):

| Dimension | Definition | Business Meaning |
|---|---|---|
| **Recency (R)** | Days since last purchase | Higher R = more recent = more engaged |
| **Frequency (F)** | Number of unique orders | Higher F = more loyal |
| **Monetary (M)** | Total spend | Higher M = more valuable |

**Composite Score**: R + F + M (3–15 range)

**Segment Assignment**:
| Segment | Rule | Action |
|---|---|---|
| Champions | R≥4, F≥4 | Reward, upsell, referral programs |
| Loyal Customers | R≥3, F≥3 | Retain, grow basket size |
| At Risk | R≤2 | Win-back campaigns within 30 days |
| Low Value | default | Review acquisition cost |

> **Significance**: RFM is the industry-standard customer analytics framework used across retail, e-commerce, and banking. It translates transaction data into actionable customer strategy.

---

### 6. Pareto Analysis (80/20 Rule)
Products are ranked by cumulative revenue contribution. The chart identifies the ~20% of SKUs that generate ~80% of revenue.

> **Significance**: Enables inventory rationalisation — stock the top 20%, discontinue the bottom 20%, review the middle 60%.

---

### 7. Predictive Modelling

Three models trained on `[Quantity, UnitPrice, Month, Hour, BasketSize, Country_Encoded]` → predict `Revenue`:

| Model | Method | Role |
|---|---|---|
| **Linear Regression** | OLS closed-form | Baseline; tests linear signal |
| **Random Forest** | Ensemble of decision trees + GridSearchCV | Production model |
| **Gradient Boosting** | Sequential boosted trees | Stretch / comparison |

**Hyperparameter Tuning (Random Forest)**:
```python
param_grid = {
    "n_estimators":      [100, 200],
    "max_depth":         [8, 15],
    "min_samples_split": [5, 10],
}
GridSearchCV(cv=3, scoring="neg_mean_squared_error")
```

**Evaluation Metrics**:
- **MAE** (Mean Absolute Error) — average absolute prediction error in £
- **RMSE** (Root Mean Squared Error) — penalises large errors more heavily
- **R²** (Coefficient of Determination) — proportion of variance explained (1.0 = perfect)

> **Significance**: Random Forests handle non-linear relationships, categorical encodings, and outlier robustness far better than linear models on real-world retail data.

---

### 8. Model Explainability
Feature importance scores from the trained Random Forest are plotted, revealing which variables most influence revenue predictions.

> **Significance**: Explainability builds stakeholder trust and guides future data collection priorities.

---

## 🖥 Dashboard Tabs

| Tab | Features |
|---|---|
| **🔮 Sales Prediction** | Real-time revenue forecast with gauge chart, confidence level, order tier |
| **📈 Insights Dashboard** | Top products, monthly trend, revenue distribution, country map |
| **👥 Customer Segmentation** | RFM donut + bar charts, statistical summary table |
| **💡 Business Recommendations** | Executive report, Pareto chart, revenue heatmap, strategic actions |

---

## 📁 Output Files

| File | Description |
|---|---|
| `outputs/retail_model.pkl` | Serialised best-performing model (joblib) |
| `outputs/processed_retail.csv` | Cleaned + engineered dataset ready for re-use |
| `outputs/rfm_segments.csv` | Per-customer RFM scores and segment labels |
| `outputs/pareto_products.csv` | Revenue-ranked products with cumulative percentages |
| `charts/*.png` | Static matplotlib charts (shareable, embeddable) |
| `charts/*.html` | Interactive Plotly charts (open in any browser) |

---

## 🔐 Design Decisions

- **OOP Architecture**: Each analytical concern is a separate class, enabling testing, extension, and reuse.
- **Lazy Asset Loading** (`AssetLoader`): Dashboard reads cached files rather than re-running the pipeline on every request — critical for Colab's memory limits.
- **99th Percentile Capping**: Extreme revenue outliers are removed during model training to prevent distortion, while being preserved in EDA for business insight.
- **Dual-Format Charts**: Every chart is saved as both a static PNG (reproducibility) and interactive HTML (exploration). Plotly versions are embedded directly in Gradio.
- **Gradio Blocks API**: Used over the simple `Interface` API to achieve multi-tab layout, custom CSS injection, mixed component types, and event chaining.

---

## 👤 Author Notes

This project demonstrates a complete data science workflow — from raw transactional data to a deployed interactive dashboard — following industry conventions:

- Separation of concerns (pipeline vs UI)
- Logging at every stage for observability
- Model serialisation for deployment
- Business-oriented output (not just accuracy metrics)
- Mobile-responsive, dark-themed UI

---

*Retail Intelligence System · UCI Online Retail Dataset · scikit-learn + Gradio*
