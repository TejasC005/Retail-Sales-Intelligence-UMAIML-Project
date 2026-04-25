"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          RETAIL SALES INTELLIGENCE ENGINE  ·  retail_intelligence.py        ║
║          UCI Online Retail Dataset  |  End-to-End ML Pipeline               ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# 1. IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import warnings
import logging
import joblib
import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 2. LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("RetailIntelligence")

# ─────────────────────────────────────────────────────────────────────────────
# 3. CONSTANTS & OUTPUT PATHS
# ─────────────────────────────────────────────────────────────────────────────
CHARTS_DIR   = "charts"
OUTPUTS_DIR  = "outputs"
MODEL_PATH   = os.path.join(OUTPUTS_DIR, "retail_model.pkl")
DATA_PATH    = os.path.join(OUTPUTS_DIR, "processed_retail.csv")
RFM_PATH     = os.path.join(OUTPUTS_DIR, "rfm_segments.csv")
PARETO_PATH  = os.path.join(OUTPUTS_DIR, "pareto_products.csv")

for d in [CHARTS_DIR, OUTPUTS_DIR]:
    os.makedirs(d, exist_ok=True)

PALETTE = ["#00F5D4", "#FE6D73", "#FFCB77", "#1A535C", "#4ECDC4"]
plt.rcParams.update({
    "figure.facecolor": "#0D1117",
    "axes.facecolor":   "#161B22",
    "axes.edgecolor":   "#30363D",
    "axes.labelcolor":  "#C9D1D9",
    "xtick.color":      "#8B949E",
    "ytick.color":      "#8B949E",
    "text.color":       "#C9D1D9",
    "grid.color":       "#21262D",
    "grid.linewidth":   0.6,
    "font.family":      "DejaVu Sans",
})


# ─────────────────────────────────────────────────────────────────────────────
# 4. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
class DataLoader:
    """Handles dataset ingestion from multiple sources (Colab, local, URL)."""

    @staticmethod
    def load(path: str | None = None) -> pd.DataFrame:
        """
        Load the UCI Online Retail dataset.
        If `path` is None, attempts to use Colab file upload.
        Falls back to downloading the public dataset.
        """
        if path and os.path.exists(path):
            log.info("Loading dataset from: %s", path)
            df = DataLoader._read_file(path)
        else:
            try:
                from google.colab import files
                log.info("Colab detected — launching upload dialog …")
                uploaded = files.upload()
                fname = next(iter(uploaded))
                df = DataLoader._read_file(fname)
            except (ImportError, StopIteration):
                log.warning("Colab not detected. Downloading sample UCI dataset …")
                url = (
                    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
                    "00352/Online%20Retail.xlsx"
                )
                df = pd.read_excel(url)

        log.info("Dataset loaded  →  shape: %s", df.shape)
        log.info("Columns: %s", list(df.columns))
        log.info("Dtypes:\n%s", df.dtypes.to_string())
        return df

    @staticmethod
    def _read_file(path: str) -> pd.DataFrame:
        ext = os.path.splitext(path)[-1].lower()
        if ext in (".xlsx", ".xls"):
            return pd.read_excel(path)
        return pd.read_csv(path, encoding="unicode_escape")


# ─────────────────────────────────────────────────────────────────────────────
# 5. DATA CLEANING
# ─────────────────────────────────────────────────────────────────────────────
class DataCleaner:
    """Production-grade data cleaning with detailed logging at each step."""

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        log.info("── Starting Data Cleaning Pipeline ──────────────────────")
        df = df.copy()
        initial_rows = len(df)

        # 5.1 Remove cancelled invoices
        df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
        log.info("After removing cancellations: %d rows", len(df))

        # 5.2 Remove invalid Quantity & UnitPrice
        df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
        log.info("After removing non-positive Qty/Price: %d rows", len(df))

        # 5.3 Drop missing CustomerID
        df = df.dropna(subset=["CustomerID"])
        log.info("After dropping missing CustomerIDs: %d rows", len(df))

        # 5.4 Remove duplicates
        before = len(df)
        df = df.drop_duplicates()
        log.info("Removed %d duplicates → %d rows", before - len(df), len(df))

        # 5.5 Parse InvoiceDate
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
        log.info("InvoiceDate parsed as datetime")

        # 5.6 Normalise string fields
        df["Description"] = df["Description"].str.strip().str.upper()
        df["Country"]     = df["Country"].str.strip().str.upper()
        df["CustomerID"]  = df["CustomerID"].astype(int)

        rows_removed = initial_rows - len(df)
        log.info(
            "Cleaning complete.  Removed %d rows (%.1f%%).  Final shape: %s",
            rows_removed,
            rows_removed / initial_rows * 100,
            df.shape,
        )
        return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
class FeatureEngineer:
    """Creates revenue, time, basket, and customer-level features."""

    def engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        log.info("── Feature Engineering ──────────────────────────────────")
        df = df.copy()

        # Revenue
        df["Revenue"] = df["Quantity"] * df["UnitPrice"]

        # Time features
        df["Year"]    = df["InvoiceDate"].dt.year
        df["Month"]   = df["InvoiceDate"].dt.month
        df["Day"]     = df["InvoiceDate"].dt.day
        df["Hour"]    = df["InvoiceDate"].dt.hour
        df["Weekday"] = df["InvoiceDate"].dt.dayofweek  # 0=Mon

        # Basket size per invoice
        basket = (
            df.groupby("InvoiceNo")["Quantity"]
            .sum()
            .rename("BasketSize")
            .reset_index()
        )
        df = df.merge(basket, on="InvoiceNo", how="left")

        # Customer-level aggregates
        cust = df.groupby("CustomerID").agg(
            TotalSpend=("Revenue", "sum"),
            PurchaseFrequency=("InvoiceNo", "nunique"),
            AvgOrderValue=("Revenue", "mean"),
        ).reset_index()
        df = df.merge(cust, on="CustomerID", how="left")

        log.info(
            "New features added: %s",
            ["Revenue","Year","Month","Day","Hour","Weekday",
             "BasketSize","TotalSpend","PurchaseFrequency","AvgOrderValue"],
        )
        log.info("Shape after engineering: %s", df.shape)
        return df


# ─────────────────────────────────────────────────────────────────────────────
# 7. DESCRIPTIVE ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
class DescriptiveAnalytics:
    """Compute and print statistical summaries."""

    def summarise(self, df: pd.DataFrame) -> dict:
        log.info("── Descriptive Analytics ────────────────────────────────")
        stats = {}
        for col in ["Revenue", "Quantity", "UnitPrice"]:
            s = df[col]
            stats[col] = {
                "mean":   s.mean(),
                "median": s.median(),
                "mode":   s.mode()[0],
                "std":    s.std(),
                "min":    s.min(),
                "25%":    s.quantile(0.25),
                "75%":    s.quantile(0.75),
                "max":    s.max(),
                "expected_value": (s * (1 / len(s))).sum(),  # E[X] discrete
            }
        for col, v in stats.items():
            print(f"\n{'─'*50}")
            print(f"  {col} Statistics")
            print(f"{'─'*50}")
            for k, val in v.items():
                print(f"  {k:<20}: {val:>15.4f}")
        return stats


# ─────────────────────────────────────────────────────────────────────────────
# 8. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
class EDA:
    """Generate advanced EDA charts saved to disk and returned as Plotly figs."""

    def run_all(self, df: pd.DataFrame) -> dict:
        log.info("── EDA Visualisations ───────────────────────────────────")
        figs = {}
        figs["revenue_dist"]   = self.revenue_distribution(df)
        figs["boxplots"]       = self.boxplots(df)
        figs["top_products"]   = self.top_products(df)
        figs["monthly_trend"]  = self.monthly_trend(df)
        figs["country_sales"]  = self.country_sales(df)
        figs["heatmap"]        = self.correlation_heatmap(df)
        log.info("All EDA charts generated and saved to '%s/'", CHARTS_DIR)
        return figs

    # ── Revenue Distribution ──────────────────────────────────────────────
    def revenue_distribution(self, df: pd.DataFrame):
        sample = df[df["Revenue"] < df["Revenue"].quantile(0.99)]
        fig = px.histogram(
            sample, x="Revenue", nbins=80,
            title="Revenue Distribution (99th pct cap)",
            color_discrete_sequence=["#00F5D4"],
            template="plotly_dark",
            marginal="violin",
        )
        fig.update_layout(bargap=0.05)
        fig.write_html(os.path.join(CHARTS_DIR, "revenue_dist.html"))

        # Matplotlib static
        fig2, ax = plt.subplots(figsize=(10, 4))
        ax.hist(sample["Revenue"], bins=80, color="#00F5D4", alpha=0.8, edgecolor="none")
        ax.set_title("Revenue Distribution", fontsize=13, color="#E6EDF3")
        ax.set_xlabel("Revenue (£)")
        plt.tight_layout()
        fig2.savefig(os.path.join(CHARTS_DIR, "revenue_dist.png"), dpi=150)
        plt.close(fig2)
        return fig

    # ── Boxplots ──────────────────────────────────────────────────────────
    def boxplots(self, df: pd.DataFrame):
        cap = df["Revenue"].quantile(0.995)
        fig = px.box(
            df[df["Revenue"] < cap], y="Revenue",
            title="Revenue Boxplot (Outlier Detection)",
            color_discrete_sequence=["#FE6D73"],
            template="plotly_dark",
        )
        fig.write_html(os.path.join(CHARTS_DIR, "boxplot.html"))

        fig2, axes = plt.subplots(1, 3, figsize=(14, 4))
        for ax, col, color in zip(axes, ["Revenue","Quantity","UnitPrice"], PALETTE):
            cap_v = df[col].quantile(0.995)
            ax.boxplot(df[col][df[col] < cap_v], vert=True,
                       patch_artist=True,
                       boxprops=dict(facecolor=color, alpha=0.7))
            ax.set_title(col, color="#E6EDF3")
        plt.tight_layout()
        fig2.savefig(os.path.join(CHARTS_DIR, "boxplots.png"), dpi=150)
        plt.close(fig2)
        return fig

    # ── Top 10 Products ───────────────────────────────────────────────────
    def top_products(self, df: pd.DataFrame):
        top = (
            df.groupby("Description")["Revenue"]
            .sum()
            .nlargest(10)
            .reset_index()
        )
        fig = px.bar(
            top, x="Revenue", y="Description",
            orientation="h",
            title="Top 10 Revenue-Generating Products",
            color="Revenue",
            color_continuous_scale="teal",
            template="plotly_dark",
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        fig.write_html(os.path.join(CHARTS_DIR, "top_products.html"))

        fig2, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(top["Description"], top["Revenue"],
                       color=sns.color_palette("crest", 10))
        ax.invert_yaxis()
        ax.set_title("Top 10 Products by Revenue", fontsize=12, color="#E6EDF3")
        ax.set_xlabel("Revenue (£)")
        for bar in bars:
            ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height()/2,
                    f"£{bar.get_width():,.0f}", va="center", fontsize=7, color="#8B949E")
        plt.tight_layout()
        fig2.savefig(os.path.join(CHARTS_DIR, "top_products.png"), dpi=150)
        plt.close(fig2)
        return fig

    # ── Monthly Trend ─────────────────────────────────────────────────────
    def monthly_trend(self, df: pd.DataFrame):
        monthly = (
            df.groupby(["Year","Month"])["Revenue"]
            .sum()
            .reset_index()
        )
        monthly["Period"] = pd.to_datetime(
            monthly[["Year","Month"]].assign(Day=1)
        )
        monthly.sort_values("Period", inplace=True)

        fig = px.line(
            monthly, x="Period", y="Revenue",
            title="Monthly Revenue Trend",
            markers=True,
            template="plotly_dark",
            color_discrete_sequence=["#FFCB77"],
        )
        fig.update_traces(line_width=2.5)
        fig.write_html(os.path.join(CHARTS_DIR, "monthly_trend.html"))

        fig2, ax = plt.subplots(figsize=(12, 4))
        ax.plot(monthly["Period"], monthly["Revenue"],
                color="#FFCB77", linewidth=2.5, marker="o", markersize=4)
        ax.fill_between(monthly["Period"], monthly["Revenue"],
                        alpha=0.15, color="#FFCB77")
        ax.set_title("Monthly Revenue Trend", fontsize=12, color="#E6EDF3")
        ax.set_xlabel("Month")
        ax.set_ylabel("Revenue (£)")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x/1e3:.0f}K"))
        plt.tight_layout()
        fig2.savefig(os.path.join(CHARTS_DIR, "monthly_trend.png"), dpi=150)
        plt.close(fig2)
        return fig

    # ── Country-Wise Sales ────────────────────────────────────────────────
    def country_sales(self, df: pd.DataFrame):
        cntry = (
            df.groupby("Country")["Revenue"]
            .sum()
            .nlargest(15)
            .reset_index()
        )
        fig = px.bar(
            cntry, x="Country", y="Revenue",
            title="Top 15 Countries by Revenue",
            color="Revenue",
            color_continuous_scale="Viridis",
            template="plotly_dark",
        )
        fig.write_html(os.path.join(CHARTS_DIR, "country_sales.html"))

        fig2, ax = plt.subplots(figsize=(12, 4))
        ax.bar(cntry["Country"], cntry["Revenue"],
               color=sns.color_palette("viridis", len(cntry)))
        ax.set_title("Revenue by Country (Top 15)", fontsize=12, color="#E6EDF3")
        ax.set_xlabel("Country")
        ax.set_ylabel("Revenue (£)")
        plt.xticks(rotation=45, ha="right", fontsize=7)
        plt.tight_layout()
        fig2.savefig(os.path.join(CHARTS_DIR, "country_sales.png"), dpi=150)
        plt.close(fig2)
        return fig

    # ── Correlation Heatmap ───────────────────────────────────────────────
    def correlation_heatmap(self, df: pd.DataFrame):
        num_cols = ["Revenue","Quantity","UnitPrice","BasketSize",
                    "TotalSpend","PurchaseFrequency","AvgOrderValue","Month","Hour"]
        corr = df[num_cols].dropna().corr()

        fig = px.imshow(
            corr, text_auto=".2f",
            title="Feature Correlation Heatmap",
            template="plotly_dark",
            color_continuous_scale="RdBu",
            zmin=-1, zmax=1,
        )
        fig.write_html(os.path.join(CHARTS_DIR, "correlation_heatmap.html"))

        fig2, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    linewidths=0.4, ax=ax, annot_kws={"size": 8})
        ax.set_title("Correlation Heatmap", fontsize=12, color="#E6EDF3")
        plt.tight_layout()
        fig2.savefig(os.path.join(CHARTS_DIR, "correlation_heatmap.png"), dpi=150)
        plt.close(fig2)
        return fig


# ─────────────────────────────────────────────────────────────────────────────
# 9. ADVANCED ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────

# ── 9a. RFM Segmentation ─────────────────────────────────────────────────────
class RFMSegmentation:
    """
    Recency–Frequency–Monetary segmentation scored on a 1–5 scale.
    Segments: Champions | Loyal | At Risk | Low Value
    """
    SEGMENT_MAP = {
        (4, 5): "Champions",
        (3, 5): "Loyal Customers",
        (2, 3): "At Risk",
        (1, 2): "Low Value",
    }

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        log.info("── RFM Segmentation ─────────────────────────────────────")
        snapshot = df["InvoiceDate"].max() + datetime.timedelta(days=1)

        rfm = (
            df.groupby("CustomerID")
            .agg(
                Recency  =("InvoiceDate", lambda x: (snapshot - x.max()).days),
                Frequency=("InvoiceNo",   "nunique"),
                Monetary =("Revenue",     "sum"),
            )
            .reset_index()
        )

        # Score 1–5 using quintiles
        rfm["R_Score"] = pd.qcut(rfm["Recency"],   5, labels=[5,4,3,2,1]).astype(int)
        rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5,
                                  labels=[1,2,3,4,5]).astype(int)
        rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"),  5,
                                  labels=[1,2,3,4,5]).astype(int)
        rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

        # Assign segments
        def segment(row):
            r, f = row["R_Score"], row["F_Score"]
            if r >= 4 and f >= 4:   return "Champions"
            elif r >= 3 and f >= 3: return "Loyal Customers"
            elif r <= 2:            return "At Risk"
            else:                   return "Low Value"

        rfm["Segment"] = rfm.apply(segment, axis=1)

        dist = rfm["Segment"].value_counts()
        log.info("RFM Segment Distribution:\n%s", dist.to_string())

        rfm.to_csv(RFM_PATH, index=False)
        log.info("RFM data saved to '%s'", RFM_PATH)

        self._plot_rfm(rfm)
        return rfm

    def _plot_rfm(self, rfm: pd.DataFrame):
        dist = rfm["Segment"].value_counts().reset_index()
        dist.columns = ["Segment", "Count"]

        fig = px.bar(
            dist, x="Segment", y="Count",
            color="Segment",
            title="Customer RFM Segments",
            template="plotly_dark",
            color_discrete_sequence=PALETTE,
        )
        fig.write_html(os.path.join(CHARTS_DIR, "rfm_segments.html"))

        fig2, ax = plt.subplots(figsize=(8, 4))
        ax.bar(dist["Segment"], dist["Count"],
               color=PALETTE[:len(dist)])
        ax.set_title("Customer RFM Segments", fontsize=12, color="#E6EDF3")
        plt.tight_layout()
        fig2.savefig(os.path.join(CHARTS_DIR, "rfm_segments.png"), dpi=150)
        plt.close(fig2)


# ── 9b. Pareto Analysis ───────────────────────────────────────────────────────
class ParetoAnalysis:
    """Identify the 20% of products driving 80% of revenue."""

    def analyse(self, df: pd.DataFrame) -> pd.DataFrame:
        log.info("── Pareto (80/20) Analysis ──────────────────────────────")
        prod_rev = (
            df.groupby("Description")["Revenue"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        prod_rev["CumulRev"]  = prod_rev["Revenue"].cumsum()
        prod_rev["CumulPct"]  = prod_rev["CumulRev"] / prod_rev["Revenue"].sum() * 100
        prod_rev["ProductRank"] = range(1, len(prod_rev) + 1)

        top80 = prod_rev[prod_rev["CumulPct"] <= 80]
        pct_products = len(top80) / len(prod_rev) * 100
        log.info(
            "Top %.1f%% of products account for 80%% of revenue (%d / %d products)",
            pct_products, len(top80), len(prod_rev),
        )

        prod_rev.to_csv(PARETO_PATH, index=False)
        self._plot_pareto(prod_rev)
        return prod_rev

    def _plot_pareto(self, prod_rev: pd.DataFrame):
        top40 = prod_rev.head(40)
        fig, ax1 = plt.subplots(figsize=(14, 5))
        ax1.bar(top40.index, top40["Revenue"],
                color="#00F5D4", alpha=0.75, label="Revenue")
        ax1.set_xlabel("Product Rank")
        ax1.set_ylabel("Revenue (£)", color="#00F5D4")
        ax1.tick_params(axis="x", labelbottom=False)

        ax2 = ax1.twinx()
        ax2.plot(prod_rev.index, prod_rev["CumulPct"],
                 color="#FE6D73", linewidth=2.5, label="Cumulative %")
        ax2.axhline(80, color="#FFCB77", linestyle="--", linewidth=1.2, label="80% line")
        ax2.set_ylabel("Cumulative Revenue %", color="#FE6D73")
        ax2.set_ylim(0, 105)

        ax1.set_title("Pareto Analysis — Product Revenue Distribution", fontsize=12,
                      color="#E6EDF3")
        fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.88),
                   framealpha=0.3, fontsize=9)
        plt.tight_layout()
        fig.savefig(os.path.join(CHARTS_DIR, "pareto.png"), dpi=150)
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 10. PREDICTIVE MODELLING
# ─────────────────────────────────────────────────────────────────────────────
class PredictiveModel:
    """
    Trains:
      - Linear Regression  (baseline)
      - Random Forest       (with GridSearchCV tuning)
      - Gradient Boosting   (stretch)
    Returns the best model and its metrics.
    """

    FEATURES = ["Quantity", "UnitPrice", "Month", "Hour",
                "BasketSize", "Country_Enc"]
    TARGET   = "Revenue"

    def build_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        le = LabelEncoder()
        df["Country_Enc"] = le.fit_transform(df["Country"].fillna("UNKNOWN"))
        # Cap revenue at 99th percentile for stable training
        cap = df[self.TARGET].quantile(0.99)
        return df[df[self.TARGET] <= cap].dropna(subset=self.FEATURES + [self.TARGET])

    def train(self, df: pd.DataFrame) -> tuple[object, dict]:
        log.info("── Predictive Modelling ─────────────────────────────────")
        df_clean = self.build_dataset(df)
        X = df_clean[self.FEATURES]
        y = df_clean[self.TARGET]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        results = {}

        # ── Baseline: Linear Regression ───────────────────────────────────
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        results["LinearRegression"] = self._evaluate(lr, X_test, y_test, "Linear Regression")

        # ── Random Forest + GridSearch ────────────────────────────────────
        rf_param_grid = {
            "n_estimators":      [100, 200],
            "max_depth":         [8, 15],
            "min_samples_split": [5, 10],
        }
        rf_gs = GridSearchCV(
            RandomForestRegressor(random_state=42, n_jobs=-1),
            rf_param_grid, cv=3,
            scoring="neg_mean_squared_error",
            verbose=0, n_jobs=-1,
        )
        rf_gs.fit(X_train, y_train)
        best_rf = rf_gs.best_estimator_
        log.info("RF best params: %s", rf_gs.best_params_)
        results["RandomForest"] = self._evaluate(best_rf, X_test, y_test, "Random Forest")

        # ── Gradient Boosting ─────────────────────────────────────────────
        gb = GradientBoostingRegressor(
            n_estimators=200, max_depth=5,
            learning_rate=0.05, random_state=42,
        )
        gb.fit(X_train, y_train)
        results["GradientBoosting"] = self._evaluate(gb, X_test, y_test, "Gradient Boosting")

        # ── Select best ───────────────────────────────────────────────────
        best_name = min(results, key=lambda k: results[k]["RMSE"])
        best_model = {"LinearRegression": lr,
                      "RandomForest": best_rf,
                      "GradientBoosting": gb}[best_name]

        log.info("\n  ╔══════════════════════════════════╗")
        log.info("  ║  BEST MODEL: %-20s║", best_name)
        for k, v in results[best_name].items():
            log.info("  ║  %-10s : %-20.4f║", k, v)
        log.info("  ╚══════════════════════════════════╝")

        self._plot_feature_importance(best_rf, "Random Forest")
        self._save_model(best_rf, best_name)
        return best_rf, results

    def _evaluate(self, model, X_test, y_test, name: str) -> dict:
        preds = model.predict(X_test)
        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)
        log.info("  [%s]  MAE=%.4f  RMSE=%.4f  R²=%.4f", name, mae, rmse, r2)
        return {"MAE": mae, "RMSE": rmse, "R2": r2}

    def _plot_feature_importance(self, model, name: str):
        importance = pd.Series(
            model.feature_importances_, index=self.FEATURES
        ).sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(importance.index, importance.values,
               color=sns.color_palette("crest", len(importance)))
        ax.set_title(f"Feature Importance — {name}", fontsize=12, color="#E6EDF3")
        ax.set_ylabel("Importance")
        plt.tight_layout()
        fig.savefig(os.path.join(CHARTS_DIR, "feature_importance.png"), dpi=150)
        plt.close(fig)

    def _save_model(self, model, name: str):
        joblib.dump(model, MODEL_PATH)
        log.info("Model '%s' saved to '%s'", name, MODEL_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# 11. BUSINESS INTELLIGENCE OUTPUT
# ─────────────────────────────────────────────────────────────────────────────
class BusinessIntelligence:
    """Prints a structured BI summary with key insights and recommendations."""

    def report(self, df: pd.DataFrame, rfm: pd.DataFrame, results: dict):
        top_country   = df.groupby("Country")["Revenue"].sum().idxmax()
        top_product   = df.groupby("Description")["Revenue"].sum().idxmax()
        peak_month    = df.groupby("Month")["Revenue"].sum().idxmax()
        total_revenue = df["Revenue"].sum()
        seg_counts    = rfm["Segment"].value_counts()

        print("\n" + "═"*65)
        print("      RETAIL INTELLIGENCE REPORT — BUSINESS INSIGHTS")
        print("═"*65)

        print(f"\n      Total Revenue       : £{total_revenue:>15,.2f}")
        print(f"      Top Market          : {top_country}")
        print(f"      Top Product         : {top_product[:40]}")
        print(f"      Peak Revenue Month  : Month {peak_month}")
        print(f"      Unique Customers    : {rfm['CustomerID'].nunique():,}")

        print("\n  ── Customer Segment Breakdown ──────────────────────")
        for seg, cnt in seg_counts.items():
            pct = cnt / len(rfm) * 100
            bar = "█" * int(pct / 2)
            print(f"  {seg:<20} {bar:<25} {pct:.1f}%")

        print("\n  ── Model Performance ───────────────────────────────")
        for model, metrics in results.items():
            print(f"  {model:<22}  R²={metrics['R2']:.3f}  "
                  f"RMSE=£{metrics['RMSE']:,.2f}  MAE=£{metrics['MAE']:,.2f}")

        print("\n  ── Actionable Recommendations ──────────────────────")
        champions_pct = seg_counts.get("Champions", 0) / len(rfm) * 100
        at_risk_pct   = seg_counts.get("At Risk", 0)   / len(rfm) * 100

        recs = [
            f"Reward your {champions_pct:.1f}% Champion customers with VIP programs.",
            f"Re-engage {at_risk_pct:.1f}% At-Risk customers via targeted email campaigns.",
            f"Focus inventory investment on '{top_product[:35]}...' — top revenue driver.",
            f"Expand marketing in {top_country} — strongest market.",
            f"Prepare promotions for Month {peak_month} — historically peak sales period.",
            "Apply Pareto rule: stock top 20% products to cover ~80% of demand.",
            "Deploy Random Forest model in production for real-time revenue prediction.",
        ]
        for i, rec in enumerate(recs, 1):
            print(f"  {i}. {rec}")

        print("\n" + "═"*65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# 12. PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────
class RetailIntelligencePipeline:
    """
    Top-level orchestrator.  Call `.run(path)` to execute the full pipeline.
    """

    def __init__(self):
        self.loader     = DataLoader()
        self.cleaner    = DataCleaner()
        self.engineer   = FeatureEngineer()
        self.stats      = DescriptiveAnalytics()
        self.eda        = EDA()
        self.rfm        = RFMSegmentation()
        self.pareto     = ParetoAnalysis()
        self.model      = PredictiveModel()
        self.bi         = BusinessIntelligence()

    def run(self, path: str | None = None):
        log.info("╔══════════════════════════════════════════════════════╗")
        log.info("║      RETAIL INTELLIGENCE PIPELINE  — START          ║")
        log.info("╚══════════════════════════════════════════════════════╝")

        # Load → Clean → Engineer
        df_raw  = self.loader.load(path)
        df_clean = self.cleaner.clean(df_raw)
        df      = self.engineer.engineer(df_clean)

        # Descriptive stats
        self.stats.summarise(df)

        # EDA
        self.eda.run_all(df)

        # Advanced analytics
        rfm_df = self.rfm.compute(df)
        self.pareto.analyse(df)

        # Modelling
        best_model, results = self.model.train(df)

        # Save processed data
        df.to_csv(DATA_PATH, index=False)
        log.info("Processed dataset saved to '%s'", DATA_PATH)

        # BI Report
        self.bi.report(df, rfm_df, results)

        log.info("Pipeline complete.  All outputs in '%s/' and '%s/'.",
                 CHARTS_DIR, OUTPUTS_DIR)
        return df, rfm_df, best_model, results


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = RetailIntelligencePipeline()
    # Pass a local CSV/Excel path
    pipeline.run(path="Online Retail.xlsx")
