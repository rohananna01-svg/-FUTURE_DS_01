import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import json
import os

def train_forecast_model(df):
    """Train a revenue forecasting model."""
    monthly = df.groupby("month").agg(
        revenue=("revenue", "sum"),
        units=("units", "sum"),
        transactions=("revenue", "count")
    ).reset_index()
    monthly = monthly.sort_values("month")
    monthly["month_idx"] = range(len(monthly))

    if len(monthly) < 4:
        return None, None

    X = monthly[["month_idx"]].values
    y = monthly["revenue"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Forecast next 6 months
    last_idx = monthly["month_idx"].max()
    future_indices = np.array([[last_idx + i] for i in range(1, 7)])
    forecasts = model.predict(future_indices)

    last_date = pd.to_datetime(monthly["month"].max())
    forecast_months = []
    for i in range(1, 7):
        next_month = last_date + pd.DateOffset(months=i)
        forecast_months.append(next_month.strftime("%Y-%m"))

    return {
        "historical": monthly[["month", "revenue"]].to_dict("records"),
        "forecast": [{"month": m, "revenue": round(max(0, r), 2)} for m, r in zip(forecast_months, forecasts)],
        "metrics": {"mae": round(mae, 2), "r2": round(r2, 4)},
        "trend": "upward" if model.coef_[0] > 0 else "downward",
        "monthly_growth": round(float(model.coef_[0]), 2)
    }


def train_category_model(df):
    """Predict best performing category by region."""
    features = df.groupby(["region", "category"]).agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        units=("units", "sum"),
        avg_discount=("discount_pct", "mean")
    ).reset_index()

    le_region = LabelEncoder()
    le_category = LabelEncoder()
    features["region_enc"] = le_region.fit_transform(features["region"])
    features["category_enc"] = le_category.fit_transform(features["category"])

    X = features[["region_enc", "category_enc", "units", "avg_discount"]]
    y = features["profit"]

    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)

    # Feature importance
    importance = dict(zip(
        ["region", "category", "units", "discount"],
        model.feature_importances_.round(4).tolist()
    ))
    return {"feature_importance": importance}


def get_all_insights(df):
    """Compute all analytics insights from dataframe."""
    insights = {}

    # KPIs
    insights["kpis"] = {
        "total_revenue": round(df["revenue"].sum(), 2),
        "total_profit": round(df["profit"].sum(), 2),
        "total_units": int(df["units"].sum()),
        "total_transactions": len(df),
        "avg_order_value": round(df["revenue"].mean(), 2),
        "profit_margin": round(df["profit"].sum() / df["revenue"].sum() * 100, 1),
        "avg_discount": round(df["discount_pct"].mean(), 1),
    }

    # Revenue by category
    cat_rev = df.groupby("category").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        units=("units", "sum")
    ).round(2).reset_index()
    cat_rev["margin"] = (cat_rev["profit"] / cat_rev["revenue"] * 100).round(1)
    insights["by_category"] = cat_rev.to_dict("records")

    # Revenue by region
    reg_rev = df.groupby("region").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        transactions=("revenue", "count")
    ).round(2).reset_index()
    insights["by_region"] = reg_rev.to_dict("records")

    # Top products
    prod_rev = df.groupby(["product", "category"]).agg(
        revenue=("revenue", "sum"),
        units=("units", "sum"),
        profit=("profit", "sum")
    ).round(2).reset_index().sort_values("revenue", ascending=False).head(10)
    insights["top_products"] = prod_rev.to_dict("records")

    # Monthly trend
    monthly = df.groupby("month").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        units=("units", "sum")
    ).round(2).reset_index().sort_values("month")
    insights["monthly_trend"] = monthly.to_dict("records")

    # By segment
    seg = df.groupby("customer_segment").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        transactions=("revenue", "count")
    ).round(2).reset_index()
    insights["by_segment"] = seg.to_dict("records")

    # Quarterly
    quarterly = df.groupby("quarter").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum")
    ).round(2).reset_index().sort_values("quarter")
    insights["quarterly"] = quarterly.to_dict("records")

    # Forecast
    forecast_data = train_forecast_model(df)
    if forecast_data:
        insights["forecast"] = forecast_data

    # ML insights
    insights["ml_insights"] = train_category_model(df)

    return insights


if __name__ == "__main__":
    df = pd.read_csv("/home/claude/sales-analytics/data/sales_data.csv")
    insights = get_all_insights(df)
    with open("/home/claude/sales-analytics/data/insights.json", "w") as f:
        json.dump(insights, f, indent=2)
    print("Insights saved. KPIs:", insights["kpis"])
