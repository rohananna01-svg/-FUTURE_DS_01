"""
Business Sales Performance Analytics - Backend API
Flask server providing analytics endpoints
"""

from flask import Flask, jsonify, request, send_file
import pandas as pd
import numpy as np
import json
import os
import sys
import io
import csv
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_model.analytics import get_all_insights, train_forecast_model

app = Flask(__name__)

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'sales_data.csv')


def load_df(filters=None):
    df = pd.read_csv(DATA_PATH)
    if filters:
        if filters.get("region") and filters["region"] != "all":
            df = df[df["region"] == filters["region"]]
        if filters.get("category") and filters["category"] != "all":
            df = df[df["category"] == filters["category"]]
        if filters.get("segment") and filters["segment"] != "all":
            df = df[df["customer_segment"] == filters["segment"]]
        if filters.get("year") and filters["year"] != "all":
            df = df[df["year"] == int(filters["year"])]
    return df


def cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.after_request
def after_request(response):
    return cors_headers(response)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "timestamp": datetime.now().isoformat()})


@app.route("/api/filters", methods=["GET"])
def get_filters():
    df = pd.read_csv(DATA_PATH)
    return jsonify({
        "regions": ["all"] + sorted(df["region"].unique().tolist()),
        "categories": ["all"] + sorted(df["category"].unique().tolist()),
        "segments": ["all"] + sorted(df["customer_segment"].unique().tolist()),
        "years": ["all"] + sorted(df["year"].unique().tolist()),
    })


@app.route("/api/kpis", methods=["GET"])
def get_kpis():
    filters = request.args.to_dict()
    df = load_df(filters)
    if df.empty:
        return jsonify({"error": "No data for selected filters"}), 404

    prev_df = pd.read_csv(DATA_PATH)
    total_rev = df["revenue"].sum()
    total_prof = df["profit"].sum()

    return jsonify({
        "total_revenue": round(float(total_rev), 2),
        "total_profit": round(float(total_prof), 2),
        "total_units": int(df["units"].sum()),
        "total_transactions": len(df),
        "avg_order_value": round(float(df["revenue"].mean()), 2),
        "profit_margin": round(float(total_prof / total_rev * 100), 1),
        "avg_discount": round(float(df["discount_pct"].mean()), 1),
        "revenue_share": round(float(total_rev / prev_df["revenue"].sum() * 100), 1),
    })


@app.route("/api/revenue/category", methods=["GET"])
def revenue_by_category():
    filters = request.args.to_dict()
    df = load_df(filters)
    result = df.groupby("category").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        units=("units", "sum"),
        transactions=("revenue", "count")
    ).round(2).reset_index()
    result["margin"] = (result["profit"] / result["revenue"] * 100).round(1)
    result = result.sort_values("revenue", ascending=False)
    return jsonify(result.to_dict("records"))


@app.route("/api/revenue/region", methods=["GET"])
def revenue_by_region():
    filters = request.args.to_dict()
    df = load_df(filters)
    result = df.groupby("region").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        transactions=("revenue", "count"),
        units=("units", "sum")
    ).round(2).reset_index()
    result["margin"] = (result["profit"] / result["revenue"] * 100).round(1)
    result = result.sort_values("revenue", ascending=False)
    return jsonify(result.to_dict("records"))


@app.route("/api/revenue/monthly", methods=["GET"])
def revenue_monthly():
    filters = request.args.to_dict()
    df = load_df(filters)
    result = df.groupby("month").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        units=("units", "sum")
    ).round(2).reset_index().sort_values("month")
    return jsonify(result.to_dict("records"))


@app.route("/api/revenue/quarterly", methods=["GET"])
def revenue_quarterly():
    filters = request.args.to_dict()
    df = load_df(filters)
    result = df.groupby("quarter").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        units=("units", "sum")
    ).round(2).reset_index().sort_values("quarter")
    return jsonify(result.to_dict("records"))


@app.route("/api/products/top", methods=["GET"])
def top_products():
    filters = request.args.to_dict()
    n = int(request.args.get("n", 10))
    df = load_df(filters)
    result = df.groupby(["product", "category"]).agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        units=("units", "sum"),
        transactions=("revenue", "count")
    ).round(2).reset_index().sort_values("revenue", ascending=False).head(n)
    result["margin"] = (result["profit"] / result["revenue"] * 100).round(1)
    return jsonify(result.to_dict("records"))


@app.route("/api/segments", methods=["GET"])
def segments():
    filters = request.args.to_dict()
    df = load_df(filters)
    result = df.groupby("customer_segment").agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
        transactions=("revenue", "count"),
        units=("units", "sum"),
        avg_order=("revenue", "mean")
    ).round(2).reset_index()
    result["margin"] = (result["profit"] / result["revenue"] * 100).round(1)
    return jsonify(result.to_dict("records"))


@app.route("/api/forecast", methods=["GET"])
def forecast():
    filters = request.args.to_dict()
    df = load_df(filters)
    result = train_forecast_model(df)
    if not result:
        return jsonify({"error": "Not enough data for forecast"}), 400
    return jsonify(result)


@app.route("/api/heatmap", methods=["GET"])
def heatmap():
    """Region x Category revenue heatmap data."""
    filters = request.args.to_dict()
    df = load_df(filters)
    pivot = df.groupby(["region", "category"])["revenue"].sum().round(2).reset_index()
    return jsonify(pivot.to_dict("records"))


@app.route("/api/insights/ai", methods=["GET"])
def ai_insights():
    """Generate AI-powered recommendations."""
    df = pd.read_csv(DATA_PATH)
    top_cat = df.groupby("category")["revenue"].sum().idxmax()
    top_region = df.groupby("region")["revenue"].sum().idxmax()
    low_margin_cat = df.groupby("category").apply(
        lambda x: (x["profit"].sum() / x["revenue"].sum() * 100)
    ).idxmin()
    high_discount_prod = df.groupby("product")["discount_pct"].mean().idxmax()
    monthly = df.groupby("month")["revenue"].sum().sort_index()
    recent_growth = ((monthly.iloc[-1] - monthly.iloc[-3]) / monthly.iloc[-3] * 100) if len(monthly) >= 3 else 0

    recommendations = [
        {
            "type": "opportunity",
            "title": f"Scale {top_cat} in {top_region}",
            "description": f"{top_cat} is your highest-revenue category and {top_region} is your strongest market. Concentrate sales resources and marketing investment here for maximum ROI.",
            "impact": "high",
            "icon": "trending_up"
        },
        {
            "type": "warning",
            "title": f"Improve margins in {low_margin_cat}",
            "description": f"{low_margin_cat} has the lowest profit margin. Review pricing strategy, cost structure, and discount policies to improve profitability.",
            "impact": "medium",
            "icon": "warning"
        },
        {
            "type": "action",
            "title": f"Review discounting on {high_discount_prod}",
            "description": f"{high_discount_prod} carries the highest average discount. Evaluate if this level of discounting is necessary or if tighter controls could boost revenue.",
            "impact": "medium",
            "icon": "price_check"
        },
        {
            "type": "info",
            "title": "Revenue Trend Analysis",
            "description": f"Recent 3-month revenue growth is {recent_growth:.1f}%. {'Positive momentum — capitalize with expanded outreach.' if recent_growth > 0 else 'Declining trend — investigate root causes and respond with targeted campaigns.'}",
            "impact": "high" if abs(recent_growth) > 10 else "low",
            "icon": "analytics"
        },
    ]
    return jsonify({"recommendations": recommendations, "generated_at": datetime.now().isoformat()})


@app.route("/api/export/csv", methods=["GET"])
def export_csv():
    filters = request.args.to_dict()
    if "format" in filters:
        del filters["format"]
    df = load_df(filters)
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    return app.response_class(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sales_data.csv"}
    )


@app.route("/api/upload", methods=["POST"])
def upload_data():
    """Accept CSV upload and replace dataset."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    try:
        df = pd.read_csv(f)
        required = {"revenue", "profit", "category", "region"}
        if not required.issubset(df.columns):
            return jsonify({"error": f"CSV must contain columns: {required}"}), 400
        df.to_csv(DATA_PATH, index=False)
        return jsonify({"success": True, "rows": len(df), "columns": df.columns.tolist()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting Sales Analytics API on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
