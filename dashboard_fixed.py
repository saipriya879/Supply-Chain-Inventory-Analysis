"""
Retail Supply Chain Analytics — Executive BI Dashboard
Run from the project folder:
    py -m pip install -r requirements.txt
    py -m streamlit run dashboard.py

Keep this file beside:
    Retail_Supply_Chain_Analytics_Dataset.csv
"""

from pathlib import Path
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------
# Page setup and visual theme
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Retail Supply Chain | Executive Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem;}
      [data-testid="stMetric"] {
        background: #F3F6FA; border: 1px solid #E1E8F0;
        padding: 13px 15px; border-radius: 11px;
      }
      h1, h2, h3 {color: #17365D;}
      .intro {
        background: #F3F6FA; border-left: 4px solid #2878B5;
        padding: 13px 16px; border-radius: 6px; margin-bottom: 16px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

NAVY = "#17365D"
BLUE = "#2878B5"
TEAL = "#2A9D8F"
ORANGE = "#F4A261"
RED = "#D95D5D"
PURPLE = "#8172B2"
PALETTE = [BLUE, TEAL, ORANGE, PURPLE, RED, "#6C8EAD"]


# ---------------------------------------------------------------------
# Load the source data and apply only dashboard-specific preparation
# ---------------------------------------------------------------------
REQUIRED = [
    "Product_ID", "Product_Category", "Brand", "Current_Stock",
    "Reorder_Level", "Safety_Stock", "Units_Sold", "Monthly_Demand",
    "Demand_Forecast", "Transportation_Mode", "Shipping_Cost_USD",
    "Delivery_Time_Days", "On_Time_Delivery_Rate", "Supplier_ID",
    "Supplier_Rating", "Lead_Time_Days", "Supplier_Performance_Score",
    "Supply_Disruption_Risk", "Revenue_USD", "Profit_USD",
    "Supply_Chain_Efficiency", "Utilization_Rate", "Date",
    "Warehouse_Location", "Warehouse_ID",
]

NUMERIC = [
    "Current_Stock", "Reorder_Level", "Safety_Stock", "Units_Sold",
    "Monthly_Demand", "Demand_Forecast", "Shipping_Cost_USD",
    "Delivery_Time_Days", "On_Time_Delivery_Rate", "Supplier_Rating",
    "Lead_Time_Days", "Supplier_Performance_Score",
    "Supply_Disruption_Risk", "Revenue_USD", "Profit_USD",
    "Supply_Chain_Efficiency", "Utilization_Rate", "Inventory_Turnover",
    "Stockout_Risk", "Overstock_Risk", "Operational_Risk_Score",
    "Storage_Capacity", "Daily_Demand", "Product_Cost_USD",
    "Selling_Price_USD", "Predicted_Reorder_Quantity",
]


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate required fields, parse types and reproduce EDA definitions."""
    missing = [col for col in REQUIRED if col not in data.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    data = data.copy()
    # Source dates use day-month-year format in the supplied dataset.
    data["Date"] = pd.to_datetime(data["Date"], format="%d-%m-%Y", errors="coerce")

    for col in NUMERIC:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # Retain the EDA definition: forecast minus monthly demand.
    data["Demand_Variance"] = data["Demand_Forecast"] - data["Monthly_Demand"]
    data["Below_Reorder"] = data["Current_Stock"] < data["Reorder_Level"]
    data["Below_Safety"] = data["Current_Stock"] < data["Safety_Stock"]
    return data


@st.cache_data(show_spinner="Loading the retail supply-chain dataset...")
def load_csv(path: str) -> pd.DataFrame:
    return prepare_data(pd.read_csv(path))


st.title("📦 Retail Supply Chain Analytics")
st.caption(
    "Executive business intelligence dashboard | Commercial performance, "
    "inventory, demand, logistics, suppliers and warehouse operations"
)
st.markdown(
    """
    <div class="intro">
    This dashboard brings the main findings of the exploratory analysis into one
    interactive business view. Use the shared filters to explore how commercial
    performance and supply-chain operations vary across dates, categories, brands,
    regions and transportation modes.
    </div>
    """,
    unsafe_allow_html=True,
)

project_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
csv_path = project_dir / "Retail_Supply_Chain_Analytics_Dataset.csv"

st.sidebar.header("Dashboard filters")
uploaded = st.sidebar.file_uploader("Or upload the source CSV", type=["csv"])

try:
    if uploaded is not None:
        raw = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        df = prepare_data(raw)
    elif csv_path.exists():
        df = load_csv(str(csv_path))
    else:
        st.error(
            "Dataset not found. Put Retail_Supply_Chain_Analytics_Dataset.csv "
            "beside dashboard.py, or upload it using the sidebar."
        )
        st.stop()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if df.empty:
    st.error("The dataset contains no records.")
    st.stop()

valid_dates = df["Date"].dropna()
if valid_dates.empty:
    st.error("No valid dates could be read from the Date column.")
    st.stop()

date_min, date_max = valid_dates.min().date(), valid_dates.max().date()
date_selection = st.sidebar.date_input(
    "Date range", value=(date_min, date_max),
    min_value=date_min, max_value=date_max,
)
if isinstance(date_selection, (tuple, list)) and len(date_selection) == 2:
    start_date, end_date = date_selection
else:
    start_date = end_date = date_selection


def add_multiselect(label, column):
    options = sorted(df[column].dropna().unique().tolist(), key=lambda value: str(value))
    return st.sidebar.multiselect(label, options, default=options)


categories = add_multiselect("Product category", "Product_Category")
brands = add_multiselect("Brand", "Brand")
regions = add_multiselect("Warehouse region", "Warehouse_Location")
modes = add_multiselect("Transportation mode", "Transportation_Mode")

filtered = df.loc[
    df["Date"].dt.date.between(start_date, end_date)
    & df["Product_Category"].isin(categories)
    & df["Brand"].isin(brands)
    & df["Warehouse_Location"].isin(regions)
    & df["Transportation_Mode"].isin(modes)
].copy()

if filtered.empty:
    st.warning("No records match the selected filters. Adjust the filters in the sidebar.")
    st.stop()

st.caption(
    f"Showing **{len(filtered):,}** of **{len(df):,}** source records "
    f"({start_date:%d %b %Y} – {end_date:%d %b %Y})."
)


# ---------------------------------------------------------------------
# Formatting and chart helpers
# ---------------------------------------------------------------------
def mean_of(column):
    return filtered[column].mean() if column in filtered and filtered[column].notna().any() else np.nan


def fmt_money(value):
    return f"${value:,.0f}" if pd.notna(value) else "—"


def fmt_num(value, decimals=1):
    return f"{value:,.{decimals}f}" if pd.notna(value) else "—"


def fmt_pct(value, decimals=1):
    return f"{value:,.{decimals}f}%" if pd.notna(value) else "—"


def polish(fig, height=370):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=18, r=18, t=58, b=35),
        font=dict(family="Arial", size=12, color="#24364B"),
        title=dict(font=dict(size=16, color=NAVY)),
        legend_title_text="",
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(showgrid=False, automargin=True)
    fig.update_yaxes(gridcolor="#E8EEF5", zerolinecolor="#CBD5E1")
    return fig


# ---------------------------------------------------------------------
# Executive snapshot — headline KPIs
# ---------------------------------------------------------------------
st.header("Executive snapshot")

revenue = filtered["Revenue_USD"].sum(min_count=1)
profit = filtered["Profit_USD"].sum(min_count=1)
margin = profit / revenue * 100 if pd.notna(revenue) and revenue != 0 and pd.notna(profit) else np.nan
below_reorder = int(filtered["Below_Reorder"].sum())
below_safety = int(filtered["Below_Safety"].sum())
records = len(filtered)

kpis = st.columns(4)
kpis[0].metric("Total revenue", fmt_money(revenue))
kpis[1].metric("Total profit", fmt_money(profit))
kpis[2].metric("Profit margin", fmt_pct(margin, 2))
kpis[3].metric("Records analysed", f"{records:,}")

kpis2 = st.columns(4)
kpis2[0].metric("Below reorder threshold", f"{below_reorder:,}", fmt_pct(below_reorder / records * 100))
kpis2[1].metric("Below safety stock", f"{below_safety:,}", fmt_pct(below_safety / records * 100))
kpis2[2].metric("Average supply-chain efficiency", fmt_num(mean_of("Supply_Chain_Efficiency"), 2))
kpis2[3].metric("Average warehouse utilisation", fmt_pct(mean_of("Utilization_Rate"), 2))

with st.expander("Metric definitions and interpretation"):
    st.markdown(
        """
        - Revenue and profit are sums of the source `Revenue_USD` and `Profit_USD` fields.
        - Profit margin is total profit divided by total revenue, multiplied by 100.
        - Inventory flags use strict comparisons: current stock below reorder level or safety stock.
        - Demand variance is forecast demand minus monthly demand; positive values mean forecast exceeds demand.
        - Rate and score fields are shown on the scale stored in the source dataset (0–100 where applicable).
        - Group averages describe the filtered records and should be interpreted with their record counts.
        """
    )


# ---------------------------------------------------------------------
# Commercial performance
# ---------------------------------------------------------------------
st.divider()
st.header("Commercial performance")
st.caption("Explore sales volume, revenue contribution and profitability across product categories.")

category = filtered.groupby("Product_Category", as_index=False).agg(
    Revenue=("Revenue_USD", "sum"),
    Profit=("Profit_USD", "sum"),
    Units_Sold=("Units_Sold", "sum"),
    Records=("Product_ID", "count"),
)
category["Profit_Margin"] = np.where(category["Revenue"] != 0, category["Profit"] / category["Revenue"] * 100, np.nan)

left, right = st.columns(2)
with left:
    fig = px.bar(category, x="Product_Category", y="Revenue", color="Product_Category",
                 text="Revenue", title="Revenue by product category",
                 color_discrete_sequence=PALETTE)
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    st.plotly_chart(polish(fig), use_container_width=True)
with right:
    fig = px.bar(category, x="Product_Category", y="Profit", color="Product_Category",
                 text="Profit", title="Profit by product category",
                 color_discrete_sequence=PALETTE)
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    st.plotly_chart(polish(fig), use_container_width=True)

fig = px.bar(category, x="Product_Category", y="Profit_Margin", color="Product_Category",
             title="Profit margin by category", text="Profit_Margin",
             color_discrete_sequence=PALETTE,
             labels={"Profit_Margin": "Profit margin (%)"})
fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
st.plotly_chart(polish(fig, 340), use_container_width=True)


# ---------------------------------------------------------------------
# Inventory and demand health
# ---------------------------------------------------------------------
st.divider()
st.header("Inventory and demand health")
st.caption("Review stock thresholds alongside demand patterns to identify areas needing operational attention.")

left, right = st.columns(2)
thresholds = pd.DataFrame({
    "Threshold": ["Below reorder level", "Below safety stock"],
    "Records": [below_reorder, below_safety],
})
with left:
    fig = px.bar(thresholds, x="Threshold", y="Records", color="Threshold",
                 title="Records below inventory thresholds",
                 color_discrete_sequence=[ORANGE, RED], text="Records")
    fig.update_traces(textposition="outside")
    st.plotly_chart(polish(fig), use_container_width=True)
with right:
    demand_means = pd.DataFrame({
        "Measure": ["Monthly demand", "Demand forecast"],
        "Average units": [mean_of("Monthly_Demand"), mean_of("Demand_Forecast")],
    })
    fig = px.bar(demand_means, x="Measure", y="Average units", color="Measure",
                 title="Average monthly demand vs. forecast",
                 color_discrete_sequence=[BLUE, ORANGE], text="Average units")
    fig.update_traces(texttemplate="%{text:,.1f}", textposition="outside")
    st.plotly_chart(polish(fig), use_container_width=True)

demand_scatter = filtered[["Monthly_Demand", "Demand_Forecast", "Product_Category", "Product_ID"]].dropna()
if len(demand_scatter) > 2500:
    demand_scatter = demand_scatter.sample(2500, random_state=42)
fig = px.scatter(
    demand_scatter, x="Monthly_Demand", y="Demand_Forecast",
    color="Product_Category", hover_data=["Product_ID"],
    title="Monthly demand compared with forecast",
    labels={"Monthly_Demand": "Monthly demand (units)", "Demand_Forecast": "Forecast demand (units)"},
    color_discrete_sequence=PALETTE, opacity=0.65,
)
if not demand_scatter.empty:
    low = min(demand_scatter["Monthly_Demand"].min(), demand_scatter["Demand_Forecast"].min())
    high = max(demand_scatter["Monthly_Demand"].max(), demand_scatter["Demand_Forecast"].max())
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines",
                             name="Forecast = demand", line=dict(color=RED, dash="dash")))
st.plotly_chart(polish(fig, 420), use_container_width=True)

# High-priority stock review table. Include Below_Safety in the working frame
# before sorting; this explicitly fixes the KeyError in the previous version.
flagged = filtered.loc[
    filtered["Below_Reorder"] | filtered["Below_Safety"],
    ["Product_ID", "Product_Category", "Current_Stock", "Reorder_Level",
     "Safety_Stock", "Supplier_ID", "Lead_Time_Days", "Below_Safety"]
].copy()
flagged["Stock gap to reorder"] = (flagged["Reorder_Level"] - flagged["Current_Stock"]).clip(lower=0)
flagged = flagged.sort_values(["Below_Safety", "Stock gap to reorder"], ascending=[False, False])
with st.expander("Products requiring inventory review", expanded=False):
    st.caption("Records below safety stock are prioritised, followed by the largest gaps to reorder level.")
    st.dataframe(flagged.drop(columns=["Below_Safety"]).head(100), use_container_width=True, hide_index=True)
    st.download_button("Download inventory review records",
                       flagged.to_csv(index=False).encode("utf-8"),
                       "inventory_review_records.csv", "text/csv")


# ---------------------------------------------------------------------
# Logistics and supplier performance
# ---------------------------------------------------------------------
st.divider()
st.header("Logistics and supplier performance")
st.caption("Compare transportation modes and supplier measures together rather than relying on a single score.")

transport = filtered.groupby("Transportation_Mode", as_index=False).agg(
    Average_Shipping_Cost=("Shipping_Cost_USD", "mean"),
    Average_Delivery_Days=("Delivery_Time_Days", "mean"),
    Average_On_Time_Rate=("On_Time_Delivery_Rate", "mean"),
    Records=("Product_ID", "count"),
)
left, right = st.columns(2)
with left:
    fig = px.bar(transport, x="Transportation_Mode", y="Average_Shipping_Cost",
                 color="Transportation_Mode", title="Average shipping cost by mode",
                 color_discrete_sequence=PALETTE,
                 labels={"Average_Shipping_Cost": "Average shipping cost (USD)"})
    fig.update_traces(hovertemplate="%{x}<br>Average cost: $%{y:,.2f}<extra></extra>")
    st.plotly_chart(polish(fig), use_container_width=True)
with right:
    fig = px.bar(transport, x="Transportation_Mode", y="Average_Delivery_Days",
                 color="Transportation_Mode", title="Average delivery time by mode",
                 color_discrete_sequence=PALETTE,
                 labels={"Average_Delivery_Days": "Average delivery time (days)"})
    st.plotly_chart(polish(fig), use_container_width=True)

fig = px.bar(transport, x="Transportation_Mode", y="Average_On_Time_Rate",
             color="Transportation_Mode", title="Average on-time delivery rate by mode",
             color_discrete_sequence=PALETTE,
             labels={"Average_On_Time_Rate": "On-time delivery rate (dataset scale)"})
st.plotly_chart(polish(fig, 340), use_container_width=True)

supplier = filtered.groupby("Supplier_ID", as_index=False).agg(
    Average_Performance=("Supplier_Performance_Score", "mean"),
    Average_Rating=("Supplier_Rating", "mean"),
    Average_Lead_Time=("Lead_Time_Days", "mean"),
    Average_Disruption_Risk=("Supply_Disruption_Risk", "mean"),
    Records=("Product_ID", "count"),
)
minimum_records = st.slider(
    "Minimum records per supplier", min_value=1,
    max_value=max(1, int(supplier["Records"].max())), value=1,
    help="A comparison safeguard: suppliers with fewer records than selected are hidden.",
)
supplier_view = supplier[supplier["Records"] >= minimum_records].copy()
if not supplier_view.empty:
    top_suppliers = supplier_view.nlargest(10, "Average_Performance").sort_values("Average_Performance")
    fig = px.bar(top_suppliers, x="Average_Performance", y="Supplier_ID", orientation="h",
                 color="Average_Performance", title="Suppliers with highest average performance scores",
                 hover_data=["Records", "Average_Rating", "Average_Lead_Time"],
                 color_continuous_scale="Teal")
    st.plotly_chart(polish(fig, 420), use_container_width=True)
    fig = px.scatter(
        supplier_view, x="Average_Lead_Time", y="Average_Performance",
        size="Records", color="Average_Rating", hover_name="Supplier_ID",
        title="Supplier lead time and performance",
        labels={"Average_Lead_Time": "Average lead time (days)",
                "Average_Performance": "Average performance score"},
        color_continuous_scale="Viridis",
    )
    st.plotly_chart(polish(fig, 420), use_container_width=True)
else:
    st.info("No suppliers meet the selected minimum record count.")


# ---------------------------------------------------------------------
# Warehouse and operating efficiency
# ---------------------------------------------------------------------
st.divider()
st.header("Warehouse and operating efficiency")
st.caption("Review warehouse utilisation and average supply-chain efficiency across locations.")

warehouse = filtered.groupby("Warehouse_Location", as_index=False).agg(
    Average_Utilization=("Utilization_Rate", "mean"),
    Average_Efficiency=("Supply_Chain_Efficiency", "mean"),
    Average_Inventory_Turnover=("Inventory_Turnover", "mean"),
    Records=("Product_ID", "count"),
)
left, right = st.columns(2)
with left:
    fig = px.bar(warehouse, x="Warehouse_Location", y="Average_Utilization",
                 color="Warehouse_Location", title="Average warehouse utilisation by location",
                 color_discrete_sequence=PALETTE,
                 labels={"Average_Utilization": "Average utilisation (dataset scale)"})
    st.plotly_chart(polish(fig), use_container_width=True)
with right:
    fig = px.bar(warehouse, x="Warehouse_Location", y="Average_Efficiency",
                 color="Warehouse_Location", title="Average supply-chain efficiency by location",
                 color_discrete_sequence=PALETTE,
                 labels={"Average_Efficiency": "Average efficiency score"})
    st.plotly_chart(polish(fig), use_container_width=True)


# ---------------------------------------------------------------------
# Data access, export and calculation notes
# ---------------------------------------------------------------------
st.divider()
with st.expander("Explore filtered records and download data"):
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered dataset (CSV)",
        filtered.to_csv(index=False).encode("utf-8"),
        "filtered_retail_supply_chain_data.csv",
        "text/csv",
    )

with st.expander("Data quality and calculation notes"):
    st.markdown(
        f"""
        - Source rows loaded: **{len(df):,}**
        - Rows currently selected: **{len(filtered):,}**
        - Source columns: **{df.shape[1]}**
        - Rows with missing or invalid dates: **{int(df['Date'].isna().sum()):,}**
        - Date parsing follows the source day-month-year format.
        - Missing numeric values are excluded from means and correlations by Pandas.
        - This dashboard does not remove outliers or modify the source dataset.
        """
    )

st.caption("Retail Supply Chain Analytics | Interactive summary of the completed exploratory analysis.")
