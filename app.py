import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
from pathlib import Path


# -----------------------------------------------------------------------
# Basic page setup
# -----------------------------------------------------------------------

st.set_page_config(
    page_title="Superstore Sales Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load the custom CSS file that styles the whole dashboard
css_file = Path("style.css")
if css_file.exists():
    st.markdown(f"<style>{css_file.read_text()}</style>", unsafe_allow_html=True)


# -----------------------------------------------------------------------
# Chart colors and state name -> abbreviation lookup
# (Plotly's USA map only understands 2-letter state codes, but the
# Superstore file stores full state names like "California", so we
# need this lookup to draw the map correctly.)
# -----------------------------------------------------------------------

CHART_COLORS = [
    "#3478F6", "#18B887", "#FF9F2D", "#8B4DE8",
    "#EF4B86", "#20A4F3", "#F25F5C", "#5C6BC0"
]

US_STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT",
    "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL",
    "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY",
    "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH",
    "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH",
    "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT",
    "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY"
}


# -----------------------------------------------------------------------
# Small helper functions used across the app
# -----------------------------------------------------------------------

def find_column(df, possible_names):
    """
    Dataset column names are not always identical (e.g. "Sales" vs
    "Total Sales"), so this looks for the closest match instead of
    relying on one exact name.
    """
    normalized = {str(c).strip().lower().replace("_", " "): c for c in df.columns}

    for name in possible_names:
        key = name.strip().lower().replace("_", " ")
        if key in normalized:
            return normalized[key]

    for key, original in normalized.items():
        for name in possible_names:
            name_key = name.strip().lower().replace("_", " ")
            if name_key in key or key in name_key:
                return original

    return None


def format_number(value):
    """Shows large numbers in a compact form, e.g. 12500 -> 12.50K"""
    if pd.isna(value):
        return "0"

    value = float(value)
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.2f}K"
    return f"{value:,.0f}"


# -----------------------------------------------------------------------
# Matplotlib chart helpers
# -----------------------------------------------------------------------

def style_axis(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#E4E8EF")
    ax.grid(axis="y", alpha=0.12, linewidth=0.7)
    ax.tick_params(axis="both", length=0, labelsize=7, colors="#687790")


def make_chart(data, chart_type, title):
    """Builds a bar / line / horizontal-bar chart from a 2-column dataframe."""
    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=110)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if data.empty:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                 fontsize=10, color="#687790")
        ax.axis("off")
        fig.subplots_adjust(left=0.08, right=0.96, top=0.88, bottom=0.10)
        return fig

    x = data.iloc[:, 0].astype(str)
    y = pd.to_numeric(data.iloc[:, 1], errors="coerce").fillna(0)
    positions = np.arange(len(x))

    if chart_type == "bar":
        ax.bar(positions, y, color=[CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(x))], width=0.58)
        ax.set_xticks(positions)
        ax.set_xticklabels(x, fontsize=7)

    elif chart_type == "line":
        ax.plot(positions, y, color="#3478F6", linewidth=2.3, marker="o", markersize=3.5)
        ax.fill_between(positions, y.values, alpha=0.07, color="#3478F6")
        step = max(1, len(positions) // 6)
        ax.set_xticks(positions[::step])
        ax.set_xticklabels(x.iloc[::step], fontsize=7)

    elif chart_type == "horizontal":
        ax.barh(positions, y, color=[CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(x))], height=0.55)
        ax.set_yticks(positions)
        ax.set_yticklabels(x, fontsize=7)
        ax.invert_yaxis()

    style_axis(ax)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color="#172A4D", pad=7)

    if chart_type != "horizontal":
        ax.tick_params(axis="x", bottom=False)
    else:
        ax.tick_params(axis="y", left=False)

    fig.subplots_adjust(left=0.12, right=0.96, top=0.87, bottom=0.16)
    return fig


def donut_chart(data, title):
    """Builds a donut chart with a percentage legend."""
    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=110)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    values = pd.to_numeric(data.iloc[:, 1], errors="coerce").fillna(0) if not data.empty else pd.Series(dtype=float)

    if data.empty or values.sum() <= 0:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center", fontsize=10, color="#687790")
        ax.axis("off")
        return fig

    labels = data.iloc[:, 0].astype(str)
    total = values.sum()
    percentages = values / total * 100

    # Fixed axis position so every donut chart renders at the same size,
    # no matter how long the legend labels are
    ax.set_position([0.04, 0.08, 0.56, 0.78])

    ax.pie(
        values,
        startangle=90,
        colors=[CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(values))],
        wedgeprops={"width": 0.38, "edgecolor": "white"}
    )
    ax.set_aspect("equal")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color="#172A4D", pad=7)

    legend_labels = [f"{label}  {pct:.0f}%" for label, pct in zip(labels, percentages)]
    ax.legend(
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.66, 0.5),
        bbox_transform=fig.transFigure,
        frameon=False,
        fontsize=7,
        handlelength=1.0,
        handletextpad=0.5,
        borderaxespad=0
    )

    return fig


# -----------------------------------------------------------------------
# Load the Superstore data file
# -----------------------------------------------------------------------

DATA_FILE = "sample_-_superstore.xls"


@st.cache_data
def load_data(path):
    df = pd.read_excel(path)
    df.columns = [str(col).strip() for col in df.columns]
    return df


if not Path(DATA_FILE).exists():
    st.error(f"Could not find '{DATA_FILE}'. Keep it in the same folder as app.py.")
    st.stop()

df = load_data(DATA_FILE)

# -----------------------------------------------------------------------
# Detect the relevant columns (handles minor naming differences)
# -----------------------------------------------------------------------

order_col = find_column(df, ["Order ID", "Orders", "Order"])
sales_col = find_column(df, ["Sales", "Total Sales"])
profit_col = find_column(df, ["Profit", "Total Profit"])
order_date_col = find_column(df, ["Order Date"])
ship_date_col = find_column(df, ["Ship Date"])
category_col = find_column(df, ["Category"])
region_col = find_column(df, ["Region"])
segment_col = find_column(df, ["Segment"])
subcategory_col = find_column(df, ["Sub-Category", "Sub Category", "Subcategory"])
ship_mode_col = find_column(df, ["Ship Mode", "Shipping Mode", "Shipping Method"])
state_col = find_column(df, ["State"])

if sales_col is None:
    st.error("Sales column not found in the dataset.")
    st.stop()

# Some Superstore exports use "Ship Mode" instead of a payment column
mode_col = ship_mode_col
mode_title = "Sales by Ship Mode"


# -----------------------------------------------------------------------
# Clean the data
# -----------------------------------------------------------------------

df[sales_col] = pd.to_numeric(df[sales_col], errors="coerce").fillna(0)

if profit_col is not None:
    df[profit_col] = pd.to_numeric(df[profit_col], errors="coerce").fillna(0)

if order_date_col is not None:
    df[order_date_col] = pd.to_datetime(df[order_date_col], errors="coerce")

if ship_date_col is not None:
    df[ship_date_col] = pd.to_datetime(df[ship_date_col], errors="coerce")

if order_date_col is not None and ship_date_col is not None:
    df["Ship Days"] = (df[ship_date_col] - df[order_date_col]).dt.days
    df["Ship Days"] = pd.to_numeric(df["Ship Days"], errors="coerce").fillna(0).clip(lower=0)
else:
    df["Ship Days"] = 0


# -----------------------------------------------------------------------
# Sidebar - navigation and filters
# -----------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-title">SUPERSTORE</div>
        <div class="sidebar-subtitle">Sales Analytics</div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="sidebar-section">NAVIGATION</div>', unsafe_allow_html=True)
    page = st.radio("", ["Sales Dashboard", "Forecasting"], label_visibility="collapsed")

    st.markdown('<div class="sidebar-section">FILTERS</div>', unsafe_allow_html=True)

    category_filter = st.selectbox(
        "Category",
        ["All"] + sorted(df[category_col].dropna().astype(str).unique().tolist())
    ) if category_col is not None else "All"

    region_filter = st.selectbox(
        "Region",
        ["All"] + sorted(df[region_col].dropna().astype(str).unique().tolist())
    ) if region_col is not None else "All"

    segment_filter = st.selectbox(
        "Segment",
        ["All"] + sorted(df[segment_col].dropna().astype(str).unique().tolist())
    ) if segment_col is not None else "All"

    mode_filter = st.selectbox(
        "Ship Mode",
        ["All"] + sorted(df[mode_col].dropna().astype(str).unique().tolist())
    ) if mode_col is not None else "All"

    if order_date_col is not None:
        min_date = df[order_date_col].min().date()
        max_date = df[order_date_col].max().date()
        date_range = st.date_input("Date Range", value=(min_date, max_date),
                                    min_value=min_date, max_value=max_date)
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
        else:
            start_date, end_date = min_date, max_date
    else:
        start_date, end_date = None, None


def apply_filters(source_df):
    result = source_df.copy()

    if category_col is not None and category_filter != "All":
        result = result[result[category_col].astype(str) == category_filter]

    if region_col is not None and region_filter != "All":
        result = result[result[region_col].astype(str) == region_filter]

    if segment_col is not None and segment_filter != "All":
        result = result[result[segment_col].astype(str) == segment_filter]

    if mode_col is not None and mode_filter != "All":
        result = result[result[mode_col].astype(str) == mode_filter]

    return result


filtered_df = apply_filters(df)

if order_date_col is not None and start_date is not None:
    filtered_df = filtered_df[
        (filtered_df[order_date_col].dt.date >= start_date) &
        (filtered_df[order_date_col].dt.date <= end_date)
    ]


# -----------------------------------------------------------------------
# PAGE 1: Sales Dashboard
# -----------------------------------------------------------------------

if page == "Sales Dashboard":

    st.title("Superstore Sales Analysis Dashboard")

    # ---- KPI cards ----
    total_orders = filtered_df[order_col].nunique() if order_col is not None else len(filtered_df)
    total_sales = filtered_df[sales_col].sum()
    total_profit = filtered_df[profit_col].sum() if profit_col is not None else 0
    avg_ship_days = filtered_df["Ship Days"].mean()
    avg_ship_days = 0 if pd.isna(avg_ship_days) else avg_ship_days
    profit_margin = (total_profit / total_sales * 100) if total_sales else 0

    kpi_cols = st.columns(5, gap="medium")
    kpi_data = [
        ("blue-icon", "🛒", "TOTAL ORDERS", format_number(total_orders)),
        ("green-icon", "$", "TOTAL SALES", f"${format_number(total_sales)}"),
        ("orange-icon", "↗", "TOTAL PROFIT", f"${format_number(total_profit)}"),
        ("purple-icon", "🚚", "AVG SHIP DAYS", f"{avg_ship_days:.1f}"),
        ("pink-icon", "%", "PROFIT MARGIN", f"{profit_margin:.1f}%"),
    ]

    for col, (icon_class, icon, label, value) in zip(kpi_cols, kpi_data):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-top">
                        <div class="kpi-icon {icon_class}">{icon}</div>
                        <div class="kpi-content">
                            <div class="kpi-label">{label}</div>
                            <div class="kpi-value">{value}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown('<div class="kpi-chart-gap"></div>', unsafe_allow_html=True)

    # ---- Row 1: donut charts ----
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        if mode_col is not None:
            mode_data = (filtered_df.dropna(subset=[mode_col])
                         .groupby(mode_col)[sales_col].sum().reset_index()
                         .sort_values(sales_col, ascending=False))
            st.pyplot(donut_chart(mode_data, mode_title), clear_figure=True)

    with c2:
        if region_col is not None:
            region_data = (filtered_df.dropna(subset=[region_col])
                           .groupby(region_col)[sales_col].sum().reset_index()
                           .sort_values(sales_col, ascending=False))
            st.pyplot(donut_chart(region_data, "Sales by Region"), clear_figure=True)

    with c3:
        if segment_col is not None:
            segment_data = (filtered_df.dropna(subset=[segment_col])
                            .groupby(segment_col)[sales_col].sum().reset_index()
                            .sort_values(sales_col, ascending=False))
            st.pyplot(donut_chart(segment_data, "Sales by Segment"), clear_figure=True)

    st.markdown('<div class="chart-row-gap"></div>', unsafe_allow_html=True)

    # ---- Row 2: monthly trends ----
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        if order_date_col is not None:
            monthly_sales = (filtered_df.dropna(subset=[order_date_col])
                             .assign(Month=lambda x: x[order_date_col].dt.to_period("M").astype(str))
                             .groupby("Month")[sales_col].sum().reset_index())
            st.pyplot(make_chart(monthly_sales, "line", "Sales by Month"), clear_figure=True)

    with c2:
        if order_date_col is not None and profit_col is not None:
            monthly_profit = (filtered_df.dropna(subset=[order_date_col])
                              .assign(Month=lambda x: x[order_date_col].dt.to_period("M").astype(str))
                              .groupby("Month")[profit_col].sum().reset_index())
            st.pyplot(make_chart(monthly_profit, "line", "Profit by Month"), clear_figure=True)

    with c3:
        ship_data = (filtered_df.groupby("Ship Days")[sales_col].sum()
                     .reset_index().sort_values("Ship Days"))
        ship_data["Ship Days"] = ship_data["Ship Days"].astype(int).astype(str)
        st.pyplot(make_chart(ship_data, "bar", "Sales by Ship Days"), clear_figure=True)

    st.markdown('<div class="chart-row-gap"></div>', unsafe_allow_html=True)

    # ---- Row 3: category / sub-category / state ----
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        if category_col is not None:
            category_data = (filtered_df.groupby(category_col)[sales_col].sum()
                             .reset_index().sort_values(sales_col, ascending=False))
            st.pyplot(make_chart(category_data, "bar", "Sales by Category"), clear_figure=True)

    with c2:
        if subcategory_col is not None:
            subcategory_data = (filtered_df.groupby(subcategory_col)[sales_col].sum()
                                .reset_index().sort_values(sales_col, ascending=False).head(8))
            st.pyplot(make_chart(subcategory_data, "horizontal", "Sales by Sub-Category"), clear_figure=True)

    with c3:
        if state_col is not None:
            state_data = (filtered_df.groupby(state_col)[sales_col].sum()
                          .reset_index().sort_values(sales_col, ascending=False).head(8))
            st.pyplot(make_chart(state_data, "horizontal", "Top States by Sales"), clear_figure=True)

    # ---- US sales map ----
    if state_col is not None:
        st.markdown('<div class="map-space"></div>', unsafe_allow_html=True)

        map_data = (filtered_df.dropna(subset=[state_col])
                   .groupby(state_col)[sales_col].sum().reset_index())
        map_data.columns = ["State", "Sales"]
        map_data["State Code"] = map_data["State"].map(US_STATE_ABBR)
        map_data = map_data.dropna(subset=["State Code"])

        if not map_data.empty:
            fig_map = px.choropleth(
                map_data,
                locations="State Code",
                locationmode="USA-states",
                color="Sales",
                scope="usa",
                color_continuous_scale=["#DCE9FF", "#3478F6", "#173B8F"],
                hover_name="State",
                hover_data={"Sales": ":,.0f", "State Code": False}
            )
            fig_map.update_layout(
                height=300,
                margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="white",
                plot_bgcolor="white",
                coloraxis_colorbar=dict(title="Sales")
            )
            st.plotly_chart(fig_map, config={"displayModeBar": False})


# -----------------------------------------------------------------------
# PAGE 2: Forecasting
# -----------------------------------------------------------------------

else:

    st.markdown(
        """
        <div class="dashboard-header">
            <div class="dashboard-title">Sales Forecasting</div>
            <div class="title-line"></div>
            <div class="dashboard-subtitle">Monthly sales trend and future sales forecast</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if order_date_col is None:
        st.warning("Order Date column not found — forecasting needs a date column.")
        st.stop()

    forecast_df = (filtered_df.dropna(subset=[order_date_col])
                   .set_index(order_date_col)
                   .resample("MS")[sales_col].sum()
                   .reset_index())

    if len(forecast_df) < 6:
        st.warning("Forecast requires at least 6 months of sales data.")
        st.stop()

    # Simple linear trend forecast for the next 6 months
    FORECAST_MONTHS = 6

    y = forecast_df[sales_col].values
    x = np.arange(len(y))
    coefficients = np.polyfit(x, y, 1)

    future_x = np.arange(len(y), len(y) + FORECAST_MONTHS)
    predicted = np.maximum(np.polyval(coefficients, future_x), 0)

    future_dates = pd.date_range(
        start=forecast_df[order_date_col].max() + pd.offsets.MonthBegin(1),
        periods=FORECAST_MONTHS,
        freq="MS"
    )
    forecast_result = pd.DataFrame({"Month": future_dates, "Forecast Sales": predicted})

    fig, ax = plt.subplots(figsize=(10, 4), dpi=110)
    fig.patch.set_facecolor("white")

    ax.plot(forecast_df[order_date_col], forecast_df[sales_col],
            color="#3478F6", linewidth=2.5, marker="o", markersize=4, label="Actual Sales")
    ax.plot(future_dates, predicted,
            color="#8B4DE8", linewidth=2.5, linestyle="--", marker="o", markersize=5, label="Forecast")
    ax.axvline(forecast_df[order_date_col].max(), color="#AEB8C8", linestyle=":", linewidth=1.5)

    ax.set_title("Sales Forecast", loc="left", fontsize=14, fontweight="bold", color="#172A4D")
    ax.set_ylabel("Sales", color="#66758F")
    ax.grid(axis="y", alpha=0.14)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False)
    plt.tight_layout()

    st.pyplot(fig, clear_figure=True)

    st.markdown('<div class="forecast-heading">Forecasted Sales</div>', unsafe_allow_html=True)

    display_forecast = forecast_result.copy()
    display_forecast["Month"] = display_forecast["Month"].dt.strftime("%b %Y")
    display_forecast["Forecast Sales"] = display_forecast["Forecast Sales"].round(2)
    st.dataframe(display_forecast, hide_index=True)

    csv_data = forecast_result.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Forecast CSV",
        data=csv_data,
        file_name="sales_forecast.csv",
        mime="text/csv"
    )
 # =========================================================
# BUSINESS INSIGHTS - FINAL SECTION
# =========================================================

# ---------- CALCULATE INSIGHTS ----------

# Top Category
category_sales = df.groupby("Category")["Sales"].sum()
top_category = category_sales.idxmax()
top_category_sales = category_sales.max()

# Loss-Making Sub-Category
subcategory_profit = df.groupby("Sub-Category")["Profit"].sum()
loss_subcategory = subcategory_profit.idxmin()
loss_subcategory_profit = subcategory_profit.min()

# Best Region
region_profit = df.groupby("Region")["Profit"].sum()
best_region = region_profit.idxmax()
best_region_profit = region_profit.max()

# Top Segment
segment_sales = df.groupby("Segment")["Sales"].sum()
top_segment = segment_sales.idxmax()
top_segment_sales = segment_sales.max()

# Top Ship Mode
ship_sales = df.groupby("Ship Mode")["Sales"].sum()
best_ship_mode = ship_sales.idxmax()
best_ship_sales = ship_sales.max()

# Average Discount
average_discount = df["Discount"].mean() * 100


# =========================================================
# BUSINESS INSIGHTS TITLE
# =========================================================

st.markdown(
    """
    <div class="business-insights-title">
        🔎 Business Insights
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# FIRST ROW
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">📈 TOP CATEGORY</div>
            <div class="insight-value">{top_category}</div>
            <div class="insight-text">
                Sales: ${top_category_sales:,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">⚠️ LOSS-MAKING SUB-CATEGORY</div>
            <div class="insight-value">{loss_subcategory}</div>
            <div class="insight-text">
                Profit: ${loss_subcategory_profit:,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">🌍 BEST REGION</div>
            <div class="insight-value">{best_region}</div>
            <div class="insight-text">
                Profit: ${best_region_profit:,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# SECOND ROW
# =========================================================

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">👥 TOP SEGMENT</div>
            <div class="insight-value">{top_segment}</div>
            <div class="insight-text">
                Sales: ${top_segment_sales:,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col5:
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">🚚 TOP SHIP MODE</div>
            <div class="insight-value">{best_ship_mode}</div>
            <div class="insight-text">
                Sales: ${best_ship_sales:,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col6:
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">💸 AVERAGE DISCOUNT</div>
            <div class="insight-value">{average_discount:.1f}%</div>
            <div class="insight-text">
                Monitor discounts to protect profit.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )