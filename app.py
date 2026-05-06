from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "mogadishu_rent_dataset_100k.csv"
MODEL_PATH = BASE_DIR / "best_rent_model.joblib"
SUMMARY_PATH = BASE_DIR / "best_model_summary.json"
RANDOM_STATE = 42

ACCENT = "#F05A3D"
TEAL = "#009B8F"
GOLD = "#D99A22"
INK = "#13212E"
MIST = "#E7EEF4"
GREEN = "#2F9E73"


def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH).rename(columns={"price": "Price"})
    for column in ["NearBeach", "HasGarden"]:
        data[column] = data[column].astype(int)
    data["RentBand"] = pd.cut(
        data["Price"],
        bins=[0, 150, 250, 350, 450, np.inf],
        labels=["Starter", "Value", "Core", "Premium", "Upper"],
        include_lowest=True,
    )
    return data


def load_model():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        return joblib.load(MODEL_PATH)


def load_model_summary() -> dict:
    if not SUMMARY_PATH.exists():
        return {}
    with SUMMARY_PATH.open("r", encoding="utf-8") as summary_file:
        return json.load(summary_file)


def model_display_name(loaded_model, summary: dict) -> str:
    if summary.get("best_model"):
        return str(summary["best_model"])
    estimator = getattr(loaded_model, "named_steps", {}).get("model", loaded_model)
    return estimator.__class__.__name__


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_model_report(data: pd.DataFrame, loaded_model) -> dict:
    features = data.drop(columns=["Price", "RentBand"])
    target = data["Price"]
    x_train, x_temp, y_train, y_temp = train_test_split(
        features,
        target,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
    )
    x_trainval = pd.concat([x_train, x_val], axis=0)
    y_trainval = pd.concat([y_train, y_val], axis=0)
    train_pred = loaded_model.predict(x_trainval)
    test_pred = loaded_model.predict(x_test)
    test_plot = pd.DataFrame(
        {
            "Actual": y_test.to_numpy(),
            "Predicted": test_pred,
        }
    )
    test_plot["Absolute error"] = (test_plot["Actual"] - test_plot["Predicted"]).abs()
    importance_sample = x_test.sample(min(2000, len(x_test)), random_state=RANDOM_STATE)
    importance_target = y_test.loc[importance_sample.index]
    importance_result = permutation_importance(
        loaded_model,
        importance_sample,
        importance_target,
        scoring="neg_root_mean_squared_error",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    feature_importance = (
        pd.DataFrame(
            {
                "Feature": importance_sample.columns,
                "Importance": importance_result.importances_mean,
            }
        )
        .assign(Importance=lambda values: values["Importance"].clip(lower=0))
        .sort_values("Importance", ascending=False)
    )

    return {
        "train_rows": len(y_trainval),
        "test_rows": len(y_test),
        "train": regression_metrics(y_trainval, train_pred),
        "test": regression_metrics(y_test, test_pred),
        "test_plot": test_plot,
        "feature_importance": feature_importance,
    }


df = load_data()
model = load_model()
model_summary = load_model_summary()
model_name = model_display_name(model, model_summary)
model_report = build_model_report(df, model)

district_options = [
    {"label": district, "value": district}
    for district in sorted(df["Location"].unique())
]
property_options = [
    {"label": property_type, "value": property_type}
    for property_type in sorted(df["PropertyType"].unique())
]

price_min = int(np.floor(df["Price"].min()))
price_max = int(np.ceil(df["Price"].max()))
price_median = float(df["Price"].median())
price_average = float(df["Price"].mean())
starter_share = float((df["Price"] <= 200).mean() * 100)
beach_share = float(df["NearBeach"].mean() * 100)


def money(value: float) -> str:
    return f"${value:,.0f}"


def compact(value: float) -> str:
    return f"{value:,.0f}"


def clean_axis(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, Segoe UI, sans-serif", color=INK),
        margin=dict(l=16, r=16, t=34, b=24),
        hoverlabel=dict(bgcolor="white", font_size=13, font_color=INK),
        legend_title_text=None,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(19,33,46,0.08)", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def stat_card(label: str, value: str, note: str, tone: str = "coral") -> html.Div:
    return html.Div(
        [
            html.Div(label, className="stat-label"),
            html.Div(value, className="stat-value"),
            html.Div(note, className="stat-note"),
        ],
        className=f"stat-card stat-card--{tone}",
    )


def note(text: str) -> html.Div:
    return html.Div(
        [
            html.Span("Insight:", className="note-label"),
            html.Span(text),
        ],
        className="insight-note",
    )


def chart_panel(title: str, subtitle: str, figure: go.Figure, insight_text: str) -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Div(title, className="chart-title"),
                    html.Div(subtitle, className="chart-subtitle"),
                ],
                className="chart-header",
            ),
            dcc.Graph(figure=figure, config={"displayModeBar": False}, className="chart-graph"),
            note(insight_text),
        ],
        className="chart-card",
    )


def section_header(kicker: str, title: str, copy: str) -> html.Div:
    return html.Div(
        [
            html.Div(kicker, className="section-kicker"),
            html.H2(title, className="section-title"),
            html.P(copy, className="section-copy"),
        ],
        className="section-header",
    )


def price_distribution_figure(data: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        data,
        x="Price",
        nbins=42,
        color="RentBand",
        color_discrete_map={
            "Starter": "#7DD3FC",
            "Value": "#5EEAD4",
            "Core": "#FBBF24",
            "Premium": "#FB7185",
            "Upper": "#334155",
        },
    )
    fig.add_vline(
        x=price_median,
        line_dash="dash",
        line_color=INK,
        annotation_text="Median",
        annotation_position="top right",
    )
    fig.update_layout(bargap=0.04, xaxis_title="Monthly rent", yaxis_title="Homes")
    return clean_axis(fig)


def district_ladder_figure(data: pd.DataFrame) -> go.Figure:
    district = (
        data.groupby("Location", as_index=False)
        .agg(AvgRent=("Price", "mean"), Homes=("Price", "size"))
        .sort_values("AvgRent")
    )
    fig = px.bar(
        district,
        x="AvgRent",
        y="Location",
        orientation="h",
        color="AvgRent",
        color_continuous_scale=["#D6F5EF", TEAL, ACCENT, INK],
        text=district["AvgRent"].map(money),
        hover_data={"Homes": True, "AvgRent": ":.2f", "Location": False},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Average monthly rent",
        yaxis_title=None,
    )
    return clean_axis(fig)


def bedroom_curve_figure(data: pd.DataFrame) -> go.Figure:
    bedroom = (
        data.groupby(["Bedrooms", "PropertyType"], as_index=False)
        .agg(AvgRent=("Price", "mean"), Homes=("Price", "size"))
        .sort_values("Bedrooms")
    )
    fig = px.line(
        bedroom,
        x="Bedrooms",
        y="AvgRent",
        color="PropertyType",
        markers=True,
        color_discrete_map={"Apartment": TEAL, "House": ACCENT, "Villa": INK},
        hover_data={"Homes": True, "AvgRent": ":.2f"},
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=8))
    fig.update_layout(xaxis_title="Bedrooms", yaxis_title="Average monthly rent")
    return clean_axis(fig)


def property_mix_figure(data: pd.DataFrame) -> go.Figure:
    mix = (
        data.groupby("PropertyType", as_index=False)
        .agg(Homes=("Price", "size"), AvgRent=("Price", "mean"))
        .sort_values("Homes", ascending=False)
    )
    fig = px.pie(
        mix,
        names="PropertyType",
        values="Homes",
        hole=0.58,
        color="PropertyType",
        color_discrete_map={"Apartment": TEAL, "House": ACCENT, "Villa": GOLD},
        custom_data=["AvgRent"],
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Homes: %{value:,}<br>Average rent: $%{customdata[0]:,.0f}<extra></extra>",
    )
    fig.update_layout(showlegend=False)
    return clean_axis(fig)


def feature_importance_figure() -> go.Figure:
    labels = {
        "Area_sq_m": "Area",
        "NearTown_km": "Distance to town",
        "NearRoad_km": "Distance to road",
        "NearBeach": "Near beach",
        "YearBuilt": "Year built",
        "HasGarden": "Garden",
        "PropertyType": "Property type",
        "NumberOfFloors": "Floors",
        "ParkingSpace": "Parking",
        "SecurityLevel": "Security",
        "NearbyFacilities": "Facilities",
    }
    importance = model_report["feature_importance"].copy()
    importance["Feature"] = importance["Feature"].replace(labels)
    importance = importance.head(10).sort_values("Importance", ascending=True)
    importance["Label"] = importance["Importance"].map(lambda value: f"+${value:.2f}")

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale=["#D6F5EF", TEAL, GOLD, ACCENT],
        text="Label",
        hover_data={"Importance": ":.3f", "Feature": False},
    )
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>RMSE increase: $%{x:.3f}<extra></extra>",
    )
    fig.update_layout(
        xaxis_title="RMSE increase when feature is shuffled",
        yaxis_title=None,
        coloraxis_showscale=False,
    )
    return clean_axis(fig)


def model_performance_figure() -> go.Figure:
    plot_data = model_report["test_plot"]
    if len(plot_data) > 5000:
        plot_data = plot_data.sample(5000, random_state=RANDOM_STATE)

    axis_min = float(np.floor((plot_data[["Actual", "Predicted"]].min().min() - 15) / 10) * 10)
    axis_max = float(np.ceil((plot_data[["Actual", "Predicted"]].max().max() + 15) / 10) * 10)

    fig = px.scatter(
        plot_data,
        x="Actual",
        y="Predicted",
        color="Absolute error",
        color_continuous_scale=["#D6F5EF", GOLD, ACCENT],
        opacity=0.62,
        hover_data={
            "Actual": ":.2f",
            "Predicted": ":.2f",
            "Absolute error": ":.2f",
        },
    )
    fig.add_trace(
        go.Scatter(
            x=[axis_min, axis_max],
            y=[axis_min, axis_max],
            mode="lines",
            name="Perfect prediction",
            line=dict(color=INK, width=2, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        xaxis_title="Actual monthly rent",
        yaxis_title="Predicted monthly rent",
        coloraxis_colorbar=dict(title="Abs. error"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=24, r=24, t=42, b=38),
    )
    fig = clean_axis(fig)
    fig.update_layout(margin=dict(l=24, r=24, t=42, b=38))
    fig.update_xaxes(range=[axis_min, axis_max], constrain="domain")
    fig.update_yaxes(range=[axis_min, axis_max])
    return fig


def model_metric_item(label: str, value: str, formula: str, detail: str) -> html.Div:
    return html.Div(
        [
            html.Div(label, className="model-result-label"),
            html.Div(value, className="model-result-value"),
            html.Div(formula, className="model-result-formula"),
            html.Div(detail, className="model-result-detail"),
        ],
        className="model-result",
    )


def model_performance_card() -> html.Div:
    train = model_report["train"]
    test = model_report["test"]
    return html.Div(
        [
            html.Div(
                [
                    html.Div("Actual vs predicted rent", className="chart-title"),
                    html.Div(
                        "Held-out test set predictions from the model used in this dashboard.",
                        className="chart-subtitle",
                    ),
                ],
                className="chart-header",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Model used", className="model-pill-label"),
                            html.Div(model_name, className="model-pill-value"),
                        ],
                        className="model-pill",
                    ),
                    html.Div(
                        [
                            html.Div("Train + validation", className="model-pill-label"),
                            html.Div(f"{model_report['train_rows']:,}", className="model-pill-value"),
                        ],
                        className="model-pill",
                    ),
                    html.Div(
                        [
                            html.Div("Test rows", className="model-pill-label"),
                            html.Div(f"{model_report['test_rows']:,}", className="model-pill-value"),
                        ],
                        className="model-pill",
                    ),
                    html.Div(
                        [
                            html.Div("Test R2", className="model-pill-label"),
                            html.Div(f"{test['R2']:.4f}", className="model-pill-value"),
                        ],
                        className="model-pill",
                    ),
                ],
                className="model-meta-grid",
            ),
            dcc.Graph(
                figure=model_performance_figure(),
                config={"displayModeBar": False},
                className="chart-graph chart-graph--performance",
            ),
            html.Div(
                [
                    model_metric_item(
                        "Test MAE",
                        f"${test['MAE']:.2f}",
                        "MAE = average |actual - predicted|",
                        "On average, the model misses by about this amount on unseen test data.",
                    ),
                    model_metric_item(
                        "Test RMSE",
                        f"${test['RMSE']:.2f}",
                        "RMSE = sqrt(mean(error^2))",
                        "This metric strongly reflects larger prediction errors; lower is better.",
                    ),
                    model_metric_item(
                        "Test R2",
                        f"{test['R2']:.4f} ({test['R2'] * 100:.2f}%)",
                        "R2 = explained variance score",
                        "This shows how much of the rent pattern the model captures on the test set.",
                    ),
                    model_metric_item(
                        "Train MAE / RMSE / R2",
                        f"${train['MAE']:.2f} / ${train['RMSE']:.2f} / {train['R2']:.4f}",
                        "Calculated on train + validation rows",
                        "Use this beside the test score to check whether the model generalizes well.",
                    ),
                ],
                className="model-results-grid",
            ),
            note(
                "How to explain the scatter: the dashed line is a perfect prediction. Points close to the line are accurate predictions; points farther away show model error."
            ),
        ],
        className="chart-card model-performance-card",
    )


def build_overview_tab() -> html.Div:
    return html.Div(
        [
            section_header(
                "Rent pulse",
                "A clean story of Mogadishu rental movement",
                "Four headline views make the market easy to explain: price range, district ladder, home size, and property mix.",
            ),
            html.Div(
                [
                    stat_card("Homes analyzed", compact(len(df)), "Full rent dataset", "teal"),
                    stat_card("Median rent", money(price_median), "Middle of the market", "coral"),
                    stat_card("Starter share", f"{starter_share:.1f}%", "Homes at $200 or below", "gold"),
                    stat_card("Near beach", f"{beach_share:.1f}%", "Listings with beach access", "green"),
                ],
                className="stat-grid",
            ),
            html.Div(
                [
                    chart_panel(
                        "Market rent distribution",
                        "How listings are spread from starter rents to upper-range homes.",
                        price_distribution_figure(df),
                        "the median line shows the market center, while the colored bars show whether most homes are affordable, core, or premium.",
                    ),
                    chart_panel(
                        "District rent ladder",
                        "Average rent by district, ordered from lower to higher.",
                        district_ladder_figure(df),
                        "Use this to compare locations quickly. Districts at the top command higher average rent, often because of access, demand, or larger homes.",
                    ),
                    chart_panel(
                        "Bedroom price curve",
                        "Average rent change as bedrooms increase across home types.",
                        bedroom_curve_figure(df),
                        "This explains the size premium. The line shape shows whether extra bedrooms create a steady rise or a sharper jump for a specific home type.",
                    ),
                    chart_panel(
                        "Property type mix",
                        "Share of apartments, houses, and villas in the dataset.",
                        property_mix_figure(df),
                        "This gives the audience context before comparing prices: a market with many apartments behaves differently from one led by villas.",
                    ),
                ],
                className="dashboard-grid dashboard-grid--two",
            ),
        ],
        className="tab-page",
    )


def empty_figure(title: str = "No matching data") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=title,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=16, color="#64748B"),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return clean_axis(fig)


def build_explorer_tab() -> html.Div:
    price_marks = {value: f"${value}" for value in range(100, 601, 100)}
    return html.Div(
        [
            section_header(
                "District explorer",
                "Filter the rental market and explain the selected story",
                "The explorer is built for live presentation: choose a district, home type, and rent range, then the charts reshape around that slice.",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Market filters", className="panel-title"),
                            html.Label("District", className="control-label"),
                            dcc.Dropdown(
                                id="district-filter",
                                options=[{"label": "All districts", "value": "All"}] + district_options,
                                value="All",
                                clearable=False,
                            ),
                            html.Label("Property type", className="control-label control-label--spaced"),
                            dcc.Dropdown(
                                id="property-filter",
                                options=[{"label": "All types", "value": "All"}] + property_options,
                                value="All",
                                clearable=False,
                            ),
                            html.Label("Monthly rent range", className="control-label control-label--spaced"),
                            dcc.RangeSlider(
                                id="price-filter",
                                min=price_min,
                                max=price_max,
                                value=[price_min, price_max],
                                marks=price_marks,
                                tooltip={"placement": "bottom", "always_visible": False},
                            ),
                        ],
                        className="filter-panel",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(id="explorer-stat-1"),
                                    html.Div(id="explorer-stat-2"),
                                    html.Div(id="explorer-stat-3"),
                                ],
                                className="mini-stat-row",
                            ),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Div("Size vs rent", className="chart-title"),
                                            html.Div("Each point is a listing, colored by property type.", className="chart-subtitle"),
                                            dcc.Graph(id="scatter-figure", config={"displayModeBar": False}, className="chart-graph"),
                                            note("Use the slope of the cloud to show whether larger homes are consistently more expensive in this selected slice."),
                                        ],
                                        className="chart-card",
                                    ),
                                    html.Div(
                                        [
                                            html.Div("Rent spread", className="chart-title"),
                                            html.Div("Box plot showing typical rent and outliers.", className="chart-subtitle"),
                                            dcc.Graph(id="box-figure", config={"displayModeBar": False}, className="chart-graph"),
                                            note("The box shows the normal range. Long whiskers or points outside the box make price volatility easy to discuss."),
                                        ],
                                        className="chart-card",
                                    ),
                                    html.Div(
                                        [
                                            html.Div("District comparison", className="chart-title"),
                                            html.Div("Average rent for matching homes by district.", className="chart-subtitle"),
                                            dcc.Graph(id="district-figure", config={"displayModeBar": False}, className="chart-graph"),
                                            note("This turns the selected filters into a fairer area comparison, because every district is measured on the same criteria."),
                                        ],
                                        className="chart-card",
                                    ),
                                    html.Div(
                                        [
                                            html.Div("Build year trend", className="chart-title"),
                                            html.Div("Average rent by year built for selected homes.", className="chart-subtitle"),
                                            dcc.Graph(id="year-figure", config={"displayModeBar": False}, className="chart-graph"),
                                            note("This helps explain whether newer homes receive a rent premium in the filtered market."),
                                        ],
                                        className="chart-card",
                                    ),
                                ],
                                className="dashboard-grid dashboard-grid--two",
                            ),
                            html.Div(
                                [
                                    html.Div("Featured matching homes", className="chart-title"),
                                    html.Div("The highest-rent examples from the active selection.", className="chart-subtitle"),
                                    dash_table.DataTable(
                                        id="market-table",
                                        page_size=7,
                                        sort_action="native",
                                        style_as_list_view=True,
                                        style_table={"overflowX": "auto"},
                                        style_header={
                                            "backgroundColor": "#F3F6F8",
                                            "fontWeight": "700",
                                            "border": "0",
                                        },
                                        style_cell={
                                            "fontFamily": "Manrope, Segoe UI, sans-serif",
                                            "fontSize": "13px",
                                            "padding": "12px",
                                            "border": "0",
                                            "borderBottom": "1px solid rgba(19,33,46,0.08)",
                                            "textAlign": "left",
                                        },
                                    ),
                                    note("Close the section with real examples: this table makes the chart story feel concrete."),
                                ],
                                className="table-card",
                            ),
                        ],
                        className="explorer-main",
                    ),
                ],
                className="explorer-layout",
            ),
        ],
        className="tab-page",
    )


def build_prediction_tab() -> html.Div:
    year_marks = {
        int(df["YearBuilt"].min()): str(int(df["YearBuilt"].min())),
        2010: "2010",
        2026: "2026",
    }
    return html.Div(
        [
            section_header(
                "AI rent check",
                "Estimate rent and explain the result against the market",
                "The model turns property details into a rent estimate, then compares it with district and dataset benchmarks.",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div("Property details", className="panel-title"),
                                    html.Div(
                                        [
                                            html.Div(
                                                [
                                                    html.Label("Location", className="control-label"),
                                                    dcc.Dropdown(
                                                        id="input-location",
                                                        options=district_options,
                                                        value=sorted(df["Location"].unique())[0],
                                                        clearable=False,
                                                    ),
                                                ],
                                                className="field",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Property type", className="control-label"),
                                                    dcc.Dropdown(
                                                        id="input-property-type",
                                                        options=property_options,
                                                        value=sorted(df["PropertyType"].unique())[0],
                                                        clearable=False,
                                                    ),
                                                ],
                                                className="field",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Area in sq m", className="control-label"),
                                                    dcc.Slider(
                                                        id="input-area",
                                                        min=float(df["Area_sq_m"].min()),
                                                        max=float(df["Area_sq_m"].max()),
                                                        value=float(df["Area_sq_m"].median()),
                                                        marks=None,
                                                        tooltip={"placement": "bottom", "always_visible": False},
                                                    ),
                                                ],
                                                className="field field--wide",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Year built", className="control-label"),
                                                    dcc.Slider(
                                                        id="input-year",
                                                        min=int(df["YearBuilt"].min()),
                                                        max=2026,
                                                        value=2026,
                                                        marks=year_marks,
                                                        tooltip={"placement": "bottom", "always_visible": False},
                                                    ),
                                                ],
                                                className="field field--wide",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Bedrooms", className="control-label"),
                                                    dcc.Dropdown(
                                                        id="input-bedrooms",
                                                        options=[{"label": str(v), "value": int(v)} for v in sorted(df["Bedrooms"].unique())],
                                                        value=int(df["Bedrooms"].median()),
                                                        clearable=False,
                                                    ),
                                                ],
                                                className="field",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Bathrooms", className="control-label"),
                                                    dcc.Dropdown(
                                                        id="input-bathrooms",
                                                        options=[{"label": str(v), "value": int(v)} for v in sorted(df["Bathrooms"].unique())],
                                                        value=int(df["Bathrooms"].median()),
                                                        clearable=False,
                                                    ),
                                                ],
                                                className="field",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Floors", className="control-label"),
                                                    dcc.Dropdown(
                                                        id="input-floors",
                                                        options=[{"label": str(v), "value": int(v)} for v in sorted(df["NumberOfFloors"].unique())],
                                                        value=int(df["NumberOfFloors"].median()),
                                                        clearable=False,
                                                    ),
                                                ],
                                                className="field",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Parking spaces", className="control-label"),
                                                    dcc.Dropdown(
                                                        id="input-parking",
                                                        options=[{"label": str(v), "value": int(v)} for v in sorted(df["ParkingSpace"].unique())],
                                                        value=int(df["ParkingSpace"].median()),
                                                        clearable=False,
                                                    ),
                                                ],
                                                className="field",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Distance to town", className="control-label"),
                                                    dcc.Slider(
                                                        id="input-town-distance",
                                                        min=float(df["NearTown_km"].min()),
                                                        max=float(df["NearTown_km"].max()),
                                                        value=float(df["NearTown_km"].median()),
                                                        marks=None,
                                                        tooltip={"placement": "bottom", "always_visible": False},
                                                    ),
                                                ],
                                                className="field field--wide",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Distance to road", className="control-label"),
                                                    dcc.Slider(
                                                        id="input-road-distance",
                                                        min=float(df["NearRoad_km"].min()),
                                                        max=float(df["NearRoad_km"].max()),
                                                        value=float(df["NearRoad_km"].median()),
                                                        marks=None,
                                                        tooltip={"placement": "bottom", "always_visible": False},
                                                    ),
                                                ],
                                                className="field field--wide",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Security level", className="control-label"),
                                                    dcc.Slider(
                                                        id="input-security",
                                                        min=int(df["SecurityLevel"].min()),
                                                        max=int(df["SecurityLevel"].max()),
                                                        value=int(df["SecurityLevel"].median()),
                                                        marks={int(v): str(int(v)) for v in sorted(df["SecurityLevel"].unique())},
                                                    ),
                                                ],
                                                className="field",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Nearby facilities", className="control-label"),
                                                    dcc.Slider(
                                                        id="input-facilities",
                                                        min=int(df["NearbyFacilities"].min()),
                                                        max=int(df["NearbyFacilities"].max()),
                                                        value=int(df["NearbyFacilities"].median()),
                                                        marks={int(v): str(int(v)) for v in sorted(df["NearbyFacilities"].unique())},
                                                    ),
                                                ],
                                                className="field",
                                            ),
                                            html.Div(
                                                [
                                                    html.Label("Extra features", className="control-label"),
                                                    dcc.Checklist(
                                                        id="input-binary",
                                                        options=[
                                                            {"label": "Near beach", "value": "near_beach"},
                                                            {"label": "Has garden", "value": "has_garden"},
                                                        ],
                                                        value=["has_garden"],
                                                        className="checklist",
                                                    ),
                                                ],
                                                className="field field--wide",
                                            ),
                                        ],
                                        className="form-grid",
                                    ),
                                ],
                                className="input-panel",
                            ),
                            html.Div(
                                [
                                    html.Div("Feature importance", className="chart-title"),
                                    html.Div("The features the rent model relies on most.", className="chart-subtitle"),
                                    dcc.Graph(figure=feature_importance_figure(), config={"displayModeBar": False}, className="chart-graph chart-graph--feature"),
                                    note("This chart shows which features the model is most sensitive to. A longer bar means the RMSE increases more when that feature is shuffled."),
                                ],
                                className="chart-card",
                            ),
                        ],
                        className="prediction-left",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div("Estimated monthly rent", className="result-label"),
                                    html.Div(id="prediction-value", className="prediction-value"),
                                    html.Div(id="prediction-band", className="prediction-band"),
                                    html.P(id="prediction-copy", className="prediction-copy"),
                                ],
                                className="result-panel",
                            ),
                            html.Div(
                                [
                                    html.Div(id="result-stat-1"),
                                    html.Div(id="result-stat-2"),
                                ],
                                className="mini-stat-row mini-stat-row--two",
                            ),
                            html.Div(
                                [
                                    html.Div("Rent comparison", className="chart-title"),
                                    html.Div("Estimated rent against market benchmarks.", className="chart-subtitle"),
                                    dcc.Graph(id="prediction-context-chart", config={"displayModeBar": False}, className="chart-graph chart-graph--short"),
                                    note("The strongest presentation angle is comparison: show whether this home sits above or below similar homes, its district, and the full market."),
                                ],
                                className="chart-card",
                            ),
                            html.Div(
                                [
                                    html.Div("Similar homes distribution", className="chart-title"),
                                    html.Div("Where comparable listings sit around the prediction.", className="chart-subtitle"),
                                    dcc.Graph(id="similar-chart", config={"displayModeBar": False}, className="chart-graph chart-graph--short"),
                                    note("This chart gives confidence context. If the estimate lands inside the dense part of the distribution, it is easier to defend."),
                                ],
                                className="chart-card",
                            ),
                        ],
                        className="prediction-side",
                    ),
                ],
                className="prediction-layout",
            ),
            model_performance_card(),
        ],
        className="tab-page",
    )


app = Dash(
    __name__,
    external_stylesheets=[
        "https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap"
    ],
    title="Mogadishu Rent Intelligence",
)
server = app.server

TAB_VISIBLE = {"display": "block"}
TAB_HIDDEN = {"display": "none"}

app.layout = html.Div(
    [
        html.Div(
            [
                html.Div(
                    [
                        html.Div(className="hero-slide hero-slide--1"),
                        html.Div(className="hero-slide hero-slide--2"),
                        html.Div(className="hero-slide hero-slide--3"),
                        html.Div(className="hero-slide hero-slide--4"),
                    ],
                    className="hero-slideshow",
                ),
                html.Div(className="hero-overlay"),
                html.Div(
                    [
                        html.Div("MOGADISHU RENTAL ANALYTICS", className="hero-kicker"),
                        html.H1("Rent Intelligence Dashboard", className="hero-title"),
                        html.P(
                            "A presentation-ready dashboard for rental prices, district patterns, and AI-powered rent estimates in Mogadishu.",
                            className="hero-copy",
                        ),
                        html.Div(
                            [
                                html.Span("Simulated Data", className="hero-warning-label"),
                                html.Span(
                                    "Warning: This dashboard uses synthetic data and does not reflect exact real-world house rent prices.",
                                    className="hero-warning-text",
                                ),
                            ],
                            className="hero-warning",
                        ),
                    ],
                    className="hero-copy-wrap",
                ),
                html.Div(
                    [
                        html.Div("Market median", className="hero-card-label"),
                        html.Div(money(price_median), className="hero-card-value"),
                        html.Div(
                            f"{len(df):,} homes across {df['Location'].nunique()} districts",
                            className="hero-card-note",
                        ),
                    ],
                    className="hero-card",
                ),
            ],
            className="hero",
        ),
        dcc.Tabs(
            id="main-tabs",
            value="overview",
            className="tabs",
            children=[
                dcc.Tab(label="Rental Pulse", value="overview", className="tab", selected_className="tab--selected"),
                dcc.Tab(label="District Explorer", value="explorer", className="tab", selected_className="tab--selected"),
                dcc.Tab(label="AI Rent Check", value="prediction", className="tab", selected_className="tab--selected"),
            ],
        ),
        html.Div(build_overview_tab(), id="overview-tab", style=TAB_VISIBLE),
        html.Div(build_explorer_tab(), id="explorer-tab", style=TAB_HIDDEN),
        html.Div(build_prediction_tab(), id="prediction-tab", style=TAB_HIDDEN),
        html.Div(
            "Synthetic dataset for demonstration and model presentation. Use as analytical guidance, not as official market valuation.",
            className="footer-note",
        ),
    ],
    className="app-shell",
)


@app.callback(
    Output("overview-tab", "style"),
    Output("explorer-tab", "style"),
    Output("prediction-tab", "style"),
    Input("main-tabs", "value"),
)
def show_active_tab(active_tab: str):
    if active_tab == "explorer":
        return TAB_HIDDEN, TAB_VISIBLE, TAB_HIDDEN
    if active_tab == "prediction":
        return TAB_HIDDEN, TAB_HIDDEN, TAB_VISIBLE
    return TAB_VISIBLE, TAB_HIDDEN, TAB_HIDDEN


def apply_market_filters(district: str, property_type: str, price_range: list[int]) -> pd.DataFrame:
    filtered = df[(df["Price"] >= price_range[0]) & (df["Price"] <= price_range[1])].copy()
    if district != "All":
        filtered = filtered[filtered["Location"] == district]
    if property_type != "All":
        filtered = filtered[filtered["PropertyType"] == property_type]
    return filtered


def mini_stat(label: str, value: str, detail: str) -> html.Div:
    return html.Div(
        [
            html.Div(value, className="mini-stat-value"),
            html.Div(label, className="mini-stat-label"),
            html.Div(detail, className="mini-stat-detail"),
        ],
        className="mini-stat",
    )


@app.callback(
    Output("explorer-stat-1", "children"),
    Output("explorer-stat-2", "children"),
    Output("explorer-stat-3", "children"),
    Output("scatter-figure", "figure"),
    Output("box-figure", "figure"),
    Output("district-figure", "figure"),
    Output("year-figure", "figure"),
    Output("market-table", "data"),
    Output("market-table", "columns"),
    Input("district-filter", "value"),
    Input("property-filter", "value"),
    Input("price-filter", "value"),
)
def update_market_explorer(district: str, property_type: str, price_range: list[int]):
    filtered = apply_market_filters(district, property_type, price_range)

    if filtered.empty:
        empty = empty_figure()
        return (
            mini_stat("Homes shown", "0", "No matching listings"),
            mini_stat("Average rent", "$0", "No matching listings"),
            mini_stat("Average size", "0 sqm", "No matching listings"),
            empty,
            empty,
            empty,
            empty,
            [],
            [{"name": "No data", "id": "no_data"}],
        )

    sample_size = min(3500, len(filtered))
    scatter_data = filtered.sample(sample_size, random_state=22) if len(filtered) > sample_size else filtered
    scatter = px.scatter(
        scatter_data,
        x="Area_sq_m",
        y="Price",
        color="PropertyType",
        size="Bedrooms",
        size_max=14,
        opacity=0.72,
        hover_data=["Location", "Bedrooms", "Bathrooms", "YearBuilt"],
        color_discrete_map={"Apartment": TEAL, "House": ACCENT, "Villa": GOLD},
    )
    scatter.update_layout(xaxis_title="Area (sq m)", yaxis_title="Monthly rent")
    scatter = clean_axis(scatter)

    if filtered["PropertyType"].nunique() > 1:
        box_x = "PropertyType"
        box_title = "PropertyType"
    else:
        box_x = "Bedrooms"
        box_title = "Bedrooms"
    box = px.box(
        filtered,
        x=box_x,
        y="Price",
        color=box_x,
        color_discrete_sequence=[TEAL, ACCENT, GOLD, INK, GREEN, "#7C3AED"],
        points=False,
    )
    box.update_layout(xaxis_title=box_title.replace("_", " "), yaxis_title="Monthly rent", showlegend=False)
    box = clean_axis(box)

    district_focus = (
        filtered.groupby("Location", as_index=False)
        .agg(AvgRent=("Price", "mean"), Homes=("Price", "size"))
        .sort_values("AvgRent")
    )
    district_chart = px.bar(
        district_focus,
        x="AvgRent",
        y="Location",
        orientation="h",
        color="AvgRent",
        color_continuous_scale=["#E0F7F3", TEAL, ACCENT, INK],
        hover_data={"Homes": True, "AvgRent": ":.2f"},
    )
    district_chart.update_layout(
        xaxis_title="Average monthly rent",
        yaxis_title=None,
        coloraxis_showscale=False,
    )
    district_chart = clean_axis(district_chart)

    yearly = (
        filtered.groupby("YearBuilt", as_index=False)
        .agg(AvgRent=("Price", "mean"), Homes=("Price", "size"))
        .sort_values("YearBuilt")
    )
    year_chart = px.line(
        yearly,
        x="YearBuilt",
        y="AvgRent",
        markers=True,
        hover_data={"Homes": True, "AvgRent": ":.2f"},
    )
    year_chart.update_traces(line=dict(color=ACCENT, width=3), marker=dict(size=7, color=TEAL))
    year_chart.update_layout(xaxis_title="Year built", yaxis_title="Average monthly rent")
    year_chart = clean_axis(year_chart)

    preview_cols = [
        "Location",
        "PropertyType",
        "Area_sq_m",
        "Bedrooms",
        "Bathrooms",
        "YearBuilt",
        "NearTown_km",
        "Price",
    ]
    preview = filtered.sort_values("Price", ascending=False).head(12)[preview_cols].copy()
    preview["Price"] = preview["Price"].map(money)
    preview["Area_sq_m"] = preview["Area_sq_m"].map(lambda value: f"{value:,.0f}")
    preview["NearTown_km"] = preview["NearTown_km"].map(lambda value: f"{value:.1f}")
    columns = [{"name": col.replace("_", " "), "id": col} for col in preview.columns]

    return (
        mini_stat("Homes shown", f"{len(filtered):,}", "Active filter result"),
        mini_stat("Average rent", money(filtered["Price"].mean()), "Filtered market mean"),
        mini_stat("Average size", f"{filtered['Area_sq_m'].mean():.0f} sqm", "Filtered home size"),
        scatter,
        box,
        district_chart,
        year_chart,
        preview.to_dict("records"),
        columns,
    )


def similar_homes(
    location: str,
    property_type: str,
    bedrooms: int,
    area: float,
) -> pd.DataFrame:
    lower_area = area * 0.8
    upper_area = area * 1.2
    similar = df[
        (df["Location"] == location)
        & (df["PropertyType"] == property_type)
        & (df["Bedrooms"].between(max(1, bedrooms - 1), bedrooms + 1))
        & (df["Area_sq_m"].between(lower_area, upper_area))
    ].copy()
    if len(similar) < 20:
        similar = df[
            (df["PropertyType"] == property_type)
            & (df["Bedrooms"].between(max(1, bedrooms - 1), bedrooms + 1))
            & (df["Area_sq_m"].between(lower_area * 0.9, upper_area * 1.1))
        ].copy()
    return similar


@app.callback(
    Output("prediction-value", "children"),
    Output("prediction-band", "children"),
    Output("prediction-copy", "children"),
    Output("result-stat-1", "children"),
    Output("result-stat-2", "children"),
    Output("prediction-context-chart", "figure"),
    Output("similar-chart", "figure"),
    Input("input-location", "value"),
    Input("input-property-type", "value"),
    Input("input-area", "value"),
    Input("input-year", "value"),
    Input("input-bedrooms", "value"),
    Input("input-bathrooms", "value"),
    Input("input-floors", "value"),
    Input("input-town-distance", "value"),
    Input("input-road-distance", "value"),
    Input("input-parking", "value"),
    Input("input-security", "value"),
    Input("input-facilities", "value"),
    Input("input-binary", "value"),
)
def update_prediction(
    location: str,
    property_type: str,
    area: float,
    year: int,
    bedrooms: int,
    bathrooms: int,
    floors: int,
    town_distance: float,
    road_distance: float,
    parking: int,
    security: int,
    facilities: int,
    binary_flags: list[str] | None,
):
    binary_flags = binary_flags or []
    record = pd.DataFrame(
        [
            {
                "Area_sq_m": area,
                "Bedrooms": bedrooms,
                "Bathrooms": bathrooms,
                "Location": location,
                "NearTown_km": town_distance,
                "NearRoad_km": road_distance,
                "NearBeach": int("near_beach" in binary_flags),
                "YearBuilt": year,
                "HasGarden": int("has_garden" in binary_flags),
                "PropertyType": property_type,
                "NumberOfFloors": floors,
                "ParkingSpace": parking,
                "SecurityLevel": security,
                "NearbyFacilities": facilities,
            }
        ]
    )
    estimated_price = float(model.predict(record)[0])
    estimated_price = max(price_min, min(price_max, estimated_price))

    district_slice = df[df["Location"] == location]
    district_median = float(district_slice["Price"].median())
    similar = similar_homes(location, property_type, bedrooms, area)
    similar_median = float(similar["Price"].median()) if not similar.empty else price_median
    delta = ((estimated_price - price_median) / price_median) * 100

    if estimated_price >= df["Price"].quantile(0.75):
        band = "Premium rent range"
        band_class = "Above the market middle"
    elif estimated_price >= df["Price"].quantile(0.40):
        band = "Core rent range"
        band_class = "Close to the market middle"
    else:
        band = "Starter rent range"
        band_class = "Below the market middle"

    comparison = pd.DataFrame(
        {
            "Benchmark": ["This home", "Similar homes", f"{location} median", "Dataset median"],
            "Rent": [estimated_price, similar_median, district_median, price_median],
        }
    )
    comparison_fig = px.bar(
        comparison,
        x="Benchmark",
        y="Rent",
        color="Benchmark",
        text=comparison["Rent"].map(money),
        color_discrete_sequence=[ACCENT, TEAL, GOLD, INK],
    )
    comparison_fig.update_traces(textposition="outside", cliponaxis=False)
    comparison_fig.update_layout(xaxis_title=None, yaxis_title="Monthly rent", showlegend=False)
    comparison_fig = clean_axis(comparison_fig)

    similar_fig = px.histogram(
        similar if not similar.empty else df.sample(800, random_state=3),
        x="Price",
        nbins=28,
        color_discrete_sequence=[TEAL],
    )
    similar_fig.add_vline(
        x=estimated_price,
        line_dash="dash",
        line_color=ACCENT,
        annotation_text="Estimate",
        annotation_position="top right",
    )
    similar_fig.update_layout(xaxis_title="Monthly rent", yaxis_title="Similar homes")
    similar_fig = clean_axis(similar_fig)

    copy = (
        f"{band_class}. The estimate is {delta:+.1f}% compared with the dataset median, "
        f"and it is compared against {len(similar):,} similar listings."
    )

    return (
        money(estimated_price),
        band,
        copy,
        mini_stat("vs dataset median", f"{delta:+.1f}%", "Model estimate difference"),
        mini_stat(f"{location} median", money(district_median), "District benchmark"),
        comparison_fig,
        similar_fig,
    )


if __name__ == "__main__":
    app.run(debug=False, port=8060)
