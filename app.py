import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import pandas as pd
import base64, os
# ===================== Tab1 (Comparative Results) =====================
df_ucth = pd.read_csv("assets/metrics_UCTH.csv")
df_wdbc = pd.read_csv("assets/metrics_WDBC.csv")

METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]

def dataset_info_text(name):
    if name == "UCTH":
        return "213 samples, 11 features, collected from UCTH Cancer Registry (2019–2021)."
    else:
        return "WDBC — 569 samples, 30 features, extracted from FNA images, used for tumor classification"
# ===================== Tab2 (Model-wise Results - IMAGES) =====================
MODELS = ["svm", "lr", "dt", "rf", "adaboost", "xgboost", "nb", "knn", "stacking", "voting", "mlp"]
DATASETS = ["ucth", "wdbc"]

ASSETS_DIR = "assets"

def load_image(filename):
   
    path = os.path.join(ASSETS_DIR, filename)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    else:
        return None


# ===================== Tab3 (XAI: SHAP/LIME - IMAGES) =====================
SHAP_MODELS = ["rf", "dt", "xgboost"]
LIME_MODELS = ["lr", "svm", "adaboost", "knn", "nb", "stacking", "voting", "mlp"]

def b64(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()
# ===================== App Init =====================
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG])
# ===================== Layout =====================
app.layout = dbc.Container([
    html.H2("Breast Cancer Prediction Dashboard",
            style={"textAlign": "center", "marginTop": "20px", "marginBottom": "20px",
                   "fontFamily": "Tahoma", "color": "#FFD700"}),

    dcc.Tabs([

        # --------- TAB 1 ---------
        dcc.Tab(label="Comparative Results", children=[
            dbc.Row([  
                # Adding labels for dataset and model selection
                dbc.Col(html.H5("Select Dataset", style={"textAlign": "center", "marginTop": "10px"}), width=4),
                dbc.Col(html.H5("Select Metric", style={"textAlign": "center", "marginTop": "10px"}), width=4),
            ], className="mb-4"),
            
            dbc.Row([  
                dbc.Col(dcc.Dropdown(
                    id="dataset-choice",
                    options=[{"label": "UCTH Breast Cancer", "value": "UCTH"},
                             {"label": "WDBC Breast Cancer", "value": "WDBC"}],
                    value="UCTH", clearable=False
                ), width=4),
                dbc.Col(dcc.Dropdown(
                    id="metric-choice",
                    options=[{"label": m, "value": m} for m in METRICS],
                    value="F1", clearable=False
                ), width=4),
            ], className="mb-4"),

            dbc.Row([  # Dataset, Model, Metric Values
                dbc.Col(dbc.Card(dbc.CardBody([html.H5("Dataset Info"), html.P(id="dataset-info")]),
                                 color="dark", inverse=True), md=4),
                dbc.Col(dbc.Card(dbc.CardBody([html.H5("Best Model"), html.H4(id="best-model")]),
                                 color="success", inverse=True), md=4),
                dbc.Col(dbc.Card(dbc.CardBody([html.H5("Best Metric Value"), html.H4(id="best-metric-value")]),
                                 color="info", inverse=True), md=4),
            ], className="mb-4 g-3"),

            dbc.Row([dbc.Col(dcc.Graph(id="barplot"), md=12)]),
            dbc.Row([dbc.Col(dcc.Graph(id="heatmap"), md=12)]),

            dbc.Row([dbc.Col(dbc.Card([dbc.CardHeader("Insights"),
                                       dbc.CardBody(html.Div(id="insight-text"))],
                                      color="warning", outline=True), md=12)])
        ]),

        # --------- TAB 2 ---------
        dcc.Tab(label="Model-wise Results", children=[
            dbc.Row([  
                # Adding labels for dataset and model selection
                dbc.Col(html.H5("Select Dataset", style={"textAlign": "center", "marginTop": "10px"}), width=4),
                dbc.Col(html.H5("Select Model", style={"textAlign": "center", "marginTop": "10px"}), width=4),
            ], className="mb-4"),

            dbc.Row([  
                dbc.Col(dcc.Dropdown(
                    id="dataset-choice-2",
                    options=[{"label": "UCTH", "value": "ucth"},
                             {"label": "WDBC", "value": "wdbc"},
                             {"label": "Both", "value": "both"}],
                    value="ucth", clearable=False
                ), width=4),
                dbc.Col(dcc.Dropdown(
                    id="model-choice-2",
                    options=[{"label": m.upper(), "value": m} for m in MODELS],
                    value="svm", clearable=False
                ), width=4),
            ], className="mb-4"),

            html.Div(id="model-results-area"),

            dbc.Row([dbc.Col(dbc.Card([dbc.CardHeader("Insights"),
                                       dbc.CardBody(html.Div(id="insight-text-2"))],
                                      color="warning", outline=True), md=12)])
        ]),

        # --------- TAB 3 ---------
        dcc.Tab(label="XAI Results", children=[
            dbc.Row([  
                dbc.Col([html.Label("Select Dataset"),
                         dcc.Dropdown(id="dataset-choice-xai",
                                      options=[{"label": "UCTH", "value": "ucth"},
                                               {"label": "WDBC", "value": "wdbc"}],
                                      value="ucth", clearable=False)], width=3),
                dbc.Col([html.Label("Select XAI Method"),
                         dcc.Dropdown(id="xai-method-choice",
                                      options=[{"label": "SHAP", "value": "shap"},
                                               {"label": "LIME", "value": "lime"}],
                                      value="shap", clearable=False)], width=3),
                dbc.Col([html.Label("Select Model"),
                         dcc.Dropdown(id="model-choice-xai",
                                      options=[{"label": m.upper(), "value": m} for m in SHAP_MODELS],
                                      value="rf", clearable=False)], width=4),
                dbc.Col([html.Label("SHAP Plot Type"),
                         dcc.Dropdown(id="shap-plot-type",
                                      options=[{"label": "Decision", "value": "decision"},
                                               {"label": "Summary", "value": "summary"},
                                               {"label": "Dependence", "value": "dependence"}],
                                      value="summary", clearable=False)], width=2,
                        id="shap-plot-type-wrapper"),
            ], className="mb-4 g-3"),

            html.Div(id="xai-results-area"),

            dbc.Row([dbc.Col(dbc.Card([dbc.CardHeader("Insights"),
                                       dbc.CardBody(html.Div(id="insight-text-xai"))],
                                      color="warning", outline=True), md=12)])
        ])
    ])
], fluid=True)

# ===================== Callbacks =====================

# ---- Tab1 callback ----
@app.callback(
    [Output("dataset-info", "children"),
     Output("best-model", "children"),
     Output("best-metric-value", "children"),
     Output("barplot", "figure"),
     Output("heatmap", "figure"),
     Output("insight-text", "children")],
    [Input("dataset-choice", "value"),
     Input("metric-choice", "value")]
)
def update_dashboard(dataset_choice, metric_choice):
    df = df_ucth if dataset_choice == "UCTH" else df_wdbc
    info = dataset_info_text(dataset_choice)
    best_row = df.loc[df[metric_choice].idxmax()]
    worst_row = df.loc[df[metric_choice].idxmin()]
    best_model = best_row["Model"]
    best_metric_value = f"{metric_choice} = {best_row[metric_choice]:.3f}"

    bar_fig = px.bar(df, x="Model", y=metric_choice,
                     title=f"{metric_choice} by Model — {dataset_choice}",
                     text=metric_choice, color="Model")
    bar_fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    bar_fig.update_layout(xaxis_tickangle=-40, margin=dict(b=150), height=700)

    heat_fig = px.imshow(df.set_index("Model")[METRICS].T,
                         labels=dict(x="Model", y="Metric", color="Score"),
                         title=f"Metrics Heatmap — {dataset_choice}",
                         color_continuous_scale="Viridis")

    gap = best_row[metric_choice] - worst_row[metric_choice]
    insight = (f"In **{dataset_choice}**, best model is **{best_model}** "
               f"with {metric_choice}={best_row[metric_choice]:.3f}, "
               f"worst is **{worst_row['Model']}** "
               f"({worst_row[metric_choice]:.3f}). Gap ≈ {gap:.3f}.")
    return info, best_model, best_metric_value, bar_fig, heat_fig, insight

# ---- Tab2 callback ----
@app.callback(
    [Output("model-results-area", "children"),
     Output("insight-text-2", "children")],
    [Input("dataset-choice-2", "value"),
     Input("model-choice-2", "value")]
)
def update_model_results(dataset_choice, model_choice):
    def image_card(title, filename):
        src = load_image(filename)
        if src:
            return dbc.Card([dbc.CardHeader(title), html.Img(src=src, style={"width": "100%"})],
                            className="mb-3")
        else:
            return dbc.Alert(f"Image not found: {filename}", color="danger")

    if dataset_choice in ["ucth", "wdbc"]:
        roc_file = f"ROC_{model_choice}_{dataset_choice}.png"
        cm_file = f"CM_{model_choice}_{dataset_choice}.png"
        children = dbc.Row([dbc.Col(image_card("ROC", roc_file), md=6),
                            dbc.Col(image_card("Confusion Matrix", cm_file), md=6)])
        insight = f"Results of {model_choice.upper()} on {dataset_choice.upper()} dataset."
    else:
        rows = []
        for ds in DATASETS:
            roc_file = f"ROC_{model_choice}_{ds}.png"
            cm_file = f"CM_{model_choice}_{ds}.png"
            rows.append(dbc.Row([dbc.Col(image_card("ROC", roc_file), md=6),
                                 dbc.Col(image_card("Confusion Matrix", cm_file), md=6)]))
        children = rows
        insight = f"Side-by-side comparison of {model_choice.upper()} on UCTH vs WDBC."
    return children, insight

# ---- Tab3 callbacks ----
@app.callback(
    [Output("model-choice-xai", "options"),
     Output("model-choice-xai", "value"),
     Output("shap-plot-type-wrapper", "style")],
    [Input("xai-method-choice", "value"),
     State("model-choice-xai", "value")]
)
def update_model_options(method, current_model):
    if method == "shap":
        opts = [{"label": m.upper(), "value": m} for m in SHAP_MODELS]
        value = current_model if current_model in SHAP_MODELS else "rf"
        return opts, value, {"display": "block"}
    else:
        opts = [{"label": m.upper(), "value": m} for m in LIME_MODELS]
        value = current_model if current_model in LIME_MODELS else "lr"
        return opts, value, {"display": "none"}

@app.callback(
    [Output("xai-results-area", "children"),
     Output("insight-text-xai", "children")],
    [Input("xai-method-choice", "value"),
     Input("model-choice-xai", "value"),
     Input("dataset-choice-xai", "value"),
     Input("shap-plot-type", "value")]
)
def render_xai(method, model, dataset, shap_type):
    def image_card(title, filename):
        path = os.path.join(ASSETS_DIR, filename)
        src = b64(path)
        if src:
            return dbc.Card([dbc.CardHeader(title), html.Img(src=src, style={"width": "100%"})],
                            className="mb-3")
        else:
            return dbc.Alert(f"Image not found: {filename}", color="danger")

    if method == "shap" and model in SHAP_MODELS:
        filename = f"SHAP_{shap_type}_{model}_{dataset}.png"
        title = f"SHAP {shap_type.title()} Plot – {model.upper()} – {dataset.upper()}"
        return dbc.Row([dbc.Col(image_card(title, filename), md=12)]), f"SHAP {shap_type} plot."
    elif method == "lime" and model in LIME_MODELS:
        filename = f"LIME_{model}_{dataset}.png"
        title = f"LIME – {model.upper()} – {dataset.upper()}"
        return dbc.Row([dbc.Col(image_card(title, filename), md=12)]), f"LIME explanation."
    else:
        return dbc.Alert("Invalid combination.", color="warning"), "Invalid selection."

# ===================== Run =====================
if __name__ == "__main__":
    app.run(debug=True, port=8050)