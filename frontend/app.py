"""RealEstate AI – Intelligent Property Price Prediction & Market Analyst (Streamlit UI)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable regardless of launch directory
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/realestate_ai_mpl")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents.analyst_agent import RealEstateAnalystAgent
from models.train import (
    explain_prediction_shap,
    load_artifacts,
    predict_property_price,
    train_and_evaluate,
)
from rag.rag_engine import RAGEngine
from utils.config import (
    FURNISHING_OPTIONS,
    SUPPORTED_GROQ_MODELS,
    TARGET_COL,
    YES_NO_OPTIONS,
    get_groq_api_key,
    get_logger,
    mask_api_key,
)
from utils.preprocessing import (
    compute_correlation_matrix,
    compute_eda_summary,
    detect_outliers_iqr,
    load_housing_data,
)

logger = get_logger(__name__)

PAGES = [
    "Home Dashboard",
    "Property Price Prediction",
    "Model Performance Comparison",
    "Data Visualization and EDA",
    "AI Real Estate Analyst",
    "RAG Document Chatbot",
    "Upload Documents",
    "About Project",
]


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #1d4ed8 100%);
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            color: #f8fafc;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        .hero-box h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-box p {
            margin: 0;
            color: #cbd5e1;
            font-size: 0.98rem;
        }
        .kpi-card {
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
        }
        .disclaimer-box {
            background: rgba(245, 158, 11, 0.12);
            border-left: 4px solid #f59e0b;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            margin: 0.75rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _cached_housing_data() -> pd.DataFrame:
    return load_housing_data()


@st.cache_resource(show_spinner="Loading trained ML models and SHAP artifacts...")
def _cached_artifacts() -> dict[str, Any]:
    return load_artifacts()


@st.cache_resource(show_spinner="Initializing FAISS RAG engine and embeddings...")
def _cached_rag_engine() -> RAGEngine:
    return RAGEngine()


def _format_num(value: float) -> str:
    return f"{value:,.0f}"


def _render_sidebar() -> tuple[str, str, str]:
    with st.sidebar:
        st.markdown("## RealEstate AI")
        st.caption("ML Valuation • Groq Analyst • FAISS RAG")
        st.divider()

        page = st.radio(
            "Navigation",
            PAGES,
            index=PAGES.index(st.session_state.get("active_page", "Home Dashboard")),
            key="nav_radio",
        )
        st.session_state["active_page"] = page

        st.divider()
        st.markdown("### Groq API Settings")
        env_key = get_groq_api_key()
        user_key = st.text_input(
            "Groq API Key (optional if set in .env)",
            type="password",
            value=st.session_state.get("groq_api_key_input", ""),
            placeholder="gsk_...",
            help="Stored only in your current browser session memory.",
        )
        st.session_state["groq_api_key_input"] = user_key
        active_key = get_groq_api_key(user_key or env_key)

        model_name = st.selectbox(
            "Groq LLM Model",
            options=SUPPORTED_GROQ_MODELS,
            index=0,
        )

        if active_key:
            st.success(f"Groq Key Active: {mask_api_key(active_key)}")
        else:
            st.warning("Groq Key not set (required for AI Agent & RAG Chat).")

        st.divider()
        rag = _cached_rag_engine()
        docs = rag.list_documents()
        st.caption(f"Indexed RAG Docs: **{len(docs)}** ({len(rag.chunks)} chunks)")
        return page, active_key, model_name


def render_home(df: pd.DataFrame, artifacts: dict[str, Any], rag: RAGEngine) -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1>RealEstate AI — Property Valuation & Market Intelligence</h1>
            <p>End-to-end Machine Learning regression, SHAP explainability, autonomous Groq AI Analyst, and FAISS-powered Document RAG.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = artifacts["metrics"]
    best_name = metrics["best_model_name"]
    best_row = next(m for m in metrics["models"] if m["model"] == best_name)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dataset Properties", f"{len(df):,}")
    c2.metric("Mean Property Price", _format_num(df[TARGET_COL].mean()))
    c3.metric("Median Property Price", _format_num(df[TARGET_COL].median()))
    c4.metric(f"Best Model ({best_name})", f"R² {best_row['test_r2']:.3f}", f"CV RMSE {best_row['cv_rmse']:,.0f}")
    c5.metric("RAG Documents", f"{len(rag.list_documents())}", f"{len(rag.chunks)} chunks")

    st.markdown("### Executive Market Overview")
    left, right = st.columns([1.15, 1])

    with left:
        fig_dist = px.histogram(
            df,
            x=TARGET_COL,
            nbins=32,
            marginal="box",
            title="Property Price Distribution (Historical Dataset)",
            color_discrete_sequence=["#2563eb"],
        )
        fig_dist.update_layout(xaxis_title="Price (dataset units)", yaxis_title="Property Count")
        st.plotly_chart(fig_dist, width="stretch")

    with right:
        shap_df = pd.DataFrame(artifacts["shap_summary"]["global_importance"][:10])
        fig_shap = px.bar(
            shap_df.sort_values("mean_abs_shap"),
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title=f"Top Global SHAP Price Drivers ({best_name})",
            color="mean_abs_shap",
            color_continuous_scale="Blues",
        )
        fig_shap.update_layout(coloraxis_showscale=False, xaxis_title="Mean |SHAP Impact|", yaxis_title="")
        st.plotly_chart(fig_shap, width="stretch")

    st.markdown("### Platform Modules")
    m1, m2, m3, m4 = st.columns(4)
    m1.info("**ML Price Prediction**\n5-model CV pipeline with calibrated 80% uncertainty bounds & local SHAP.")
    m2.info("**Business Intelligence**\nInteractive EDA, IQR outlier diagnostics, correlations, and residual charts.")
    m3.info("**Autonomous Groq Agent**\nTool-calling analyst for pricing, comparisons, SHAP drivers, and reports.")
    m4.info("**Document RAG Chatbot**\nPDF/TXT/DOCX ingestion with Sentence Transformers, FAISS, and citations.")


def render_prediction(df: pd.DataFrame, artifacts: dict[str, Any]) -> None:
    st.title("Property Price Prediction")
    st.caption("Estimate residential property value using the cross-validated ML pipeline with SHAP explainability.")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            area = st.number_input("Property Area (sq ft)", min_value=300, max_value=50000, value=5000, step=100)
            bedrooms = st.number_input("Bedrooms", min_value=1, max_value=15, value=3, step=1)
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=15, value=2, step=1)
            stories = st.number_input("Stories", min_value=1, max_value=10, value=2, step=1)

        with col2:
            parking = st.number_input("Parking Spaces", min_value=0, max_value=10, value=1, step=1)
            furnishingstatus = st.selectbox("Furnishing Status", options=FURNISHING_OPTIONS, index=0)
            mainroad = st.selectbox("Main Road Access", options=YES_NO_OPTIONS, index=0)
            prefarea = st.selectbox("Preferred Area", options=YES_NO_OPTIONS, index=0)

        with col3:
            airconditioning = st.selectbox("Air Conditioning", options=YES_NO_OPTIONS, index=0)
            guestroom = st.selectbox("Guest Room", options=YES_NO_OPTIONS, index=1)
            basement = st.selectbox("Basement", options=YES_NO_OPTIONS, index=1)
            hotwaterheating = st.selectbox("Hot Water Heating", options=YES_NO_OPTIONS, index=1)

        submitted = st.form_submit_button("Predict Property Price", type="primary")

    if submitted:
        payload = {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "parking": parking,
            "mainroad": mainroad,
            "guestroom": guestroom,
            "basement": basement,
            "hotwaterheating": hotwaterheating,
            "airconditioning": airconditioning,
            "prefarea": prefarea,
            "furnishingstatus": furnishingstatus,
        }
        try:
            pred = predict_property_price(payload)
            shap_exp = explain_prediction_shap(payload, top_n=10)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        st.markdown(
            f"""
            <div class="disclaimer-box">
                <strong>Model Confidence Notice:</strong> {pred['disclaimer']}
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Estimated Price (ML)", _format_num(pred["predicted_price"]))
        k2.metric("80% Empirical Range (Low)", _format_num(pred["interval_80_low"]))
        k3.metric("80% Empirical Range (High)", _format_num(pred["interval_80_high"]))
        k4.metric("Selected Model", pred["model_used"], f"Test R² {pred['test_r2']:.3f}")

        left, right = st.columns(2)
        with left:
            contrib_df = pd.DataFrame(shap_exp["top_contributions"]).sort_values("shap_impact")
            contrib_df["color"] = np.where(contrib_df["shap_impact"] >= 0, "Positive Driver", "Negative Driver")
            fig_local = px.bar(
                contrib_df,
                x="shap_impact",
                y="feature",
                color="color",
                orientation="h",
                title="Local SHAP Feature Contributions (Impact vs Base Value)",
                color_discrete_map={"Positive Driver": "#10b981", "Negative Driver": "#ef4444"},
            )
            fig_local.update_layout(xaxis_title="SHAP Price Contribution", yaxis_title="")
            st.plotly_chart(fig_local, width="stretch")

        with right:
            fig_cmp = go.Figure()
            fig_cmp.add_trace(
                go.Histogram(
                    x=df[TARGET_COL],
                    nbinsx=28,
                    name="Market Distribution",
                    marker_color="rgba(59, 130, 246, 0.45)",
                )
            )
            fig_cmp.add_vrect(
                x0=pred["interval_80_low"],
                x1=pred["interval_80_high"],
                fillcolor="rgba(16, 185, 129, 0.18)",
                line_width=0,
                annotation_text="80% Empirical Interval",
                annotation_position="top left",
            )
            fig_cmp.add_vline(
                x=pred["predicted_price"],
                line_width=3,
                line_dash="dash",
                line_color="#f59e0b",
                annotation_text="Predicted Price",
            )
            fig_cmp.update_layout(
                title="Prediction vs Historical Market Price Distribution",
                xaxis_title="Price (dataset units)",
                yaxis_title="Count",
            )
            st.plotly_chart(fig_cmp, width="stretch")

        with st.expander("Model Confidence Limitations & Diagnostics", expanded=True):
            for note in pred["limitations"]:
                st.write(f"- {note}")
            st.dataframe(
                pd.DataFrame(shap_exp["top_contributions"]).rename(
                    columns={
                        "feature": "Feature",
                        "feature_value": "Transformed Value",
                        "shap_impact": "SHAP Impact",
                        "direction": "Effect",
                    }
                ),
                width="stretch",
                hide_index=True,
            )


def render_model_comparison(artifacts: dict[str, Any]) -> None:
    st.title("Model Performance Comparison")
    st.caption(
        "Leakage-free 5-fold nested cross-validation on the training split (80%) selects the winning model; "
        "held-out test split (20%) evaluates final generalization."
    )

    col_info, col_btn = st.columns([3, 1])
    with col_info:
        metrics = artifacts["metrics"]
        st.success(
            f"Best Model Selected: **{metrics['best_model_name']}** "
            f"(Criterion: {metrics['selection_criterion']} | Train: {metrics['train_rows']} | Test: {metrics['test_rows']})"
        )
    with col_btn:
        if st.button("Retrain All Models"):
            with st.spinner("Running 5-fold CV hyperparameter tuning across 5 models..."):
                train_and_evaluate()
                st.cache_resource.clear()
                st.rerun()

    metrics_df = pd.DataFrame(metrics["models"])
    display_cols = [
        "model",
        "cv_mae",
        "cv_rmse",
        "cv_r2",
        "test_mae",
        "test_mse",
        "test_rmse",
        "test_r2",
    ]
    st.dataframe(metrics_df[display_cols], width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        melted_err = metrics_df.melt(
            id_vars="model",
            value_vars=["cv_rmse", "test_rmse", "test_mae"],
            var_name="Metric",
            value_name="Error",
        )
        fig_err = px.bar(
            melted_err,
            x="model",
            y="Error",
            color="Metric",
            barmode="group",
            title="Error Comparison (CV RMSE, Test RMSE, Test MAE — Lower is Better)",
        )
        st.plotly_chart(fig_err, width="stretch")

    with c2:
        melted_r2 = metrics_df.melt(
            id_vars="model",
            value_vars=["cv_r2", "test_r2"],
            var_name="Split",
            value_name="R2",
        )
        fig_r2 = px.bar(
            melted_r2,
            x="model",
            y="R2",
            color="Split",
            barmode="group",
            title="R² Score Comparison (CV vs Held-Out Test — Higher is Better)",
        )
        fig_r2.update_yaxes(range=[0, 1])
        st.plotly_chart(fig_r2, width="stretch")

    st.markdown("### Actual vs Predicted & Residual Analysis")
    eval_data = artifacts["eval_data"]["predictions_by_model"]
    selected_model = st.selectbox(
        "Inspect Model Diagnostics",
        options=list(eval_data.keys()),
        index=list(eval_data.keys()).index(metrics["best_model_name"]),
    )
    model_eval = eval_data[selected_model]
    eval_df = pd.DataFrame(
        {
            "Actual": model_eval["y_test"],
            "Predicted": model_eval["y_pred"],
            "Residual": model_eval["residuals"],
        }
    )

    d1, d2 = st.columns(2)
    with d1:
        min_v = float(min(eval_df["Actual"].min(), eval_df["Predicted"].min()))
        max_v = float(max(eval_df["Actual"].max(), eval_df["Predicted"].max()))
        fig_act = px.scatter(
            eval_df,
            x="Actual",
            y="Predicted",
            title=f"Actual vs Predicted Prices ({selected_model})",
            opacity=0.78,
            color_discrete_sequence=["#3b82f6"],
        )
        fig_act.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal y = x",
                line=dict(color="#ef4444", dash="dash"),
            )
        )
        st.plotly_chart(fig_act, width="stretch")

    with d2:
        fig_res = px.scatter(
            eval_df,
            x="Predicted",
            y="Residual",
            title=f"Residuals vs Predicted ({selected_model})",
            opacity=0.78,
            color_discrete_sequence=["#10b981"],
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="#ef4444")
        st.plotly_chart(fig_res, width="stretch")

    r1, r2 = st.columns(2)
    with r1:
        fig_res_hist = px.histogram(
            eval_df,
            x="Residual",
            nbins=24,
            marginal="box",
            title=f"Residual Error Distribution ({selected_model})",
            color_discrete_sequence=["#6366f1"],
        )
        st.plotly_chart(fig_res_hist, width="stretch")

    with r2:
        shap_imp = pd.DataFrame(artifacts["shap_summary"]["global_importance"])
        fig_global_shap = px.bar(
            shap_imp.head(12).sort_values("mean_abs_shap"),
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title=f"Global SHAP Feature Importance ({metrics['best_model_name']})",
            color="mean_abs_shap",
            color_continuous_scale="Teal",
        )
        fig_global_shap.update_layout(coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(fig_global_shap, width="stretch")


def render_eda(df: pd.DataFrame) -> None:
    st.title("Data Visualization and Exploratory Data Analysis")
    eda = compute_eda_summary(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{eda['row_count']:,}")
    c2.metric("Columns", f"{eda['column_count']}")
    c3.metric("Total Missing Values", f"{sum(eda['missing_values'].values())}")
    c4.metric("Duplicate Rows", f"{eda['duplicate_rows']}")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Price & Feature Relationships", "Category Averages", "Correlations", "Outliers & Data Preview"]
    )

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            fig_hist = px.histogram(
                df,
                x=TARGET_COL,
                nbins=30,
                color="furnishingstatus",
                title="Property Price Distribution by Furnishing Status",
            )
            st.plotly_chart(fig_hist, width="stretch")
        with col_b:
            hue_col = st.selectbox(
                "Color Scatter Plot By",
                options=["airconditioning", "prefarea", "furnishingstatus", "mainroad"],
                index=0,
            )
            fig_scatter = px.scatter(
                df,
                x="area",
                y=TARGET_COL,
                color=hue_col,
                size="bathrooms",
                hover_data=["bedrooms", "stories", "parking"],
                title=f"Property Area vs Price (colored by {hue_col})",
            )
            st.plotly_chart(fig_scatter, width="stretch")

    with tab2:
        group_col = st.selectbox(
            "Group Average Property Price By",
            options=[
                "furnishingstatus",
                "bedrooms",
                "bathrooms",
                "stories",
                "parking",
                "airconditioning",
                "prefarea",
                "mainroad",
            ],
            index=0,
        )
        grp_df = (
            df.groupby(group_col)[TARGET_COL]
            .agg(["count", "mean", "median"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        c_left, c_right = st.columns([1.3, 1])
        with c_left:
            fig_bar = px.bar(
                grp_df,
                x=group_col,
                y="mean",
                text_auto=".3s",
                title=f"Average Property Price by {group_col}",
                color="mean",
                color_continuous_scale="Blues",
            )
            fig_bar.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_bar, width="stretch")
        with c_right:
            fig_box = px.box(
                df,
                x=group_col,
                y=TARGET_COL,
                title=f"Price Spread by {group_col}",
                color=group_col,
            )
            fig_box.update_layout(showlegend=False)
            st.plotly_chart(fig_box, width="stretch")

    with tab3:
        corr = compute_correlation_matrix(df)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Feature Correlation Heatmap (Numeric & Encoded Amenities)",
        )
        st.plotly_chart(fig_corr, width="stretch")

    with tab4:
        st.markdown("#### IQR Outlier Detection Report")
        outliers_df = detect_outliers_iqr(df)
        st.dataframe(outliers_df, width="stretch", hide_index=True)

        b1, b2 = st.columns(2)
        with b1:
            st.plotly_chart(px.box(df, y=TARGET_COL, title="Price Outliers (IQR Box Plot)"), width="stretch")
        with b2:
            st.plotly_chart(px.box(df, y="area", title="Area Outliers (IQR Box Plot)"), width="stretch")

        st.markdown("#### Dataset Sample")
        st.dataframe(df.head(50), width="stretch", hide_index=True)


def render_ai_analyst(api_key: str, model_name: str) -> None:
    st.title("AI Real Estate Analyst (Autonomous Groq Agent)")
    st.caption(
        "Autonomous Groq tool-calling agent with live access to ML prediction, SHAP explainability, "
        "property comparison, market statistics, and dataset analytics."
    )

    if not api_key:
        st.warning("Enter your Groq API key in the sidebar (or set GROQ_API_KEY in .env) to run the AI Analyst.")

    if "analyst_messages" not in st.session_state:
        st.session_state["analyst_messages"] = []

    st.markdown("**Quick Prompts:**")
    q_cols = st.columns(3)
    prompts = [
        "Predict the price of a 5500 sq ft, 3-bed, 2-bath, 2-story furnished home with AC, parking=2, mainroad, prefarea and explain the top SHAP drivers.",
        "Compare Property A (4200 sqft, 3 bed, 1 bath, 1 story, parking=1, unfurnished, no AC) vs Property B (6800 sqft, 4 bed, 3 bath, 2 stories, parking=2, furnished, AC, prefarea).",
        "Generate an executive market report summarizing price distributions, correlations, price segments, and which ML model performed best.",
    ]
    selected_prompt = None
    for idx, label in enumerate(["Predict + Explain SHAP", "Compare 2 Properties", "Generate Market Report"]):
        if q_cols[idx].button(label, width="stretch"):
            selected_prompt = prompts[idx]

    if st.button("Clear Analyst Chat"):
        st.session_state["analyst_messages"] = []
        st.rerun()

    for msg in st.session_state["analyst_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tool_traces"):
                with st.expander(f"Tool Calls Executed ({len(msg['tool_traces'])})"):
                    for trace in msg["tool_traces"]:
                        st.markdown(f"**`{trace['tool']}`** — args: `{trace['arguments']}`")
                        st.json(trace["output"])

    user_input = st.chat_input("Ask the AI Real Estate Analyst anything about properties or market data...")
    active_query = selected_prompt or user_input
    if active_query:
        st.session_state["analyst_messages"].append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            if not api_key:
                err_msg = "GROQ_API_KEY is missing. Add your API key in the sidebar or `.env` file."
                st.error(err_msg)
                st.session_state["analyst_messages"].append({"role": "assistant", "content": err_msg})
                return

            with st.spinner("Agent reasoning and executing real estate tools..."):
                try:
                    agent = RealEstateAnalystAgent(api_key=api_key, model_name=model_name)
                    history = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state["analyst_messages"][:-1]
                    ]
                    res = agent.run(active_query, chat_history=history)
                    st.markdown(res.answer)
                    if res.tool_traces:
                        with st.expander(f"Tool Calls Executed ({len(res.tool_traces)})"):
                            for trace in res.tool_traces:
                                st.markdown(f"**`{trace['tool']}`** — args: `{trace['arguments']}`")
                                st.json(trace["output"])
                    st.session_state["analyst_messages"].append(
                        {
                            "role": "assistant",
                            "content": res.answer,
                            "tool_traces": res.tool_traces,
                        }
                    )
                except Exception as exc:
                    st.error(f"Agent execution failed: {exc}")


def render_rag_chatbot(rag: RAGEngine, api_key: str, model_name: str) -> None:
    st.title("RAG Document Chatbot")
    st.caption(
        "Ask questions about uploaded real estate reports, valuation methodologies, market research, "
        "and investment terms. Answers are grounded strictly in your uploaded PDF/TXT/DOCX files."
    )

    docs = rag.list_documents()
    if docs:
        doc_names = ", ".join(f"`{d['source']}` ({d['chunk_count']} chunks)" for d in docs)
        st.info(f"Active Knowledge Base: {doc_names}")
    else:
        st.warning("No documents uploaded yet. Go to **Upload Documents** to index PDF, TXT, or DOCX files.")

    if "rag_messages" not in st.session_state:
        st.session_state["rag_messages"] = []

    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=2, max_value=8, value=5)
    if st.button("Clear Document Chat"):
        st.session_state["rag_messages"] = []
        st.rerun()

    for msg in st.session_state["rag_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander(f"Sources & Citations ({len(msg['citations'])})"):
                    for cit in msg["citations"]:
                        st.markdown(
                            f"**{cit['source']}** ({cit['location']}) — similarity `{cit['score']:.3f}`\n"
                            f"> {cit['excerpt']}"
                        )

    question = st.chat_input("Ask a question grounded in your uploaded real estate documents...")
    if question:
        st.session_state["rag_messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching FAISS vector index and generating grounded response..."):
                try:
                    history = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state["rag_messages"][:-1]
                    ]
                    resp = rag.answer_question(
                        question=question,
                        chat_history=history,
                        top_k=top_k,
                        api_key=api_key,
                        model_name=model_name,
                    )
                    st.markdown(resp.answer)
                    if resp.citations:
                        with st.expander(f"Sources & Citations ({len(resp.citations)})"):
                            for cit in resp.citations:
                                st.markdown(
                                    f"**{cit['source']}** ({cit['location']}) — similarity `{cit['score']:.3f}`\n"
                                    f"> {cit['excerpt']}"
                                )
                    st.session_state["rag_messages"].append(
                        {
                            "role": "assistant",
                            "content": resp.answer,
                            "citations": resp.citations,
                        }
                    )
                except Exception as exc:
                    st.error(f"RAG query failed: {exc}")


def render_upload_documents(rag: RAGEngine) -> None:
    st.title("Upload Documents")
    st.caption("Upload PDF, TXT, or DOCX documents to embed with Sentence Transformers and index into FAISS.")

    uploaded_files = st.file_uploader(
        "Choose real estate reports, methodology docs, or research files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process & Index Uploaded Documents", type="primary"):
        progress = st.progress(0)
        for idx, file_obj in enumerate(uploaded_files, start=1):
            try:
                summary = rag.ingest_file(file_obj.getvalue(), file_obj.name)
                st.success(
                    f"Indexed `{summary['filename']}`: {summary['chunks_added']} chunks extracted "
                    f"across {summary['segments']} segment(s)."
                )
            except Exception as exc:
                st.error(f"Failed to ingest `{file_obj.name}`: {exc}")
            progress.progress(idx / len(uploaded_files))

    st.markdown("### Indexed Knowledge Base")
    docs = rag.list_documents()
    if not docs:
        st.info("Vector store is currently empty.")
    else:
        st.dataframe(pd.DataFrame(docs), width="stretch", hide_index=True)

        col_del, col_clr = st.columns([2, 1])
        with col_del:
            doc_to_delete = st.selectbox("Select document to remove", options=[d["source"] for d in docs])
            if st.button("Remove Selected Document"):
                removed = rag.delete_document(doc_to_delete)
                st.success(f"Removed {removed} chunks from `{doc_to_delete}`.")
                st.rerun()
        with col_clr:
            st.write("")
            st.write("")
            if st.button("Clear All Documents"):
                rag.clear()
                st.success("Cleared entire FAISS vector store.")
                st.rerun()

        with st.expander("Preview Indexed Chunks"):
            preview_df = pd.DataFrame(rag.chunks[:25])[
                ["chunk_id", "source", "location", "text"]
            ]
            st.dataframe(preview_df, width="stretch", hide_index=True)


def render_about(artifacts: dict[str, Any]) -> None:
    st.title("About RealEstate AI")
    metrics = artifacts["metrics"]
    st.markdown(
        f"""
        ### System Architecture
        - **Data & Preprocessing (`utils/preprocessing.py`)**: Loads the real 545-property housing dataset (`data/housing.csv`),
          validates inputs, computes EDA/IQR outlier diagnostics, engineers domain features (`log_area`, `total_rooms`,
          `bath_per_bed`, `area_per_room`, `area_per_story`, `amenity_score`, `parking_per_bedroom`), and applies leakage-free
          imputation, encoding, and scaling inside scikit-learn `Pipeline` + `ColumnTransformer`.
        - **ML Training & Explainability (`models/train.py`)**: Evaluates Linear Regression, Ridge, Lasso, Random Forest,
          and XGBoost via 5-fold nested cross-validation (`KFold` + inner `GridSearchCV`) on the 80% training split,
          selects the best model by nested CV validation RMSE (**{metrics['best_model_name']}**), evaluates on the 20%
          held-out test split, calibrates relative-residual 80% prediction intervals via out-of-fold validation residuals,
          and generates global + local **SHAP** explanations.
        - **Autonomous Agent (`agents/analyst_agent.py` + `tools/property_tools.py`)**: Uses LangChain `create_agent`
          and `ChatGroq` with native tool calling across 5 real tools (Price Prediction, Market Statistics, Property
          Comparison, SHAP Explainability, and Data Analytics).
        - **Document RAG (`rag/rag_engine.py`)**: Parses PDF (`pypdf`), DOCX (`python-docx`), and TXT files, chunks with
          LangChain `RecursiveCharacterTextSplitter`, embeds via `SentenceTransformer('all-MiniLM-L6-v2')`, ranks with
          cosine similarity + MMR in **FAISS**, and generates citation-backed answers via **Groq LLM**.

        ### Important Valuation Disclaimer
        Regression model outputs reflect statistical patterns in historical tabular property features and omit unrecorded
        factors (exact neighborhood micro-location, interior condition, legal encumbrances, macroeconomic rates).
        Predicted values must never be treated as guaranteed selling prices or certified appraisals.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="RealEstate AI | Valuation & Market Analyst",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    page, api_key, model_name = _render_sidebar()
    df = _cached_housing_data()
    artifacts = _cached_artifacts()
    rag = _cached_rag_engine()

    if page == "Home Dashboard":
        render_home(df, artifacts, rag)
    elif page == "Property Price Prediction":
        render_prediction(df, artifacts)
    elif page == "Model Performance Comparison":
        render_model_comparison(artifacts)
    elif page == "Data Visualization and EDA":
        render_eda(df)
    elif page == "AI Real Estate Analyst":
        render_ai_analyst(api_key, model_name)
    elif page == "RAG Document Chatbot":
        render_rag_chatbot(rag, api_key, model_name)
    elif page == "Upload Documents":
        render_upload_documents(rag)
    elif page == "About Project":
        render_about(artifacts)


if __name__ == "__main__":
    main()
