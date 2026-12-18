"""Unit and integration tests for RealEstate AI ML, Tools, RAG, and Agent modules."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import docx
import numpy as np
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agents.analyst_agent import RealEstateAnalystAgent
from models.train import (
    _interval_from_calibration,
    explain_prediction_shap,
    load_artifacts,
    predict_property_price,
)
from rag.rag_engine import NO_ANSWER_TOKEN, RAGEngine, extract_document_segments
from tools.property_tools import (
    analyze_market_data_tool,
    compare_properties_tool,
    execute_tool,
    explain_property_shap_tool,
    get_market_statistics_tool,
    predict_property_price_tool,
)
from utils.config import ARTIFACTS_DIR, RAW_FEATURES, mask_api_key
from utils.preprocessing import (
    build_preprocessor,
    compute_correlation_matrix,
    compute_eda_summary,
    detect_outliers_iqr,
    load_housing_data,
    validate_property_input,
)

# Register in pytest.ini / pyproject.toml to silence warnings:
#   markers = ["integration: needs trained artifacts / embedding model"]
integration = pytest.mark.integration

SAMPLE_PROPERTY = {
    "area": 5500,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2,
    "parking": 2,
    "mainroad": "yes",
    "guestroom": "no",
    "basement": "no",
    "hotwaterheating": "no",
    "airconditioning": "yes",
    "prefarea": "yes",
    "furnishingstatus": "furnished",
}


# --------------------------------------------------------------------------- #
# Helpers / fixtures
# --------------------------------------------------------------------------- #
def _make_sample_pdf_bytes(text: str) -> bytes:
    """Build a minimal valid single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
        + stream
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    buffer = io.BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)
    xref_pos = buffer.tell()
    buffer.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        buffer.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buffer.write(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return buffer.getvalue()


def _make_sample_docx_bytes(paragraphs: list[str]) -> bytes:
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def artifacts() -> dict:
    """Load trained artifacts once; skip (not fail) if they have not been trained yet."""
    try:
        return load_artifacts(artifacts_dir=ARTIFACTS_DIR)
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"Trained artifacts not found in {ARTIFACTS_DIR}: {exc}")


# --------------------------------------------------------------------------- #
# Data + preprocessing
# --------------------------------------------------------------------------- #
def test_dataset_loading_and_eda() -> None:
    df = load_housing_data()
    assert len(df) == 545
    assert set(RAW_FEATURES + ["price"]).issubset(df.columns)
    assert int(df.isnull().sum().sum()) == 0

    outliers = detect_outliers_iqr(df)
    assert not outliers.empty
    assert "outlier_count" in outliers.columns

    corr = compute_correlation_matrix(df)
    assert "price" in corr.columns
    assert float(corr.loc["area", "price"]) > 0.4

    eda = compute_eda_summary(df)
    assert eda["row_count"] == 545
    assert "furnishingstatus" in eda["category_price_breakdown"]


def test_input_validation_and_masking() -> None:
    valid = validate_property_input(
        {
            "area": 4500,
            "bedrooms": 3,
            "bathrooms": 2,
            "stories": 2,
            "parking": 1,
            "mainroad": True,
            "airconditioning": "YES",
            "furnishingstatus": " Furnished ",
        }
    )
    assert valid["mainroad"] == "yes"
    assert valid["airconditioning"] == "yes"
    assert valid["furnishingstatus"] == "furnished"

    with pytest.raises(ValueError):
        validate_property_input(
            {"area": 50, "bedrooms": 3, "bathrooms": 2, "stories": 2, "parking": 1}
        )

    with pytest.raises(ValueError):
        validate_property_input(
            {
                "area": 4000,
                "bedrooms": 3,
                "bathrooms": 2,
                "stories": 2,
                "parking": 1,
                "furnishingstatus": "luxury",
            }
        )

    assert mask_api_key("gsk_1234567890abcdef") == "gsk_...cdef"
    assert mask_api_key("") == "Not configured"


def test_preprocessing_prevents_data_leakage() -> None:
    df = load_housing_data()
    train_df = df[RAW_FEATURES].iloc[:400].copy()
    test_df = df[RAW_FEATURES].iloc[400:].copy()
    shifted_df = test_df.copy()
    shifted_df["area"] = (
        shifted_df["area"] * 100
    )  # extreme shift must never leak into fitted stats

    prep = build_preprocessor(scale_numeric=True)
    prep.fit(train_df)

    column_transformer = prep.named_steps["column_transformer"]
    scaler = column_transformer.named_transformers_["num"].named_steps["scaler"]
    mean_before = scaler.mean_.copy()
    scale_before = scaler.scale_.copy()

    # Transforming unseen / shifted data must not change anything that was fitted
    out_test = prep.transform(test_df)
    out_shifted = prep.transform(shifted_df)
    np.testing.assert_allclose(scaler.mean_, mean_before)
    np.testing.assert_allclose(scaler.scale_, scale_before)

    # Same output width for train, test and shifted data
    assert (
        out_test.shape[1] == out_shifted.shape[1] == prep.transform(train_df).shape[1]
    )

    # Fitted stats come from the training split only.
    # NOTE: adjust if your numeric pipeline applies a transform (e.g. log) before scaling.
    num_cols = list(
        next(
            cols for name, _, cols in column_transformer.transformers_ if name == "num"
        )
    )
    area_idx = num_cols.index("area")
    assert scaler.mean_[area_idx] == pytest.approx(train_df["area"].mean())
    assert scaler.scale_[area_idx] == pytest.approx(train_df["area"].std(ddof=0))


# --------------------------------------------------------------------------- #
# ML artifacts
# --------------------------------------------------------------------------- #
@integration
def test_ml_metrics_and_best_model(artifacts: dict) -> None:
    metrics = artifacts["metrics"]
    models = metrics["models"]
    assert len(models) == 5
    assert {m["model"] for m in models} == {
        "Linear Regression",
        "Ridge Regression",
        "Lasso Regression",
        "Random Forest",
        "XGBoost",
    }
    for row in models:
        for key in (
            "cv_mae",
            "cv_mse",
            "cv_rmse",
            "cv_r2",
            "test_mae",
            "test_mse",
            "test_rmse",
            "test_r2",
        ):
            assert key in row

    # Best model must match lowest CV RMSE (not test RMSE)
    expected_best = min(models, key=lambda r: r["cv_rmse"])["model"]
    assert metrics["best_model_name"] == expected_best


@integration
def test_prediction_and_out_of_range(artifacts: dict) -> None:
    pred = predict_property_price(SAMPLE_PROPERTY, artifacts_dir=ARTIFACTS_DIR)
    assert pred["predicted_price"] > 0
    assert (
        pred["interval_80_low"] <= pred["predicted_price"] <= pred["interval_80_high"]
    )
    assert "not a guaranteed" in pred["disclaimer"].lower()

    out_of_range = predict_property_price(
        {**SAMPLE_PROPERTY, "area": 30000}, artifacts_dir=ARTIFACTS_DIR
    )
    assert out_of_range["out_of_range_features"]


@integration
def test_shap_explanation_is_additive(artifacts: dict) -> None:
    shap_exp = explain_prediction_shap(
        SAMPLE_PROPERTY, top_n=6, artifacts_dir=ARTIFACTS_DIR
    )
    assert len(shap_exp["top_contributions"]) == 6
    total_shap = shap_exp["base_value"] + sum(
        c["shap_impact"] for c in shap_exp["all_contributions"]
    )
    assert abs(total_shap - shap_exp["model_output"]) < 100.0
    assert abs(total_shap - shap_exp["predicted_price"]) < 100.0


def test_interval_calibration() -> None:
    # Relative calibration scales interval width with price
    rel_calib = {
        "price_floor": 400000.0,
        "rel_residual_q10": -0.2,
        "rel_residual_q90": 0.25,
    }
    lo_small, hi_small = _interval_from_calibration(np.array([2_000_000.0]), rel_calib)
    lo_large, hi_large = _interval_from_calibration(np.array([8_000_000.0]), rel_calib)
    assert (hi_large[0] - lo_large[0]) > (hi_small[0] - lo_small[0])

    # Legacy absolute calibration still supported
    legacy_calib = {"residual_q10": -500_000.0, "residual_q90": 600_000.0}
    lo_leg, hi_leg = _interval_from_calibration(np.array([3_000_000.0]), legacy_calib)
    assert lo_leg[0] == pytest.approx(2_500_000.0)
    assert hi_leg[0] == pytest.approx(3_600_000.0)


# --------------------------------------------------------------------------- #
# Agent tools
# --------------------------------------------------------------------------- #
@integration
@pytest.mark.usefixtures("artifacts")
def test_agent_tools_end_to_end() -> None:
    pred = predict_property_price_tool(
        area=4800,
        bedrooms=3,
        bathrooms=2,
        stories=2,
        parking=1,
        mainroad=None,
        furnishingstatus=None,
    )
    assert pred["predicted_price"] > 0

    stats = get_market_statistics_tool()
    assert stats["matching_properties"] == 545

    empty_stats = get_market_statistics_tool(bedrooms=6, min_area=20000)
    assert empty_stats["matching_properties"] == 0

    comp = compare_properties_tool(
        [
            {
                "label": "Starter",
                "area": 3200,
                "bedrooms": 2,
                "bathrooms": 1,
                "stories": 1,
                "parking": 0,
            },
            {
                "label": "Luxury",
                "area": 7500,
                "bedrooms": 4,
                "bathrooms": 3,
                "stories": 2,
                "parking": 2,
                "airconditioning": "yes",
                "prefarea": "yes",
                "furnishingstatus": "furnished",
            },
        ]
    )
    assert len(comp["comparison"]) == 2
    assert comp["summary"]["price_spread"] > 0

    shap_res = explain_property_shap_tool(
        area=5000,
        bedrooms=3,
        bathrooms=2,
        stories=2,
        parking=1,
        mainroad=None,
        top_n=None,
    )
    assert "local_explanation" in shap_res
    assert "global_shap_importance" in shap_res

    for kind in (
        "correlation",
        "group_by",
        "outliers",
        "price_segments",
        "model_performance",
    ):
        res = analyze_market_data_tool(kind)
        assert res["analysis_type"] == kind

    unknown = json.loads(execute_tool("nonexistent_tool", {}))
    assert "error" in unknown


# --------------------------------------------------------------------------- #
# RAG
# --------------------------------------------------------------------------- #
@pytest.fixture
def rag_sources() -> dict[str, bytes]:
    return {
        "guide.pdf": _make_sample_pdf_bytes(
            "Capitalization rate equals net operating income divided by current property market value."
        ),
        "method.docx": _make_sample_docx_bytes(
            [
                "Quarterly Housing Methodology: Hedonic regression estimates property prices using square footage, bedrooms, bathrooms, and neighborhood amenities.",
                "Gross rental yield measures annual rental income divided by total property purchase cost.",
            ]
        ),
        "brief.txt": (
            b"Market Research Brief: Properties with central air conditioning and preferred-area access "
            b"consistently command higher valuation premiums in residential submarkets."
        ),
    }


def test_rag_text_extraction(rag_sources: dict[str, bytes]) -> None:
    assert (
        "Capitalization rate"
        in extract_document_segments(rag_sources["guide.pdf"], "guide.pdf")[0]["text"]
    )
    assert (
        "Hedonic regression"
        in extract_document_segments(rag_sources["method.docx"], "method.docx")[0][
            "text"
        ]
    )
    assert (
        "air conditioning"
        in extract_document_segments(rag_sources["brief.txt"], "brief.txt")[0]["text"]
    )


@integration
def test_rag_ingest_persistence_and_retrieval(
    tmp_path: Path, rag_sources: dict[str, bytes]
) -> None:
    rag = RAGEngine(store_dir=tmp_path)
    for name, data in rag_sources.items():
        rag.ingest_file(data, name)
    assert len(rag.list_documents()) == 3

    # Reload from disk to test FAISS + JSON persistence
    reloaded = RAGEngine(store_dir=tmp_path)
    assert len(reloaded.chunks) == len(rag.chunks)

    hits = reloaded.retrieve(
        "How is capitalization rate calculated?", top_k=3, min_score=0.25
    )
    assert hits
    assert hits[0].source == "guide.pdf"

    removed = reloaded.delete_document("brief.txt")
    assert removed > 0
    assert len(reloaded.list_documents()) == 2


@integration
def test_rag_refuses_unrelated_question(
    tmp_path: Path, rag_sources: dict[str, bytes]
) -> None:
    rag = RAGEngine(store_dir=tmp_path)
    for name, data in rag_sources.items():
        rag.ingest_file(data, name)

    # Must short-circuit before any LLM call: no Groq client may be constructed.
    with patch("rag.rag_engine.Groq") as groq_cls:
        unrelated = rag.answer_question(
            "What is the melting point of titanium alloy?",
            min_score=0.45,
            api_key="dummy-not-called",
        )
    groq_cls.assert_not_called()
    assert unrelated.has_sufficient_context is False
    assert unrelated.citations == []
    assert "do not contain" in unrelated.answer.lower()


@integration
def test_rag_no_answer_token_is_stripped(
    tmp_path: Path, rag_sources: dict[str, bytes]
) -> None:
    rag = RAGEngine(store_dir=tmp_path)
    for name, data in rag_sources.items():
        rag.ingest_file(data, name)

    no_ans_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=f"{NO_ANSWER_TOKEN} The uploaded documents do not contain the answer to this question."
                )
            )
        ]
    )
    mock_groq = MagicMock()
    mock_groq.chat.completions.create.return_value = no_ans_resp
    with patch("rag.rag_engine.Groq", return_value=mock_groq):
        no_ans = rag.answer_question(
            "What is the capitalization rate formula?",
            min_score=0.1,
            api_key="gsk_test_mock_key",
        )
    assert no_ans.has_sufficient_context is False
    assert NO_ANSWER_TOKEN not in no_ans.answer
    assert no_ans.citations == []


# --------------------------------------------------------------------------- #
# Agent loop
# --------------------------------------------------------------------------- #
class _StubToolChatModel(BaseChatModel):
    """Minimal LangChain BaseChatModel stub for deterministic offline agent testing."""

    responses: list[AIMessage]
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "stub-groq"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.idx >= len(self.responses):
            raise AssertionError(
                f"Stub LLM called {self.idx + 1} times but only {len(self.responses)} responses were scripted"
            )
        msg = self.responses[self.idx]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_groq_agent_requires_api_key() -> None:
    with patch.dict("os.environ", {"GROQ_API_KEY": ""}, clear=False):
        agent_no_key = RealEstateAnalystAgent(api_key="")
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            agent_no_key.run("Predict a 5000 sqft home")


def test_groq_agent_tool_calling_loop() -> None:
    # Full LangChain agent loop executing the real get_market_statistics tool
    stub_llm = _StubToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "get_market_statistics",
                        "args": {"bedrooms": 3},
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="In the dataset, 3-bedroom homes represent the core mid-market segment."
            ),
        ]
    )

    with patch("agents.analyst_agent.ChatGroq", return_value=stub_llm):
        agent = RealEstateAnalystAgent(api_key="gsk_test_mock_key")
        result = agent.run("Summarize market statistics for 3 bedroom homes")

    assert stub_llm.idx == 2  # exactly one tool round-trip + one final answer
    assert len(result.tool_traces) == 1
    assert result.tool_traces[0]["tool"] == "get_market_statistics"
    assert result.tool_traces[0]["output"]["matching_properties"] == 300
    assert "3-bedroom" in result.answer
