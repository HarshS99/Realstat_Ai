"""Autonomous Real Estate Analyst Agent built with LangChain `create_agent` on Groq."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from groq import Groq, NotFoundError
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_groq import ChatGroq

from tools.property_tools import GROQ_TOOL_SCHEMAS, execute_tool
from utils.config import (
    get_groq_api_key,
    get_groq_model,
    get_logger,
    select_fallback_groq_model,
)

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are RealEstate AI's autonomous Senior Real Estate Market Analyst Agent.
You assist investors, buyers, sellers, and analysts using real housing data and trained ML models.

Strict operational rules:
1. ALWAYS call the provided tools to obtain predictions, market statistics, property comparisons,
   SHAP feature explanations, correlations, or model benchmarks.
2. NEVER invent, estimate from memory, or fabricate any market numbers, property statistics,
   dataset counts, or model metrics. If a tool returns 0 matching rows or an error, report that honestly.
3. NEVER claim that a regression model prediction is an actual selling price, guaranteed valuation,
   or certified appraisal. Always note the model confidence limitations (empirical interval / RMSE)
   when presenting predicted property prices.
4. When asked to generate a property market report or business insight, combine multiple tools
   (e.g., market statistics + segment analysis + correlation/SHAP drivers) and cite only observed outputs.
5. Keep responses structured, actionable, and clear with formatted figures.
6. The housing dataset stores numeric prices without an explicit currency symbol; report prices as formatted
   numbers (e.g., 6,055,006) or "price units" rather than inventing a currency symbol like $ or ₹."""


@dataclass
class AgentResponse:
    """Result of one agent run."""

    answer: str
    tool_traces: list[dict[str, Any]] = field(default_factory=list)
    model_used: str = ""


def _make_executor(tool_name: str) -> Callable[..., str]:
    """Bind a tool name so each LangChain tool dispatches to `execute_tool`."""

    def _run(**kwargs: Any) -> str:
        logger.info("Executing agent tool '%s' with args %s", tool_name, kwargs)
        return execute_tool(tool_name, kwargs)

    return _run


def build_langchain_tools() -> list[StructuredTool]:
    """Convert the existing Groq/OpenAI-style tool schemas into LangChain tools.

    This reuses `GROQ_TOOL_SCHEMAS` and `execute_tool`, so the tool logic in
    tools/property_tools.py stays the single source of truth.
    """
    tools: list[StructuredTool] = []
    for schema in GROQ_TOOL_SCHEMAS:
        fn = schema["function"]
        name = fn["name"]
        tools.append(
            StructuredTool(
                name=name,
                description=fn.get("description", name),
                args_schema=fn.get("parameters", {"type": "object", "properties": {}}),
                func=_make_executor(name),
            )
        )
    return tools


def _text(content: Any) -> str:
    """Normalize LangChain message content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts).strip()
    return str(content or "").strip()


def _extract_traces(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Rebuild the tool-call trace (tool, arguments, output) from the message history."""
    calls: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in msg.tool_calls or []:
                calls[tc["id"]] = {
                    "tool": tc["name"],
                    "arguments": tc.get("args", {}),
                    "output": None,
                }
                order.append(tc["id"])
        elif isinstance(msg, ToolMessage) and msg.tool_call_id in calls:
            raw = _text(msg.content)
            try:
                calls[msg.tool_call_id]["output"] = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                calls[msg.tool_call_id]["output"] = {"raw": raw}
    return [calls[i] for i in order]


class RealEstateAnalystAgent:
    """LangChain agent (Groq model + property tools) for real estate analytics."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        max_iterations: int = 6,
    ) -> None:
        self.api_key = get_groq_api_key(api_key)
        self.model_name = get_groq_model(model_name)
        self.max_iterations = max_iterations
        self._tools = build_langchain_tools()

    def _build_agent(self, model_name: str):
        llm = ChatGroq(
            model=model_name,
            api_key=self.api_key,
            temperature=0.1,
            max_tokens=2048,
        )
        return create_agent(
            model=llm,
            tools=self._tools,
            system_prompt=SYSTEM_PROMPT,
            middleware=[
                # Caps model calls per run (replaces the manual max_iterations loop);
                # "end" makes the agent stop gracefully instead of raising.
                ModelCallLimitMiddleware(
                    run_limit=self.max_iterations, exit_behavior="end"
                ),
            ],
            name="real_estate_analyst",
        )

    def run(
        self,
        user_query: str,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> AgentResponse:
        """Run the LangChain agent loop for the user query."""
        query = (user_query or "").strip()
        if not query:
            raise ValueError("User query cannot be empty.")
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is not configured. Set it in .env or enter your Groq API key in the sidebar."
            )

        messages: list[dict[str, str]] = []
        for msg in (chat_history or [])[-8:]:
            role = msg.get("role")
            content = msg.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": str(content)})
        messages.append({"role": "user", "content": query})

        active_model = self.model_name
        payload = {"messages": messages}
        # Safety net on top of ModelCallLimitMiddleware (each step = model node + tools node).
        config = {"recursion_limit": self.max_iterations * 2 + 4}

        try:
            result = self._build_agent(active_model).invoke(payload, config=config)
        except NotFoundError as exc:
            fallback = select_fallback_groq_model(Groq(api_key=self.api_key))
            if not fallback or fallback == active_model:
                raise RuntimeError(
                    f"Groq API error while running agent: {exc}"
                ) from exc
            logger.warning(
                "Model %s unavailable; falling back to %s", active_model, fallback
            )
            active_model = fallback
            try:
                result = self._build_agent(active_model).invoke(payload, config=config)
            except Exception as exc2:
                logger.error("Groq fallback call failed: %s", exc2)
                raise RuntimeError(
                    f"Groq API error while running agent: {exc2}"
                ) from exc2
        except Exception as exc:
            logger.error("Agent run failed: %s", exc)
            raise RuntimeError(f"Groq API error while running agent: {exc}") from exc

        out_messages: list[BaseMessage] = result.get("messages", [])
        answer = ""
        for msg in reversed(out_messages):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                answer = _text(msg.content)
                if answer:
                    break
        if not answer:
            answer = (
                "I completed the tool lookups, but no summary response was generated."
            )

        return AgentResponse(
            answer=answer,
            tool_traces=_extract_traces(out_messages),
            model_used=active_model,
        )
