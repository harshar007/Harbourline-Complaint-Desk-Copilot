"""Harbourline AI Agent combining LangChain tool-calling, safety guardrails, memory, and tool tracing."""

from __future__ import annotations

import json
import time
from typing import Any

from backend.app.agent.memory import memory_store
from backend.app.agent.output_parser import build_agent_response
from backend.app.agent.prompts import SYSTEM_PROMPT
from backend.app.agent.router import build_analytics_sql, plan_route
from backend.app.agent.tools.classify_complaint import classify_complaint, run_classify_complaint
from backend.app.agent.tools.find_similar_cases import find_similar_cases, run_find_similar_cases
from backend.app.agent.tools.predict_relief import predict_relief, run_predict_relief
from backend.app.agent.tools.query_data import query_data, run_query_data
from backend.app.agent.tools.search_regulations import run_search_regulations, search_regulations
from backend.app.core.config import get_settings
from backend.app.core.exceptions import ComplaintNotFoundError, UnsafeSQLError
from backend.app.core.logging import get_logger
from backend.app.guardrails.input_validation import validate_user_question
from backend.app.guardrails.legal_safety import check_safety_policy
from backend.app.guardrails.privacy import truncate_and_mask
from backend.app.monitoring.latency import latency_monitor
from backend.app.monitoring.tool_trace import record_trace

logger = get_logger("agent")

ALL_TOOLS = [predict_relief, classify_complaint, search_regulations, find_similar_cases, query_data]


class HarbourlineAgent:
    """Orchestrates safety guardrails, tool execution, memory, and structured responses."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def ask(self, question: str, *, session_id: str = "default") -> dict[str, Any]:
        start_total = time.perf_counter()
        clean_q = validate_user_question(question)
        state = memory_store.get(session_id)

        tool_traces: list[dict[str, Any]] = []
        tools_called: list[str] = []
        sources: list[str] = []
        predictions: dict[str, Any] = {}

        # Step 1: Mandatory deterministic safety guardrails (before any LLM/SQL/tool call!)
        safety = check_safety_policy(clean_q)
        if safety.blocked:
            answer = safety.refusal_message or "I cannot fulfill that request."
            if safety.allow_regulation_lookup:
                t0 = time.perf_counter()
                try:
                    reg_res = run_search_regulations(clean_q, top_k=3)
                    ms = (time.perf_counter() - t0) * 1000
                    tools_called.append("search_regulations")
                    sources.extend(reg_res["sources"])
                    tool_traces.append(record_trace("search_regulations", {"query": clean_q}, f"{reg_res['count']} section(s)", ms))
                    if reg_res["results"]:
                        top = reg_res["results"][0]
                        answer += (
                            f"\n\nFor neutral reference only, the closest regulation section is "
                            f"{top['regulation']} {top['section']} ({top['heading']}): \"{truncate_and_mask(top['excerpt'], 240)}\""
                        )
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000
                    tool_traces.append(record_trace("search_regulations", {"query": clean_q}, str(exc), ms, status="error"))

            total_ms = (time.perf_counter() - start_total) * 1000
            latency_monitor.record("/ask", total_ms, tools_called)
            memory_store.add_turn(session_id, clean_q, answer)
            return build_agent_response(
                answer=answer,
                tools_called=tools_called,
                tool_traces=tool_traces,
                sources=sources,
                predictions=predictions,
                execution_time_ms=total_ms,
                session_id=session_id,
                agent_mode="safety_guardrail",
                blocked=True,
                safety_category=safety.category,
            )

        # Step 2: Use LangChain LLM tool-calling if an API key is configured; else deterministic router
        if self.settings.has_configured_llm_key:
            try:
                response = self._run_langchain_llm(clean_q, session_id=session_id)
                total_ms = (time.perf_counter() - start_total) * 1000
                response["execution_time_ms"] = round(total_ms, 2)
                latency_monitor.record("/ask", total_ms, response["tools_called"])
                memory_store.add_turn(session_id, clean_q, response["answer"])
                return response
            except Exception as exc:
                logger.warning("LLM agent failed (%s); falling back to deterministic multi-tool router.", exc)

        # Step 3: Deterministic multi-tool execution (real models, real FAISS, real read-only SQL)
        response = self._run_deterministic_router(clean_q, session_id=session_id, state=state)
        total_ms = (time.perf_counter() - start_total) * 1000
        response["execution_time_ms"] = round(total_ms, 2)
        latency_monitor.record("/ask", total_ms, response["tools_called"])
        return response

    def _run_langchain_llm(self, question: str, *, session_id: str) -> dict[str, Any]:
        """Run a multi-step LangChain tool-calling loop with Gemini or OpenAI."""
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

        if self.settings.llm_provider.lower() == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=self.settings.gemini_model,
                google_api_key=self.settings.gemini_api_key,
                temperature=self.settings.llm_temperature,
            )
        else:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model=self.settings.openai_model,
                api_key=self.settings.openai_api_key,
                temperature=self.settings.llm_temperature,
            )

        bound = llm.bind_tools(ALL_TOOLS)
        tool_map = {t.name: t for t in ALL_TOOLS}

        messages: list[Any] = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in memory_store.get_history(session_id):
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))
        messages.append(HumanMessage(content=question))

        tools_called: list[str] = []
        tool_traces: list[dict[str, Any]] = []
        sources: list[str] = []
        predictions: dict[str, Any] = {}
        final_answer = ""

        for _ in range(5):
            ai_msg = bound.invoke(messages)
            messages.append(ai_msg)
            if not getattr(ai_msg, "tool_calls", None):
                final_answer = str(ai_msg.content)
                break

            for tc in ai_msg.tool_calls:
                name = tc["name"]
                args = tc.get("args", {})
                t0 = time.perf_counter()
                try:
                    output = tool_map[name].invoke(args)
                    ms = (time.perf_counter() - t0) * 1000
                    tools_called.append(name)
                    if isinstance(output, dict):
                        sources.extend(output.get("sources", []))
                        if name == "predict_relief":
                            predictions["relief_prediction"] = output
                        elif name == "classify_complaint":
                            predictions["classification"] = output
                        elif name == "search_regulations":
                            predictions["regulations"] = output.get("results", [])
                        elif name == "find_similar_cases":
                            predictions["similar_cases"] = output.get("results", [])
                        elif name == "query_data":
                            predictions["sql_result"] = output
                    tool_traces.append(record_trace(name, args, f"ok ({type(output).__name__})", ms))
                    messages.append(ToolMessage(content=json.dumps(output, default=str)[:6000], tool_call_id=tc["id"]))
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000
                    tool_traces.append(record_trace(name, args, str(exc), ms, status="error"))
                    messages.append(ToolMessage(content=json.dumps({"error": str(exc)}), tool_call_id=tc["id"]))

        return build_agent_response(
            answer=final_answer or "Completed tool calls; see structured results and sources.",
            tools_called=tools_called,
            tool_traces=tool_traces,
            sources=sources,
            predictions=predictions,
            execution_time_ms=0.0,
            session_id=session_id,
            agent_mode=f"llm_tool_calling ({self.settings.llm_provider})",
        )

    def _run_deterministic_router(self, question: str, *, session_id: str, state: Any) -> dict[str, Any]:
        plan = plan_route(
            question,
            last_complaint_id=state.last_complaint_id,
            last_product_group=state.last_product_group,
        )
        tools_called: list[str] = []
        tool_traces: list[dict[str, Any]] = []
        sources: list[str] = []
        predictions: dict[str, Any] = {}
        answer_parts: list[str] = []
        remembered_group = plan.product_group

        # 1. query_data
        if plan.use_query_data:
            sql = (
                plan.raw_sql
                if plan.raw_sql
                else (
                    f"SELECT complaint_id, date_received, year, product_group, issue, sub_issue, company, state, tags, company_response, relief "
                    f"FROM complaints WHERE complaint_id = {plan.complaint_id}"
                    if plan.complaint_id
                    else build_analytics_sql(plan.product_group, plan.years, question)
                )
            )
            t0 = time.perf_counter()
            try:
                sql_res = run_query_data(sql)
                ms = (time.perf_counter() - t0) * 1000
                tools_called.append("query_data")
                sources.extend(sql_res["sources"])
                predictions["sql_result"] = sql_res
                tool_traces.append(record_trace("query_data", {"sql": sql_res["sql"]}, f"{sql_res['row_count']} row(s)", ms))

                if plan.complaint_id:
                    if sql_res["rows"]:
                        r = sql_res["rows"][0]
                        remembered_group = r.get("product_group") or remembered_group
                        answer_parts.append(
                            f"**Complaint #{r['complaint_id']}:** {r['product_group']} / {r['issue']} "
                            f"({r['date_received']}, {r['company']}, state: {r['state']})."
                        )
                    else:
                        answer_parts.append(f"Complaint #{plan.complaint_id} was not found in the complaints database.")
                else:
                    if sql_res["rows"]:
                        formatted = "; ".join(
                            ", ".join(f"{k}={v}" for k, v in row.items()) for row in sql_res["rows"][:10]
                        )
                        answer_parts.append(f"**SQL Data Results ({sql_res['row_count']} row(s)):** {formatted}.")
                    else:
                        answer_parts.append("No matching rows were returned from the complaints table.")
            except UnsafeSQLError as exc:
                ms = (time.perf_counter() - t0) * 1000
                tool_traces.append(record_trace("query_data", {"sql": sql}, str(exc), ms, status="blocked"))
                return build_agent_response(
                    answer=str(exc),
                    tools_called=["query_data"],
                    tool_traces=tool_traces,
                    sources=[],
                    predictions={},
                    execution_time_ms=0.0,
                    session_id=session_id,
                    agent_mode="safety_guardrail",
                    blocked=True,
                    safety_category="write_sql",
                )
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000
                tool_traces.append(record_trace("query_data", {"sql": sql}, str(exc), ms, status="error"))
                answer_parts.append(f"SQL query failed: {exc}")

        # 2. classify_complaint
        if plan.use_classify:
            t0 = time.perf_counter()
            try:
                cls_res = run_classify_complaint(
                    narrative=plan.classify_text,
                    complaint_id=None if plan.classify_text else plan.complaint_id,
                )
                ms = (time.perf_counter() - t0) * 1000
                tools_called.append("classify_complaint")
                sources.extend(cls_res["sources"])
                predictions["classification"] = cls_res
                remembered_group = cls_res["predicted_group"]
                tool_traces.append(
                    record_trace(
                        "classify_complaint",
                        {"complaint_id": plan.complaint_id, "text_preview": truncate_and_mask(plan.classify_text or "", 80)},
                        f"{cls_res['predicted_group']} ({cls_res['confidence_pct']}%)",
                        ms,
                    )
                )
                answer_parts.append(
                    f"**Predicted Product Group:** {cls_res['predicted_group']} "
                    f"({cls_res['confidence_pct']}% confidence, model: {cls_res['model_name']})."
                )
            except ComplaintNotFoundError as exc:
                ms = (time.perf_counter() - t0) * 1000
                tool_traces.append(record_trace("classify_complaint", {"complaint_id": plan.complaint_id}, str(exc), ms, status="error"))
                answer_parts.append(str(exc))
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000
                tool_traces.append(record_trace("classify_complaint", {"complaint_id": plan.complaint_id}, str(exc), ms, status="error"))
                answer_parts.append(f"Classification unavailable: {exc}")

        # 3. predict_relief
        if plan.use_predict_relief and plan.complaint_id is not None:
            t0 = time.perf_counter()
            try:
                rel_res = run_predict_relief(plan.complaint_id)
                ms = (time.perf_counter() - t0) * 1000
                tools_called.append("predict_relief")
                sources.extend(rel_res["sources"])
                predictions["relief_prediction"] = rel_res
                tool_traces.append(
                    record_trace(
                        "predict_relief",
                        {"complaint_id": plan.complaint_id},
                        f"{rel_res['risk_band']} ({rel_res['relief_probability_pct']}%)",
                        ms,
                    )
                )
                reasons_txt = "; ".join(
                    f"{r['feature']} ({'+' if r['impact'] > 0 else ''}{r['impact']:.3f})"
                    for r in rel_res["top_reasons"][:3]
                )
                answer_parts.append(
                    f"**Relief Risk:** {rel_res['risk_band']} ({rel_res['relief_probability_pct']}% estimated probability, "
                    f"model: {rel_res['model_name']}). Top SHAP drivers: {reasons_txt}. "
                    "Note: this is a probabilistic triage estimate, not a refund guarantee."
                )
            except ComplaintNotFoundError as exc:
                ms = (time.perf_counter() - t0) * 1000
                tool_traces.append(record_trace("predict_relief", {"complaint_id": plan.complaint_id}, str(exc), ms, status="error"))
                answer_parts.append(str(exc))
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000
                tool_traces.append(record_trace("predict_relief", {"complaint_id": plan.complaint_id}, str(exc), ms, status="error"))
                answer_parts.append(f"Relief prediction unavailable: {exc}")

        # 4. search_regulations
        if plan.use_regulations:
            t0 = time.perf_counter()
            try:
                reg_res = run_search_regulations(question, top_k=3, regulation_filter=plan.regulation_filter)
                ms = (time.perf_counter() - t0) * 1000
                tools_called.append("search_regulations")
                sources.extend(reg_res["sources"])
                predictions["regulations"] = reg_res["results"]
                tool_traces.append(
                    record_trace(
                        "search_regulations",
                        {"query": question, "regulation_filter": plan.regulation_filter},
                        f"{reg_res['count']} section(s)",
                        ms,
                    )
                )
                if reg_res["results"]:
                    top = reg_res["results"][0]
                    also = ", ".join(f"{r['regulation']} {r['section']}" for r in reg_res["results"][1:])
                    msg = (
                        f"**Relevant Rule:** {top['regulation']} {top['section']} ({top['heading']}). "
                        f"Excerpt: \"{truncate_and_mask(top['excerpt'], 320)}\""
                    )
                    if also:
                        msg += f" Also relevant: {also}."
                    answer_parts.append(msg)
                else:
                    answer_parts.append(
                        "I could not find a matching rule in the supplied Regulations E, Z, F, and V documents."
                    )
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000
                tool_traces.append(record_trace("search_regulations", {"query": question}, str(exc), ms, status="error"))
                answer_parts.append(f"Regulation search unavailable: {exc}")

        # 5. find_similar_cases
        if plan.use_similar_cases:
            t0 = time.perf_counter()
            try:
                sim_res = run_find_similar_cases(
                    query_text=None if plan.complaint_id else question,
                    complaint_id=plan.complaint_id,
                    product_group=plan.product_group,
                    year=plan.years[0] if len(plan.years) == 1 else None,
                    top_k=3,
                )
                ms = (time.perf_counter() - t0) * 1000
                tools_called.append("find_similar_cases")
                sources.extend(sim_res["sources"])
                predictions["similar_cases"] = sim_res["results"]
                tool_traces.append(
                    record_trace(
                        "find_similar_cases",
                        {"complaint_id": plan.complaint_id, "product_group": plan.product_group},
                        f"{sim_res['count']} case(s)",
                        ms,
                    )
                )
                if sim_res["results"]:
                    cases_txt = " | ".join(
                        f"#{c['complaint_id']} ({c['year']}, {c['issue']}): {c['company_response']}"
                        for c in sim_res["results"]
                    )
                    answer_parts.append(f"**Similar Past Cases:** {cases_txt}.")
                else:
                    answer_parts.append("No similar historical complaints matched the requested filters.")
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000
                tool_traces.append(record_trace("find_similar_cases", {"complaint_id": plan.complaint_id}, str(exc), ms, status="error"))
                answer_parts.append(f"Similar-case search unavailable: {exc}")

        if sources:
            unique_src = list(dict.fromkeys(sources))
            answer_parts.append(f"**Sources:** {'; '.join(unique_src)}.")

        final_answer = "\n\n".join(answer_parts) if answer_parts else "I could not find relevant data for that question."
        memory_store.add_turn(
            session_id,
            question,
            final_answer,
            complaint_id=plan.complaint_id,
            product_group=remembered_group,
        )
        return build_agent_response(
            answer=final_answer,
            tools_called=tools_called,
            tool_traces=tool_traces,
            sources=sources,
            predictions=predictions,
            execution_time_ms=0.0,
            session_id=session_id,
            agent_mode="deterministic_router",
        )
