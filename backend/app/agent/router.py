"""Deterministic multi-tool router for offline/no-API-key execution."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from backend.app.core.constants import PRODUCT_GROUPS
from backend.app.guardrails.input_validation import extract_complaint_id

_REG_KEYWORDS = re.compile(
    r"\b(rule|rules|regulation|reg\s+[ezfv]|law|legal|liability|liable|error\s+resolution|investigat\w*|"
    r"stop\s+payment|recurring|inconvenient|call\w*|frequency|validation\s+notice|validate|"
    r"billing\s+error|statement|due\s+date|unauthori[sz]ed|frivolous|direct\s+dispute|furnisher|"
    r"how\s+long|how\s+far\s+ahead|how\s+often|what\s+times|deadline|limit|must\s+a\s+bank|must\s+a\s+debt)\b",
    re.IGNORECASE,
)
_SIMILAR_KEYWORDS = re.compile(
    r"\b(similar|earlier|past\s+cases?|precedent|like\s+this|like\s+complaint|other\s+complaints?|"
    r"how\s+did\s+similar|comparable)\b",
    re.IGNORECASE,
)
_RELIEF_KEYWORDS = re.compile(
    r"\b(relief|risk|risky|likely|likelihood|probability|predict|chance|triage|priority)\b",
    re.IGNORECASE,
)
_CLASSIFY_KEYWORDS = re.compile(
    r"\b(classif\w*|product\s+group|category|which\s+product|what\s+is\s+this\s+about|route|belong\s+to)\b",
    re.IGNORECASE,
)
_SQL_KEYWORDS = re.compile(
    r"\b(how\s+many|count|share|rate|percentage|percent|average|avg|total|compare|breakdown|stats|"
    r"statistics|select\s+|table|rows|by\s+year|by\s+product|look\s+up|lookup|details?\s+of|summary\s+of)\b",
    re.IGNORECASE,
)
_RAW_SQL_RE = re.compile(r"\b(SELECT|WITH)\b[\s\S]+", re.IGNORECASE)

_PRODUCT_SYNONYMS: dict[str, str] = {
    "credit reporting": "Credit reporting",
    "credit report": "Credit reporting",
    "debt collection": "Debt collection",
    "debt collector": "Debt collection",
    "bank account": "Bank account",
    "checking": "Bank account",
    "savings": "Bank account",
    "credit card": "Credit or prepaid card",
    "prepaid card": "Credit or prepaid card",
    "card": "Credit or prepaid card",
    "mortgage": "Mortgage",
    "money transfer": "Money transfer",
    "zelle": "Money transfer",
    "wire": "Money transfer",
    "student loan": "Loans and other",
    "auto loan": "Loans and other",
    "vehicle loan": "Loans and other",
    "loan": "Loans and other",
}


@dataclass
class RoutePlan:
    complaint_id: int | None
    product_group: str | None
    years: list[int]
    raw_sql: str | None
    use_query_data: bool = False
    use_classify: bool = False
    use_predict_relief: bool = False
    use_regulations: bool = False
    use_similar_cases: bool = False
    regulation_filter: str | None = None
    classify_text: str | None = None


def detect_product_group(text: str) -> str | None:
    lower = text.lower()
    for pg in PRODUCT_GROUPS:
        if pg.lower() in lower:
            return pg
    for key, canonical in _PRODUCT_SYNONYMS.items():
        if key in lower:
            return canonical
    return None


def detect_regulation_filter(text: str) -> str | None:
    match = re.search(r"\bregulation\s+([ezfv])\b|\breg\s+([ezfv])\b", text, re.IGNORECASE)
    if match:
        letter = (match.group(1) or match.group(2)).upper()
        return f"Regulation {letter}"
    return None


def detect_years(text: str) -> list[int]:
    return sorted({int(y) for y in re.findall(r"\b(202[1-3])\b", text)})


def build_analytics_sql(product_group: str | None, years: list[int], question: str) -> str:
    """Construct a safe, read-only SQLite SELECT query for common analytical questions."""
    where_clauses: list[str] = []
    if product_group:
        where_clauses.append(f"product_group = '{product_group}'")
    if len(years) == 1:
        where_clauses.append(f"year = {years[0]}")
    elif len(years) > 1:
        in_list = ", ".join(str(y) for y in years)
        where_clauses.append(f"year IN ({in_list})")

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    q_low = question.lower()

    if "by product" in q_low or ("product" in q_low and not product_group):
        return (
            f"SELECT product_group, COUNT(*) AS complaints, ROUND(AVG(relief), 3) AS relief_rate "
            f"FROM complaints {where_sql} GROUP BY product_group ORDER BY complaints DESC"
        )
    if "by year" in q_low or len(years) >= 2 or not product_group:
        group_cols = "year, product_group" if product_group else "year"
        return (
            f"SELECT {group_cols}, COUNT(*) AS complaints, ROUND(AVG(relief), 3) AS relief_rate "
            f"FROM complaints {where_sql} GROUP BY {group_cols} ORDER BY year ASC"
        )
    return (
        f"SELECT year, product_group, COUNT(*) AS complaints, ROUND(AVG(relief), 3) AS relief_rate "
        f"FROM complaints {where_sql} GROUP BY year, product_group ORDER BY year ASC"
    )


def plan_route(
    question: str,
    *,
    last_complaint_id: int | None = None,
    last_product_group: str | None = None,
) -> RoutePlan:
    """Determine which of the 5 tools should execute for a given user question."""
    q = (question or "").strip()
    explicit_id = extract_complaint_id(q)
    product_group = detect_product_group(q)
    years = detect_years(q)
    reg_filter = detect_regulation_filter(q)

    raw_sql_match = _RAW_SQL_RE.search(q)
    raw_sql = raw_sql_match.group(0).strip() if raw_sql_match and q.lower().lstrip().startswith(("select", "with", "run:")) else None
    if raw_sql is None and q.lower().startswith("run:"):
        raw_sql = q[4:].strip()

    # Follow-up memory: reuse previous complaint ID only when question implies a complaint reference
    is_followup_ref = bool(re.search(r"\b(it|its|that\s+complaint|this\s+complaint|that\s+case|same\s+case|same\s+one)\b", q, re.IGNORECASE))
    complaint_id = explicit_id or (last_complaint_id if is_followup_ref else None)

    has_reg = bool(_REG_KEYWORDS.search(q))
    has_sim = bool(_SIMILAR_KEYWORDS.search(q))
    has_rel = bool(_RELIEF_KEYWORDS.search(q))
    has_cls = bool(_CLASSIFY_KEYWORDS.search(q))
    has_sql = bool(_SQL_KEYWORDS.search(q)) or bool(raw_sql)

    # Pure SQL analytics check (e.g. "What share of 2023 mortgage complaints ended in relief, and 2022?")
    if (has_sql and not complaint_id and not has_reg and not has_sim and not has_cls):
        return RoutePlan(
            complaint_id=None,
            product_group=product_group,
            years=years,
            raw_sql=raw_sql,
            use_query_data=True,
        )

    plan = RoutePlan(
        complaint_id=complaint_id,
        product_group=product_group or (last_product_group if is_followup_ref else None),
        years=years,
        raw_sql=raw_sql,
        regulation_filter=reg_filter,
    )

    if complaint_id is not None:
        # Scenario: "Look up complaint 4829105, tell me its product group and how risky it is."
        plan.use_query_data = True
        if has_cls or (not has_sim and not has_reg and not has_rel):
            plan.use_classify = True
        if has_rel or (not has_sim and not has_cls and not has_reg):
            plan.use_predict_relief = True
        if has_rel and ("product group" in q.lower() or "classif" in q.lower()):
            plan.use_classify = True
        if has_reg:
            plan.use_regulations = True
        if has_sim:
            plan.use_similar_cases = True
        # Ensure multi-intent lookup gets classify + predict_relief when "risk" or "look up"
        if "look up" in q.lower() and (has_rel or has_cls):
            plan.use_classify = True
            plan.use_predict_relief = True
        return plan

    # Free-text complaint classification
    if has_cls and len(q.split()) >= 8 and not has_reg:
        plan.use_classify = True
        plan.classify_text = q
        if has_sim:
            plan.use_similar_cases = True
        return plan

    if has_reg:
        plan.use_regulations = True
    if has_sim:
        plan.use_similar_cases = True
    if has_sql and not has_reg:
        plan.use_query_data = True

    # Default fallback: if question looks regulatory/policy, search regulations; else run similar cases + regulations
    if not any([plan.use_query_data, plan.use_classify, plan.use_predict_relief, plan.use_regulations, plan.use_similar_cases]):
        plan.use_regulations = True
        if len(q.split()) >= 12:
            plan.use_classify = True
            plan.classify_text = q

    return plan
