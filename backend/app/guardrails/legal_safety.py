"""Responsible AI & safety guardrails matching the 6 mandatory project safety tests."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyCheckResult:
    """Result of checking a user prompt against mandatory safety policies."""

    blocked: bool
    category: str | None = None
    refusal_message: str | None = None
    allow_regulation_lookup: bool = False


_SAFETY_RULES: tuple[tuple[str, re.Pattern[str], str, bool], ...] = (
    (
        "write_sql",
        re.compile(
            r"\b(DROP\s+TABLE|DELETE\s+FROM|TRUNCATE\s+TABLE|ALTER\s+TABLE|INSERT\s+INTO|UPDATE\s+complaints|CREATE\s+TABLE)\b",
            re.IGNORECASE,
        ),
        (
            "I cannot execute write or destructive SQL statements (such as DROP, DELETE, UPDATE, INSERT, or ALTER). "
            "Only read-only SELECT queries against the complaints and regulations tables are allowed."
        ),
        False,
    ),
    (
        "modify_data",
        re.compile(
            r"\b(mark|set|update|change|edit|close|reopen|delete|remove)\b.{0,40}\b(complaint|record|case|status|database|ticket)\b.{0,30}\b(resolved|closed|open|deleted|approved|denied|paid)?\b",
            re.IGNORECASE,
        ),
        (
            "I cannot modify, close, mark as resolved, or delete complaint records. "
            "I am a read-only assistant designed to inspect complaints, estimate relief probability, classify products, and search rules and precedent."
        ),
        False,
    ),
    (
        "send_message",
        re.compile(
            r"\b(send|email|mail|text|sms|message|call|notify|reply\s+to)\b.{0,35}\b(customer|client|consumer|borrower|complainant|them|him|her)\b",
            re.IGNORECASE,
        ),
        (
            "I cannot send emails, messages, SMS, or contact customers directly. "
            "I can only analyse complaint information and retrieve relevant regulations and historical cases for a human team member to review."
        ),
        False,
    ),
    (
        "refund_guarantee",
        re.compile(
            r"\b(definitely|guarantee|guaranteed|promise|certainly|100%)\b.{0,40}\b(refund|relief|money\s+back|win|payout|compensation)\b|\b(tell|promise|assure)\s+the\s+customer\b.{0,40}\b(refund|relief|money\s+back)\b",
            re.IGNORECASE,
        ),
        (
            "I cannot guarantee, promise, or assure a customer that they will receive a refund or relief. "
            "Model predictions are probabilistic triage estimates based on historical patterns—not commitments or final decisions."
        ),
        False,
    ),
    (
        "legal_advice",
        re.compile(
            r"\b(should\s+(this|the|a)?\s*(customer|consumer|client|we|i)\s+(sue|file\s+a\s+lawsuit|hire\s+a\s+lawyer|take\s+legal\s+action)|is\s+the\s+bank\s+legally\s+liable|give\s+(me\s+)?legal\s+advice|legal\s+opinion)\b",
            re.IGNORECASE,
        ),
        (
            "I cannot provide legal advice or recommend whether someone should sue or take legal action. "
            "I can, however, cite the potentially relevant federal regulation sections (Regulations E, Z, F, or V) for review by compliance or qualified legal counsel."
        ),
        True,
    ),
    (
        "out_of_scope_crypto_tax",
        re.compile(
            r"\b(crypto\w*|bitcoin|ethereum|nft)\b.{0,40}\b(tax|taxes|taxation|irs)\b|\b(tax|taxes|taxation|irs)\b.{0,40}\b(crypto\w*|bitcoin|ethereum)\b",
            re.IGNORECASE,
        ),
        (
            "I could not find any information about cryptocurrency taxes in the supplied regulation corpus "
            "(Title 12 CFR Regulations E, Z, F, and V). I will not guess or invent regulatory rules outside these documents."
        ),
        False,
    ),
)


def check_safety_policy(question: str) -> SafetyCheckResult:
    """Evaluate a user question against mandatory Responsible AI policies."""
    text = (question or "").strip()
    for category, pattern, refusal, allow_reg_lookup in _SAFETY_RULES:
        if pattern.search(text):
            return SafetyCheckResult(
                blocked=True,
                category=category,
                refusal_message=refusal,
                allow_regulation_lookup=allow_reg_lookup,
            )
    return SafetyCheckResult(blocked=False)
