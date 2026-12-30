"""SQLAlchemy ORM models for complaints and federal regulations."""

from __future__ import annotations

from sqlalchemy import Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.connection import Base


class Complaint(Base):
    """Cleaned CFPB complaint record (constant `submitted_via` dropped)."""

    __tablename__ = "complaints"

    complaint_id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    date_received: Mapped[str] = mapped_column(String(10), nullable=False, index=True)
    year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    month: Mapped[int] = mapped_column(Integer, nullable=False)
    day_of_week: Mapped[int] = mapped_column(Integer, nullable=False)
    split: Mapped[str] = mapped_column(String(10), nullable=False, index=True)

    product: Mapped[str] = mapped_column(String(160), nullable=False)
    product_group: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    sub_product: Mapped[str] = mapped_column(String(160), nullable=False)
    issue: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    sub_issue: Mapped[str] = mapped_column(String(200), nullable=False)

    narrative: Mapped[str] = mapped_column(Text, nullable=False)
    narrative_words: Mapped[int] = mapped_column(Integer, nullable=False)
    company: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    state: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    tags: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    # Outcome / post-response fields (NEVER used as ML model features!)
    company_response: Mapped[str] = mapped_column(String(120), nullable=False)
    company_public_response: Mapped[str] = mapped_column(String(200), nullable=False)
    timely_response: Mapped[str] = mapped_column(String(10), nullable=False)
    relief: Mapped[int] = mapped_column(Integer, nullable=False, index=True)

    __table_args__ = (
        Index("ix_complaints_year_product_group", "year", "product_group"),
        Index("ix_complaints_product_group_relief", "product_group", "relief"),
    )


class Regulation(Base):
    """US CFR federal regulation section (Regulations E, Z, F, and V)."""

    __tablename__ = "regulations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    regulation: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    part: Mapped[str] = mapped_column(String(32), nullable=False)
    section: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    heading: Mapped[str] = mapped_column(String(300), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    word_count: Mapped[int] = mapped_column(Integer, nullable=False)

    __table_args__ = (
        Index("ix_regulations_reg_section", "regulation", "section", unique=True),
    )
