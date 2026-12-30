"""Repository helpers for reading complaint records from SQL."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models import Complaint


class ComplaintRepository:
    """Read-only data access layer for complaints."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_id(self, complaint_id: int) -> Complaint | None:
        return self.session.get(Complaint, int(complaint_id))

    def count(self) -> int:
        return int(self.session.execute(select(func.count(Complaint.complaint_id))).scalar_one())

    def search(
        self,
        *,
        product_group: str | None = None,
        year: int | None = None,
        query: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> list[Complaint]:
        stmt = select(Complaint)
        if product_group:
            stmt = stmt.where(Complaint.product_group == product_group)
        if year is not None:
            stmt = stmt.where(Complaint.year == int(year))
        if query:
            like = f"%{query.strip()}%"
            stmt = stmt.where(
                Complaint.narrative.ilike(like)
                | Complaint.issue.ilike(like)
                | Complaint.company.ilike(like)
            )
        stmt = stmt.order_by(Complaint.date_received.desc(), Complaint.complaint_id.desc())
        stmt = stmt.offset(max(0, offset)).limit(max(1, min(limit, 200)))
        return list(self.session.execute(stmt).scalars().all())

    def overview_stats(self) -> dict[str, Any]:
        total = self.count()
        overall_relief = float(
            self.session.execute(select(func.avg(Complaint.relief))).scalar_one() or 0.0
        )

        by_year_rows = self.session.execute(
            select(
                Complaint.year,
                func.count(Complaint.complaint_id),
                func.avg(Complaint.relief),
            )
            .group_by(Complaint.year)
            .order_by(Complaint.year)
        ).all()

        by_group_rows = self.session.execute(
            select(
                Complaint.product_group,
                func.count(Complaint.complaint_id),
                func.avg(Complaint.relief),
            )
            .group_by(Complaint.product_group)
            .order_by(func.count(Complaint.complaint_id).desc())
        ).all()

        return {
            "total_complaints": total,
            "overall_relief_rate": round(overall_relief, 4),
            "by_year": [
                {
                    "year": int(y),
                    "complaints": int(c),
                    "relief_rate": round(float(r or 0.0), 4),
                }
                for y, c, r in by_year_rows
            ],
            "by_product_group": [
                {
                    "product_group": str(g),
                    "complaints": int(c),
                    "relief_rate": round(float(r or 0.0), 4),
                }
                for g, c, r in by_group_rows
            ],
        }
