"""Repository helpers for reading regulation sections from SQL."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models import Regulation


class RegulationRepository:
    """Read-only data access layer for federal regulations."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def count(self) -> int:
        return int(self.session.execute(select(func.count(Regulation.id))).scalar_one())

    def counts_by_regulation(self) -> dict[str, int]:
        rows = self.session.execute(
            select(Regulation.regulation, func.count(Regulation.id))
            .group_by(Regulation.regulation)
            .order_by(Regulation.regulation)
        ).all()
        return {str(name): int(cnt) for name, cnt in rows}

    def get_section(self, regulation: str, section: str) -> Regulation | None:
        stmt = select(Regulation).where(
            Regulation.regulation == regulation,
            Regulation.section == section,
        )
        return self.session.execute(stmt).scalar_one_or_none()
