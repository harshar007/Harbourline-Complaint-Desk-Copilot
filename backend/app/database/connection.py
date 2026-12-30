"""SQLAlchemy engine and session management for Harbourline Complaint Desk Copilot."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.core.constants import DEFAULT_SQLITE_PATH


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


def get_database_url() -> str:
    """Resolve database URL from environment, defaulting to local SQLite."""
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a configured SQLAlchemy engine (supports SQLite and PostgreSQL)."""
    url = database_url or get_database_url()
    is_sqlite = url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(url, connect_args=connect_args, future=True)

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

    return engine


engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


@contextmanager
def get_db_session(custom_engine: Engine | None = None) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session scope."""
    factory = (
        sessionmaker(bind=custom_engine, autoflush=False, autocommit=False, future=True)
        if custom_engine is not None
        else SessionLocal
    )
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
