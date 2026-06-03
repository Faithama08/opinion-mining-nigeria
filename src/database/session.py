"""
Database engine, session factory, and table initialisation.
Import get_db() for FastAPI dependency injection.
Import init_db() to create all tables on first run.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from typing import Generator
from loguru import logger

from src.config import settings
from src.database.models import Base


# ── Engine ───────────────────────────────────────────────────────────────────
# connect_args only needed for SQLite (allows multiple threads in FastAPI)
connect_args = (
    {"check_same_thread": False}
    if settings.DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    echo=False,           # set True to log all SQL (useful for debugging)
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


# ── Table creation ────────────────────────────────────────────────────────────
def init_db() -> None:
    """Create all tables if they don't exist. Safe to call multiple times."""
    logger.info("Initialising database at: {}", settings.DATABASE_URL)
    Base.metadata.create_all(bind=engine)
    logger.success("Database ready.")


# ── FastAPI dependency ────────────────────────────────────────────────────────
def get_db() -> Generator[Session, None, None]:
    """
    Yield a database session for use in FastAPI route handlers.

    Usage:
        @router.get("/example")
        def example(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
