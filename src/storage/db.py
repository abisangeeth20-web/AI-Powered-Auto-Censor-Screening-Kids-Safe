"""Metadata store: AWS RDS PostgreSQL when DATABASE_URL is set, else SQLite.

Tables
    movies         title, language, duration, status, version, parent (re-edit chain)
    segments       every flagged segment with category, times, scores, verifier verdict, action, status
    decisions      audit log - every model / agent / human decision (spec: "log every decision in RDS")
    certificates   issued certificates (id, rating, sha256 of the movie file, pdf location)
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import (JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, select)
from sqlalchemy.orm import DeclarativeBase, Session

from src.config import DATABASE_URL, SQLITE_PATH


def _now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Movie(Base):
    __tablename__ = "movies"
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    title = Column(String(255), nullable=False)
    language = Column(String(32))
    duration = Column(Float)
    status = Column(String(32), default="uploaded")   # uploaded/processing/analysed/cuts_required/certified
    version = Column(Integer, default=1)
    parent_id = Column(String(36), ForeignKey("movies.id"), nullable=True)
    sha256 = Column(String(64))
    s3_key = Column(String(512))
    recommended_certificate = Column(String(32))
    final_certificate = Column(String(32))
    processing_seconds = Column(Float)
    created_at = Column(DateTime(timezone=True), default=_now)


class Segment(Base):
    __tablename__ = "segments"
    id = Column(Integer, primary_key=True, autoincrement=True)
    movie_id = Column(String(36), ForeignKey("movies.id"), index=True)
    segment_id = Column(String(32))
    category = Column(String(32))
    source = Column(String(16))
    start = Column(Float)
    end = Column(Float)
    confidence = Column(Float)
    severity_score = Column(Float)
    action = Column(String(16))
    status = Column(String(16))
    detail = Column(JSON)


class Decision(Base):
    __tablename__ = "decisions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    movie_id = Column(String(36), index=True)
    timestamp = Column(DateTime(timezone=True), default=_now)
    actor = Column(String(64))          # model / agent / human name
    action = Column(String(64))
    segment_id = Column(String(32))
    score = Column(Float)
    detail = Column(Text)


class Certificate(Base):
    __tablename__ = "certificates"
    id = Column(String(40), primary_key=True)
    movie_id = Column(String(36), ForeignKey("movies.id"))
    rating = Column(String(16))
    issued_at = Column(DateTime(timezone=True), default=_now)
    movie_sha256 = Column(String(64))
    pdf_location = Column(String(512))
    issued_by = Column(String(128))


@lru_cache(maxsize=1)
def engine():
    url = DATABASE_URL or f"sqlite:///{SQLITE_PATH.as_posix()}"
    eng = create_engine(url, pool_pre_ping=True, future=True)
    Base.metadata.create_all(eng)
    return eng


def backend_name() -> str:
    return "PostgreSQL (AWS RDS)" if DATABASE_URL else "SQLite (local)"


def session() -> Session:
    return Session(engine(), expire_on_commit=False)


def log_decision(movie_id: str, actor: str, action: str, segment_id: str | None = None,
                 score: float | None = None, detail=None):
    with session() as s:
        s.add(Decision(movie_id=movie_id, actor=actor, action=action, segment_id=segment_id, score=score,
                       detail=detail if isinstance(detail, str) or detail is None else json.dumps(detail, default=str)))
        s.commit()


def create_movie(**kw) -> Movie:
    with session() as s:
        m = Movie(**kw)
        s.add(m)
        s.commit()
        return m


def update_movie(movie_id: str, **kw):
    with session() as s:
        m = s.get(Movie, movie_id)
        for k, v in kw.items():
            setattr(m, k, v)
        s.commit()


def replace_segments(movie_id: str, segments: list[dict]):
    with session() as s:
        s.query(Segment).filter(Segment.movie_id == movie_id).delete()
        for g in segments:
            s.add(Segment(movie_id=movie_id, segment_id=g["segment_id"], category=g["category"], source=g.get("source"),
                          start=g["start"], end=g["end"], confidence=g["confidence"],
                          severity_score=g.get("severity_score"), action=g.get("action"), status=g.get("status"),
                          detail={k: v for k, v in g.items() if isinstance(v, (str, int, float, bool, type(None)))}))
        s.commit()


def list_movies() -> list[Movie]:
    with session() as s:
        return list(s.scalars(select(Movie).order_by(Movie.created_at.desc())))


def get_decisions(movie_id: str | None = None, limit: int = 500) -> list[Decision]:
    with session() as s:
        q = select(Decision).order_by(Decision.timestamp.desc()).limit(limit)
        if movie_id:
            q = q.where(Decision.movie_id == movie_id)
        return list(s.scalars(q))


def add_certificate(**kw) -> Certificate:
    with session() as s:
        c = Certificate(**kw)
        s.add(c)
        s.commit()
        return c


def get_certificate(cert_id: str) -> Certificate | None:
    with session() as s:
        return s.get(Certificate, cert_id)
