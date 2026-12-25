"""Re-listing event tracking — same physical car re-posted under a new olx_id.

Populated by ``scripts/detect_relists.py`` running the matcher in
``src.analytics.relist``. One row per detected (original, relist) pair.
The unique constraint blocks duplicate inserts on re-runs of the
detection job — re-runs update the score in place instead.

A row is a candidate, not a verdict: most best-text candidates are another
car of the same model. ``repository.get_relist_events_df`` returns only the
ones ``relist.is_same_car`` accepts, and every reader goes through it.
"""

from sqlalchemy import (
    Column, DateTime, Float, Integer, String, UniqueConstraint,
)

from src.models.listing import Base, _utcnow


class RelistEvent(Base):
    __tablename__ = "relist_events"

    id = Column(Integer, primary_key=True)
    original_olx_id = Column(String, nullable=False, index=True)
    relist_olx_id = Column(String, nullable=False, index=True)
    gap_days = Column(Float, nullable=False)
    match_score = Column(Float, nullable=False)
    original_price_eur = Column(Float)
    relist_price_eur = Column(Float)
    price_delta_eur = Column(Float)
    price_delta_pct = Column(Float)
    mileage_delta_km = Column(Integer)

    """Share of the smaller gallery whose photos the two ads have in common.

    NULL means the pair was never photo-checked — either it predates the
    fingerprint table or one side has no stored gallery — and must not be read
    as "the photos disagree". A threshold filter has to test for NULL
    separately, or it silently drops every pair from before this column.
    """
    photo_score = Column(Float)
    photo_matches = Column(Integer)
    detected_at = Column(DateTime, default=_utcnow)

    __table_args__ = (
        UniqueConstraint("original_olx_id", "relist_olx_id"),
    )
