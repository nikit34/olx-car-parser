"""SQLAlchemy models for OLX.pt car listings and price history."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, Date,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def _utcnow() -> datetime:
    """Naive UTC now (stored naive for back-compat) without triggering
    datetime.utcnow's deprecation warning on Python 3.12+."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Listing(Base):
    __tablename__ = "listings"

    id = Column(Integer, primary_key=True)
    olx_id = Column(String, unique=True, nullable=False, index=True)
    url = Column(Text, nullable=False)
    title = Column(Text)
    brand = Column(String, nullable=False, index=True)
    model = Column(String, nullable=False, index=True)
    year = Column(Integer)
    mileage_km = Column(Integer)
    engine_cc = Column(Integer)            # Cilindrada (cc)
    fuel_type = Column(String)             # Combustível: Diesel, Gasolina, Híbrido, Híbrido Plug-in, Eléctrico, GPL
    horsepower = Column(Integer)           # Potência (cv)
    transmission = Column(String)          # Tipo de Caixa: Automática, Manual
    segment = Column(String)               # Segmento: Citadino, Carrinha, SUV/TT, Sedan, Coupé, Cabrio, Pequeno Citadino, Utilitário, Monovolume
    doors = Column(String)                 # Portas: 1-3, 4-5
    seats = Column(Integer)               # Lugares
    color = Column(String)                 # Cor
    condition = Column(String)             # Condição: Usado, Novo
    drive_type = Column(String)            # Tração: Dianteira, Traseira, Integral
    origin = Column(String)                # Origem: "national" | "imported" (from OLX/SV origin param)
    co2_g_km = Column(Integer)             # Emissões CO2 g/km (SV detail; OLX has none) — ISV input
    photo_count = Column(Integer)          # Number of photos in listing
    description_length = Column(Integer)   # Length of description text

    country_code = Column(String, index=True, default="PT")
    external_id = Column(String, index=True)
    image_url = Column(Text)
    price_label = Column(String)
    zip_code = Column(String)
    body_type = Column(String)
    power_kw = Column(Integer)
    vat_label = Column(String)
    vat_reclaimable = Column(Boolean)
    is_damaged = Column(Boolean)
    extras = Column(Text)

    registration_month = Column(String)    # Mes de Registo
    city = Column(String, index=True)      # Cidade/freguesia
    district = Column(String, index=True)  # Distrito (Porto, Lisboa, Faro...)
    seller_type = Column(String)           # Particular / Profissional
    description = Column(Text)              # Listing description text
    llm_extras = Column(Text)               # JSON: LLM-extracted structured data from description
    llm_description_hash = Column(String)    # Hash of description used for LLM enrichment
    first_seen_at = Column(DateTime, default=_utcnow)
    # NB: ``last_seen_at`` is the OLX-parsed posted/refresh date (``posted_at``),
    # NOT our scrape clock — a row we re-enumerate every run keeps the seller's
    # post date here. To measure scrape freshness/coverage use ``last_scraped_at``.
    last_seen_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)
    last_scraped_at = Column(DateTime, default=_utcnow, index=True)  # wall-clock of the last scrape upsert that touched this row
    valid_until = Column(DateTime)
    is_active = Column(Boolean, default=True)
    deactivated_at = Column(DateTime)          # When listing went inactive (sold/removed)
    deactivation_reason = Column(String)       # "sold", "expired", "removed", "unknown"

    generation = Column(String)               # Car generation (e.g. "Golf VII", "E90")

    # Enrichment columns (extracted from listing description text)
    sub_model = Column(String)                 # Engine/body variant: "320d", "1.6 TDI"
    trim_level = Column(String)                # Equipment line: "AMG Line", "M Sport", "GTI"
    desc_mentions_repair = Column(Boolean)
    desc_mentions_accident = Column(Boolean)
    real_mileage_km = Column(Integer)           # Mileage from description (may differ from attribute)
    desc_mentions_num_owners = Column(Integer)
    desc_mentions_customs_cleared = Column(Boolean)
    right_hand_drive = Column(Boolean)
    mechanical_condition = Column(String)       # "excellent", "good", "fair", "poor"
    damage_severity = Column(Integer)           # LLM-inferred 0-3 severity (0=pristine, 3=salvage/parts)
    urgency = Column(String)                   # "high", "medium", "low"
    warranty = Column(Boolean)
    tuning_or_mods = Column(Text)              # JSON list
    taxi_fleet_rental = Column(Boolean)
    first_owner_selling = Column(Boolean)

    source = Column(String, default="olx")     # "olx" or "standvirtual"
    duplicate_of = Column(String)              # olx_id of the canonical listing (fuzzy dedup)

    # Seller link — populated from the listing's user-profile-link element
    # plus a one-shot fetch of the seller-profile page. Multiple listings
    # may point at the same seller_uuid; see src/models/seller.py.
    seller_uuid = Column(String, ForeignKey("sellers.uuid"), index=True)
    # Raw "trader-title" text on this listing's card (e.g. "Utilizador",
    # "Empresa"). Stored alongside the FK because it's a per-listing
    # claim — a business seller can advertise as "Utilizador" on an
    # individual ad, and the disagreement is itself a fraud signal.
    seller_displayed_as = Column(String)
    # Seller profile URL parsed at scrape time. Used by the seller-
    # backfill job to find listings whose seller_uuid has not yet been
    # resolved from the profile page (NULL == still pending the first
    # backfill pass after introducing the column).
    seller_profile_url = Column(Text)

    price_snapshots = relationship("PriceSnapshot", back_populates="listing", lazy="dynamic")


class PriceSnapshot(Base):
    __tablename__ = "price_snapshots"

    id = Column(Integer, primary_key=True)
    listing_id = Column(Integer, ForeignKey("listings.id"), nullable=False, index=True)
    price_eur = Column(Float, nullable=False)
    negotiable = Column(Boolean, default=False)
    scraped_at = Column(DateTime, nullable=False, default=_utcnow)

    listing = relationship("Listing", back_populates="price_snapshots")


class MarketStats(Base):
    __tablename__ = "market_stats"

    id = Column(Integer, primary_key=True)
    brand = Column(String, nullable=False)
    model = Column(String, nullable=False)
    year_from = Column(Integer)
    year_to = Column(Integer)
    date = Column(Date, nullable=False)
    median_price_eur = Column(Float)
    avg_price_eur = Column(Float)
    min_price_eur = Column(Float)
    max_price_eur = Column(Float)
    listing_count = Column(Integer)

    __table_args__ = (
        UniqueConstraint("brand", "model", "year_from", "year_to", "date"),
    )


class UnmatchedListing(Base):
    """Listings where car generation could not be determined."""
    __tablename__ = "unmatched_listings"

    id = Column(Integer, primary_key=True)
    olx_id = Column(String, unique=True, nullable=False, index=True)
    url = Column(Text, nullable=False)
    title = Column(Text)
    brand = Column(String, nullable=False)
    model = Column(String, nullable=False)
    year = Column(Integer)
    price_eur = Column(Float)
    mileage_km = Column(Integer)
    fuel_type = Column(String)
    city = Column(String)
    district = Column(String)
    seller_type = Column(String)
    description = Column(Text)
    reason = Column(String)              # "no_year", "no_generation_match"
    source = Column(String, default="olx")     # "olx" or "standvirtual"
    first_seen_at = Column(DateTime, default=_utcnow)
    last_seen_at = Column(DateTime, default=_utcnow)
    is_active = Column(Boolean, default=True)
