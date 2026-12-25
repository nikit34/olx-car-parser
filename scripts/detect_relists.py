"""Batch re-listing detection: scan deactivated listings and persist matches.

Reads the production listings table, builds the segment DoM context the
matcher uses for its dynamic search window, scans every
``deactivation_reason='sold'`` row for a later listing of the same
physical car, and stores the best candidate in ``relist_events``.

Idempotent — re-runs upsert into the (original_olx_id, relist_olx_id)
unique constraint, so re-running after a threshold tweak refreshes
scores without producing duplicates.

Run it like this:

    .venv/bin/python -m scripts.detect_relists [--threshold 0.65] [--dry-run]

Photo fingerprints take part in the choice where both ads have them. What is
stored is still a candidate; ``get_relist_events_df`` hands readers only the
pairs ``relist.is_same_car`` accepts.
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.analytics.relist import (
    DEFAULT_MATCH_THRESHOLD,
    compute_segment_dom_median,
    find_relists,
    is_same_car,
)
from src.analytics.photo_match import MIN_MATCHED_PHOTOS, load_photo_hashes
from src.storage.database import get_session, init_db
from src.storage.repository import get_listings_df, record_relist_events


def evidence_counts(relist_df: pd.DataFrame) -> dict[str, int]:
    """How many candidates each kind of evidence settled."""
    photos = pd.to_numeric(relist_df["photo_matches"], errors="coerce")
    accepted = pd.Series([
        is_same_car(*values) for values in zip(
            relist_df["photo_matches"], relist_df["match_score"],
            relist_df["mileage_delta_km"], relist_df["original_price_eur"],
            relist_df["relist_price_eur"])
    ], index=relist_df.index, dtype=bool)
    by_photo = photos >= MIN_MATCHED_PHOTOS
    return {
        "checked": int(photos.notna().sum()),
        "confirmed_by_photo": int(by_photo.sum()),
        "rejected_by_photo": int((photos == 0).sum()),
        "accepted_on_text": int((accepted & ~by_photo).sum()),
        "accepted": int(accepted.sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detect re-listings of sold cars and store events.",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_MATCH_THRESHOLD,
        help=f"Minimum match score (default {DEFAULT_MATCH_THRESHOLD}).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print results without writing to DB.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    log = logging.getLogger("detect_relists")

    init_db()
    session = get_session()

    log.info("Loading listings...")
    listings_df = get_listings_df(session)
    log.info("  %d listings loaded", len(listings_df))
    if listings_df.empty:
        log.warning("Empty listings table — nothing to do")
        return 0

    log.info("Building segment DoM map (for dynamic window)...")
    dom_map = compute_segment_dom_median(listings_df)
    log.info("  %d segments with DoM data", len(dom_map))

    unique = listings_df
    if "duplicate_of" in unique.columns:
        unique = unique[unique["duplicate_of"].isna()]
    hashes = load_photo_hashes(session, unique["olx_id"].tolist())
    log.info("  %d listings with photo fingerprints", len(hashes))

    log.info("Scanning for re-listings (threshold=%.2f)...", args.threshold)
    relist_df = find_relists(
        listings_df, dom_map, threshold=args.threshold, photo_hashes=hashes,
    )

    if relist_df.empty:
        log.info("No re-listings detected at threshold %.2f", args.threshold)
        return 0

    median_pct = (
        relist_df["price_delta_pct"].dropna().median()
        if relist_df["price_delta_pct"].notna().any() else float("nan")
    )
    log.info(
        "Detected %d re-listing events: median score=%.3f, gap=%.0fd, "
        "Δprice=%+.1f%%",
        len(relist_df),
        relist_df["match_score"].median(),
        relist_df["gap_days"].median(),
        median_pct,
    )

    counts = evidence_counts(relist_df)
    log.info(
        "Photo check: %d of %d pairs had comparable galleries, "
        "%d confirmed, %d rejected",
        counts["checked"], len(relist_df),
        counts["confirmed_by_photo"], counts["rejected_by_photo"],
    )
    log.info(
        "Same car: %d pairs accepted (%d on photos, %d on text), "
        "%d candidates left out",
        counts["accepted"], counts["confirmed_by_photo"],
        counts["accepted_on_text"], len(relist_df) - counts["accepted"],
    )

    top = relist_df.nlargest(min(10, len(relist_df)), "match_score")
    log.info("Top matches:")
    for _, row in top.iterrows():
        # ``or 0`` doesn't catch NaN (bool(NaN) is True) so use explicit
        # pd.notna; otherwise we get "+nan%" in the log when the original
        # had price_eur=0 and price_delta_pct couldn't be computed.
        delta_eur = row.get("price_delta_eur")
        delta_pct = row.get("price_delta_pct")
        delta_eur_str = f"{float(delta_eur):+.0f}€" if pd.notna(delta_eur) else "n/a"
        delta_pct_str = f"{float(delta_pct):+.1f}%" if pd.notna(delta_pct) else "n/a"
        log.info(
            "  %s -> %s: score=%.2f, gap=%.0fd, Δ=%s (%s), window=%dd",
            row["original_olx_id"], row["relist_olx_id"],
            row["match_score"], row["gap_days"],
            delta_eur_str, delta_pct_str,
            row.get("window_days_used") or 0,
        )

    if args.dry_run:
        log.info("(dry-run: not writing to DB)")
        return 0

    log.info("Writing to DB...")
    inserted = record_relist_events(session, relist_df)
    log.info("  %d new events inserted (others updated in place)", inserted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
