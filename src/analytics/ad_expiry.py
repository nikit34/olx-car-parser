"""Which ads left the site because their time ran out, not because the car sold.

The scrape only sees that an ad is gone, and stores every such ending as
``sold``. An ad also goes when its paid or free run ends and the seller does
not renew it, and that car is still unsold. On 2026-12-27 a quarter of the
Portuguese endings were of this kind: on day 30 an OLX ad was 90 times more
likely to vanish than two days earlier or later, a StandVirtual one 210 times,
and the cars that vanished then asked 10% above the model while the ones that
vanished between day 16 and day 28 asked what the model said.

OLX sends the end of the run with every ad (``valid_to_time``), kept as
``valid_until`` since 2026-12-28. For older rows, and for StandVirtual, which
does not send it, the run is recognised by its length.

An ad vanished somewhere between the last scrape that saw it and the check
that found it gone. It ran out when the end of its run lies in that interval.
A long interval holds ordinary sales as well, so each run length carries the
widest one, in days, for which running out is still the likelier explanation.
On four weeks without an outage (from 2026-10-26) these limits and one-day ones
gave the same share of cars gone by day 30, 0.47 and 0.48; over the half-year
with outages these gave 0.45.

The label is put on when the listings are read. The database keeps ``sold``,
which the scrape needs to re-check an ad that comes back.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SOLD = "sold"
RAN_OUT = "ran_out"
GONE = (SOLD, RAN_OUT)

_RUNS: dict[str, tuple[tuple[int, float], ...]] = {
    "olx": ((15, 5.0), (30, 14.0), (60, 5.0), (90, 12.0)),
    "standvirtual": ((15, 14.0), (30, 14.0), (45, 2.0), (60, 3.0)),
}
_WIDEST_INTERVAL = 14.0
_SLACK_DAYS = 0.05
_INTERVAL_WHEN_UNSEEN = 0.5


def _stamp(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    return pd.to_datetime(frame[column], errors="coerce", utc=True)


def ran_out(listings: pd.DataFrame) -> pd.Series:
    """True for every ad whose run ended while nobody had taken it down."""
    out = pd.Series(False, index=listings.index)
    if listings.empty or not {"is_active", "deactivation_reason"}.issubset(listings.columns):
        return out
    source = (listings["source"].fillna("olx") if "source" in listings.columns
              else pd.Series("olx", index=listings.index))
    gone = _stamp(listings, "deactivated_at")
    seen = _stamp(listings, "last_scraped_at").fillna(
        gone - pd.Timedelta(days=_INTERVAL_WHEN_UNSEEN))
    width = (gone - seen).dt.total_seconds() / 86400
    ended = (listings["is_active"].eq(False)
             & listings["deactivation_reason"].astype(str).eq(SOLD)
             & source.isin(list(_RUNS)) & gone.notna())
    slack = pd.Timedelta(days=_SLACK_DAYS)

    def ends_inside(end: pd.Series, widest: float) -> pd.Series:
        return ended & (width <= widest) & (seen < end + slack) & (gone >= end - slack)

    known = _stamp(listings, "valid_until")
    out |= ends_inside(known, _WIDEST_INTERVAL)
    start = _stamp(listings, "first_seen_at").where(known.isna())
    for name, runs in _RUNS.items():
        here = source.eq(name)
        for days, widest in runs:
            out |= here & ends_inside(start + pd.Timedelta(days=days), widest)
    return out


def with_ran_out(listings: pd.DataFrame) -> pd.DataFrame:
    """The same listings with ``deactivation_reason`` telling the two endings apart."""
    if listings.empty or "deactivation_reason" not in listings.columns:
        return listings
    mask = ran_out(listings)
    return listings.assign(deactivation_reason=np.where(
        mask, RAN_OUT, listings["deactivation_reason"].astype(object)))


def not_sold(listings: pd.DataFrame) -> pd.Series:
    """True where the ending is known to be an ad that ran out."""
    if "deactivation_reason" not in listings.columns:
        return pd.Series(False, index=listings.index)
    return listings["deactivation_reason"].astype(object).eq(RAN_OUT)
