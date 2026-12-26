"""
Time-Aware Bradley-Terry export for the static site.

Runs one rating engine per discipline track and writes the small JSON files
the pages in ../docs/ load on demand (listed under "Export helpers" below).

Race-importance K-scaling (replaces the old tau-based points weighting):

  After openskill computes the raw BT update, we intercept the (mu, sigma)
  deltas and re-scale them by a per-race importance factor K = points / K_ANCHOR:

    Δμ_i        ← K        · Ω_i · (S_i − P_i)   [full K on skill update]
    Δσ²_i       ← sqrt(K)  · Ω_i · σ²_i · γ_i    [dampened K on uncertainty]

  K = 1 at the anchor race (a Vuelta/Giro stage, 80 pts), so the bulk of
  World-Tour racing is unchanged.  Monuments / GC wins push K > 1; minor
  tour stages push K < 1.  sqrt(K) on σ reflects that big races are higher-
  quality evidence, but with less aggressive compounding than full K would
  produce.  tau is now constant (no longer scaled by points).

Usage:
  uv run python model/export_for_web.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from openskill.models import BradleyTerryPart

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _write_json(obj, path, indent=False):
    """Write obj to path as JSON. Uses orjson if available (~10× faster)."""
    if _orjson is not None:
        # OPT_NON_STR_KEYS matches stdlib behaviour: None/int keys become strings.
        opt = _orjson.OPT_NON_STR_KEYS
        if indent:
            opt |= _orjson.OPT_INDENT_2
        with open(path, "wb") as f:
            f.write(_orjson.dumps(obj, option=opt))
    else:
        with open(path, "w") as f:
            if indent:
                json.dump(obj, f, indent=2)
            else:
                json.dump(obj, f, separators=(",", ":"))


# ════════════════════════════════════════════════════════════════════════════
# Engine constants — match the notebook exactly
# ════════════════════════════════════════════════════════════════════════════
MU_INIT      = 25.0
SIGMA_INIT   = 25.0 / 3.0
BETA         = 25.0 / 6.0
KAPPA        = 1e-4
TAU_BASE     = 25.0 / 1875.0  # anchored at K_ANCHOR (80 pts): matches old effective
                               # tau for a Vuelta/Giro stage (was 25/300 × 80/500)
WINDOW_SIZE  = 16
TAU_PER_DAY  = 0.02

# Race-importance scaling anchor.  A race worth exactly K_ANCHOR points gets
# K = 1 (pure BT, no scaling).  Races above/below scale proportionally.
# 80 pts ≈ a Vuelta / Giro stage — the neutral reference point.
K_ANCHOR = 80.0

DISPLAY_BASE  = 1500
DISPLAY_SCALE = 60

# A rider only counts toward the "#1 club" (the reign bar / club plot) while
# active. If they haven't raced in this track for more than ACTIVE_DAYS_FOR_NO1
# days as of a given snapshot, they are NOT eligible to be #1 at that snapshot —
# a retired-at-his-prime rider stops accruing reign time the moment he goes
# stale, and only re-qualifies once he races again and is back on top. This is
# independent of the sigma inactivity-decay (which only affects the safe metric).
# The top-10 rankings use the same rule.
ACTIVE_DAYS_FOR_NO1 = 365

# The composite ("cumulative") z-score is only meaningful once each track's
# field is mature enough to give a stable mean/std. We therefore suppress the
# composite output for the first COMPOSITE_WARMUP_DAYS of the dataset (state is
# still accumulated during this window — we just don't emit snapshots yet).
COMPOSITE_WARMUP_DAYS = 365


# ════════════════════════════════════════════════════════════════════════════
# Engine — verbatim port of the notebook's BTEngine
# ════════════════════════════════════════════════════════════════════════════
class BTEngine:
    def __init__(self, mu_init=MU_INIT, sigma_init=SIGMA_INIT,
                 beta=BETA, kappa=KAPPA, tau_base=TAU_BASE,
                 window_size=WINDOW_SIZE, tau_per_day=TAU_PER_DAY,
                 k_anchor=K_ANCHOR):
        self.model = BradleyTerryPart(
            mu=mu_init, sigma=sigma_init,
            beta=beta, kappa=kappa, tau=tau_base,
            window_size=window_size, limit_sigma=False,
        )
        self.mu_init    = mu_init
        self.sigma_init = sigma_init
        self.tau_base   = tau_base
        self.tau_per_day = tau_per_day
        self.k_anchor   = k_anchor
        self.ratings     = {}
        self.race_counts = {}
        self.last_race_date = {}
        self.history = []

    def _register(self, rider):
        if rider not in self.ratings:
            self.ratings[rider] = self.model.rating(name=rider)
            self.race_counts[rider] = 0

    def _apply_time_decay(self, rider, race_date):
        if rider in self.last_race_date:
            days = max((race_date - self.last_race_date[rider]).days, 0)
            if days > 0:
                r = self.ratings[rider]
                new_sigma_sq = r.sigma ** 2 + (self.tau_per_day ** 2) * days
                self.ratings[rider] = self.model.rating(
                    mu=r.mu, sigma=float(np.sqrt(new_sigma_sq)), name=rider,
                )

    def _race_k(self, points):
        """Race-importance factor K = points / K_ANCHOR.

        K = 1 for the anchor race (80 pts, a Vuelta/Giro stage).
        K > 1 for monuments, Grand Tour GC wins, Worlds, Olympics.
        K < 1 for minor tour stages and smaller races.

        Applied as:
          Δμ  scaled by K          (full importance on skill update)
          Δσ² scaled by sqrt(K)    (dampened — big races are better evidence
                                    but we don't want aggressive σ collapse)
        tau is constant — no longer mixed with race importance.
        """
        return float(max(points, 1)) / self.k_anchor

    def process_race(self, race):
        results   = race["results"]
        points    = race.get("points", self.k_anchor)
        race_date = datetime.fromisoformat(race["date"])

        for _, rider in results:
            self._register(rider)
            self._apply_time_decay(rider, race_date)

        riders = [r[1] for r in results]
        ranks  = [r[0] for r in results]
        teams  = [[self.ratings[r]] for r in riders]

        # BT requires at least 2 riders — skip degenerate races silently
        if len(teams) < 2:
            return {}

        # tau is now constant — importance is handled by K, not tau
        new_teams = self.model.rate(teams, ranks=ranks, tau=self.tau_base)

        k      = self._race_k(points)
        sqrt_k = float(np.sqrt(k))

        deltas = {}
        for rider, new_team in zip(riders, new_teams):
            old = self.ratings[rider]
            new = new_team[0]

            # Raw openskill deltas
            d_mu   = new.mu - old.mu
            d_sig2 = new.sigma ** 2 - old.sigma ** 2   # always <= 0 (shrink)

            # Apply K-scaling:
            #   μ  moves by full K  — race importance directly scales skill transfer
            #   σ² shrinks by √K   — big races are better evidence, but damped
            scaled_mu   = old.mu + k * d_mu
            scaled_sig2 = old.sigma ** 2 + sqrt_k * d_sig2

            # Guard against numerical underflow (kappa is the model's sigma floor)
            scaled_sigma = float(np.sqrt(max(scaled_sig2, self.model.kappa)))

            self.ratings[rider] = self.model.rating(
                mu=scaled_mu, sigma=scaled_sigma, name=rider,
            )
            deltas[rider] = round(k * d_mu, 4)   # log the K-scaled delta
            self.race_counts[rider] += 1
            self.last_race_date[rider] = race_date

        self.history.append({
            "race_id":   race.get("id"),
            "race_name": race["name"],
            "date":      race["date"],
            "category":  race.get("category"),
            "type":      race.get("type"),
            "points":    points,
            "n_riders":  len(results),
            "race_tau":  self.tau_base,   # constant now; kept for schema compat
            "k":         round(k, 4),
            "deltas":    deltas,
            "race_idx":  race.get("idx"),
            "ranks":     {rider: rank for rank, rider in reversed(results)},
            # Only the riders who raced: a full copy of every rating at every
            # race is what used to exhaust memory. Anyone else is unchanged.
            "ratings":   {r: (self.ratings[r].mu, self.ratings[r].sigma)
                          for r in deltas},
        })
        return deltas

    def display_score_from_pair(self, mu, sigma, z=0.0):
        return DISPLAY_BASE + DISPLAY_SCALE * ((mu - z * sigma) - self.mu_init)

    def apply_inactivity_decay(self, reference_date, cap_at_init=True,
                               years_to_cap=3.0):
        """Catch-up sigma inflation for inactive riders.

        The engine only applies time-decay lazily, when a rider *next* races.
        Riders who stopped racing therefore keep a sigma frozen at their last
        race, giving them an artificially high safe-Elo (mu - z*sigma) forever.

        This walks every rider's last-known rating forward from their last race
        in THIS track to `reference_date`, growing sigma LINEARLY toward the
        sigma_init cap. We use a dedicated linear rate rather than the engine's
        between-race tau_per_day, because that rate (tuned for active riders) is
        far too slow — with the quadratic sigma**2 += tau**2*days rule it would
        take centuries to materially inflate a retired rider.

        `years_to_cap` sets how long of inactivity drives a typical active rider
        (sigma ~= a few units) essentially all the way to the cap. mu is left
        unchanged (no new information).

        Mutates self.ratings in place, then appends a synthetic snapshot to
        self.history so that all exports (top_history, timeseries, hall_of_fame)
        see the decayed ratings as the current/final state.
        """
        rate_per_day = self.sigma_init / (years_to_cap * 365.0)
        for rider, last_date in self.last_race_date.items():
            days = max((reference_date - last_date).days, 0)
            if days == 0:
                continue
            r = self.ratings[rider]
            new_sigma = r.sigma + rate_per_day * days
            if cap_at_init:
                new_sigma = min(new_sigma, self.sigma_init)
            self.ratings[rider] = self.model.rating(
                mu=r.mu, sigma=float(new_sigma), name=rider,
            )

        # Append a synthetic snapshot so exports see the decayed ratings.
        # deltas is empty (no race happened); race counts are unchanged so
        # min_races filtering continues to work correctly.
        self.history.append({
            "race_id":          None,
            "race_name":        "Current standings (inactivity decay applied)",
            "date":             reference_date.strftime("%Y-%m-%d"),
            "category":         None,
            "type":             None,
            "points":           None,
            "n_riders":         0,
            "race_tau":         None,
            "k":                None,
            "deltas":           {},
            "ratings":          {r: (rt.mu, rt.sigma) for r, rt in self.ratings.items()},
            "is_decay_snapshot": True,
        })


# ════════════════════════════════════════════════════════════════════════════
# Multi-track — verbatim port
# ════════════════════════════════════════════════════════════════════════════
BT_TRACKS = {
    "sprint":     lambda r: r["type"] in ["sprint"],
    # Team time trials say little about an individual rider, so they only count
    # toward the "ALL" rating.
    "TT":         lambda r: r["type"] == "TT" and not r.get("is_ttt"),
    "cobbles":    lambda r: r["type"] == "cobbles",
    "punch":      lambda r: r["type"] in ["punch", "mountain"] and r["category"] == "classic",
    "mountain":   lambda r: r["type"] == "mountain",
    "GC":         lambda r: r["category"] == "GC",
    "stage_race": lambda r: r["category"] in ["stage", "GC"] and r["type"] != "TT",
    "classics":   lambda r: r["category"] == "classic",
}

# ── Composite ("Cumulative") track ──────────────────────────────────────────
# The 8 BT tracks overlap (e.g. `classics` ⊃ `punch`, `stage_race` ⊃ `GC`).
# To build a single cross-discipline score we keep only the disjoint *type*
# tracks the user asked for and drop the category aggregates that would
# double-count.  GC is up-weighted: holding form across a 3-week tour is a
# stronger signal of all-round quality than picking up isolated stage wins.
COMPOSITE_TRACKS  = ["cobbles", "punch", "mountain", "sprint", "GC", "TT"]
COMPOSITE_WEIGHTS = {
    "cobbles": 1.0, "punch": 1.0, "mountain": 1.0, "sprint": 1.0,
    "GC": 1.0, "TT": 1.0,
}


class BTEngineMultiTrack:
    def __init__(self, **kwargs):
        self.tracks = list(BT_TRACKS.keys())
        self.engines = {t: BTEngine(**kwargs) for t in self.tracks}

    def process_race(self, race):
        for track, condition in BT_TRACKS.items():
            if condition(race):
                self.engines[track].process_race(race)

    def apply_inactivity_decay(self, cap_at_init=True, years_to_cap=3.0):
        """Apply catch-up sigma inflation to every track's final ratings.

        IMPORTANT: each track uses its OWN latest race as the reference "now",
        i.e. the most recent race of that track type — NOT the latest race
        across all tracks. A rider's sprint sigma is inflated relative to the
        last sprint in the dataset; their mountain sigma relative to the last
        mountain race; and so on. A climber who quit sprinting in 2019 but still
        climbs in 2024 thus has an inflated sprint sigma and a fresh mountain one.
        """
        for track, eng in self.engines.items():
            if not eng.last_race_date:
                continue
            reference_date = max(eng.last_race_date.values())
            eng.apply_inactivity_decay(reference_date, cap_at_init=cap_at_init,
                                       years_to_cap=years_to_cap)


# ════════════════════════════════════════════════════════════════════════════
# Composite trajectory — cross-discipline z-score over time
# ════════════════════════════════════════════════════════════════════════════
def compute_composite_history_both(engine_mt, tracks=COMPOSITE_TRACKS,
                                    weights=COMPOSITE_WEIGHTS, min_races=2,
                                    warmup_days=COMPOSITE_WARMUP_DAYS):
    """Vectorised: compute both z=0 (norm) and z=2 (safe) composite histories
    in a single pass over the unified timeline.

    Returns (hist_norm, hist_safe) — same format as two calls to the old
    compute_composite_history() but ~100× faster:
      * per-rider × per-track Python loops replaced by T×N numpy operations
      * both z values computed simultaneously, halving the pass count

    Recipe at every global snapshot:
      - effective skill  eff_norm = mu,  eff_safe = mu - 2σ
      - z-score against that track's current field of qualifiers
      - weight by (1/σ) × track_weight (GC up-weighted)
      - weighted average across the tracks the rider qualifies in
    """
    # ── Pre-index all riders that ever appear across composite tracks ─────────
    all_riders = sorted({r for t in tracks for r in engine_mt.engines[t].ratings})
    rider_idx  = {r: i for i, r in enumerate(all_riders)}
    N          = len(all_riders)
    T          = len(tracks)
    track_idx  = {t: i for i, t in enumerate(tracks)}
    w_arr      = np.array([weights.get(t, 1.0) for t in tracks])  # [T]

    # State arrays — updated incrementally as events are processed.
    mu_mat    = np.full((T, N), np.nan)     # [T, N]
    sigma_mat = np.full((T, N), np.nan)     # [T, N]
    count_mat = np.zeros((T, N), np.int32)  # [T, N]

    # ── Build & sort unified event list ──────────────────────────────────────
    events = []
    for t in tracks:
        for snap_i, snap in enumerate(engine_mt.engines[t].history):
            events.append((snap["date"], t, snap_i))
    events.sort(key=lambda e: e[0])

    # Composite warm-up: accumulate state from the first event, but don't emit
    # snapshots until `warmup_days` after the dataset starts, so the z-score
    # field is mature. Decay snapshots (end of timeline) always pass this gate.
    warmup_cutoff = None
    if events and warmup_days:
        first_date = datetime.fromisoformat(events[0][0])
        warmup_cutoff = first_date + timedelta(days=warmup_days)

    hist_norm, hist_safe = [], []

    for global_idx, (date, track, snap_i) in enumerate(events):
        ti   = track_idx[track]
        snap = engine_mt.engines[track].history[snap_i]

        # ── Incremental update: only touched rows change ──────────────────────
        for rider in snap["deltas"]:
            count_mat[ti, rider_idx[rider]] += 1

        if snap.get("is_decay_snapshot"):
            # Decay inflates sigma for every rider in this track.
            for rider, (mu, sg) in snap["ratings"].items():
                ri = rider_idx[rider]
                mu_mat[ti, ri]    = mu
                sigma_mat[ti, ri] = sg
        else:
            # Only riders who actually raced have new ratings.
            for rider in snap["deltas"]:
                mu, sg = snap["ratings"][rider]
                ri = rider_idx[rider]
                mu_mat[ti, ri]    = mu
                sigma_mat[ti, ri] = sg

        # ── Qualifying mask [T, N] ────────────────────────────────────────────
        qual = (count_mat >= min_races) & ~np.isnan(sigma_mat) & (sigma_mat > 0)

        # ── Effective ratings [T, N] ──────────────────────────────────────────
        eff_n = mu_mat                    # z=0
        eff_s = mu_mat - 2.0 * sigma_mat  # z=2

        # ── Per-track mean/std (population) over qualifying riders ────────────
        cnt_t   = qual.sum(axis=1).astype(float)           # [T]
        enough  = cnt_t >= 2                                # [T] bool
        c_safe  = np.where(enough, cnt_t, 1.0)             # avoid /0

        sum_n   = np.where(qual, eff_n, 0.0).sum(axis=1)   # [T]
        sum_s   = np.where(qual, eff_s, 0.0).sum(axis=1)
        mean_n  = np.where(enough, sum_n / c_safe, np.nan)  # [T]
        mean_s  = np.where(enough, sum_s / c_safe, np.nan)

        d_n = np.where(qual, eff_n - mean_n[:, None], 0.0)  # [T, N]
        d_s = np.where(qual, eff_s - mean_s[:, None], 0.0)
        std_n = np.where(enough, np.sqrt((d_n**2).sum(axis=1) / c_safe), np.nan)
        std_s = np.where(enough, np.sqrt((d_s**2).sum(axis=1) / c_safe), np.nan)

        # ── Valid [T, N]: qualifies AND track std > 0 ─────────────────────────
        v_n = qual & (std_n[:, None] > 0) & ~np.isnan(std_n[:, None])
        v_s = qual & (std_s[:, None] > 0) & ~np.isnan(std_s[:, None])

        # ── Weights and z-scores [T, N] ───────────────────────────────────────
        w_n = np.where(v_n, (1.0 / sigma_mat) * w_arr[:, None], 0.0)
        w_s = np.where(v_s, (1.0 / sigma_mat) * w_arr[:, None], 0.0)
        z_n = np.where(v_n, (eff_n - mean_n[:, None]) / std_n[:, None], 0.0)
        z_s = np.where(v_s, (eff_s - mean_s[:, None]) / std_s[:, None], 0.0)

        # ── Weighted composite per rider [N] ──────────────────────────────────
        ws_n = (w_n * z_n).sum(axis=0)
        wt_n = w_n.sum(axis=0)
        ws_s = (w_s * z_s).sum(axis=0)
        wt_s = w_s.sum(axis=0)

        ok_n = (v_n.sum(axis=0) > 0) & (wt_n > 0)  # [N] bool
        ok_s = (v_s.sum(axis=0) > 0) & (wt_s > 0)

        # qual_races = sum of race counts across valid tracks per rider
        qr_n = (count_mat * v_n).sum(axis=0)  # [N]
        qr_s = (count_mat * v_s).sum(axis=0)

        # ── Build output dicts (only qualifying riders) ───────────────────────
        idx_n = ok_n.nonzero()[0]
        idx_s = ok_s.nonzero()[0]

        cv_n = (ws_n / np.where(wt_n > 0, wt_n, 1.0))[idx_n]
        cv_s = (ws_s / np.where(wt_s > 0, wt_s, 1.0))[idx_s]

        comp_n  = {all_riders[i]: float(v) for i, v in zip(idx_n.tolist(), cv_n.tolist())}
        comp_s  = {all_riders[i]: float(v) for i, v in zip(idx_s.tolist(), cv_s.tolist())}
        qrace_n = {all_riders[i]: int(qr_n[i]) for i in idx_n.tolist()}
        qrace_s = {all_riders[i]: int(qr_s[i]) for i in idx_s.tolist()}

        raced_here = set(snap["deltas"].keys())
        is_decay   = snap.get("is_decay_snapshot", False)

        # Suppress output during the warm-up window (state already updated above).
        # Decay snapshots sit at the end of the timeline and always pass.
        if (warmup_cutoff is not None and not is_decay
                and datetime.fromisoformat(date) < warmup_cutoff):
            continue

        hist_norm.append({
            "idx": global_idx, "date": date,
            "race_name": snap["race_name"], "track": track,
            "raced": raced_here, "qual_races": qrace_n,
            "composites": comp_n, "is_decay_snapshot": is_decay,
        })
        hist_safe.append({
            "idx": global_idx, "date": date,
            "race_name": snap["race_name"], "track": track,
            "raced": raced_here, "qual_races": qrace_s,
            "composites": comp_s, "is_decay_snapshot": is_decay,
        })

    return hist_norm, hist_safe


# ════════════════════════════════════════════════════════════════════════════
# Data loading
# ════════════════════════════════════════════════════════════════════════════
RIDER_NAMES = Path(__file__).with_name("rider_names.json")


def apply_rider_names(races, names):
    """Give every rider one name, and riders who share a name one each.

    `names` comes from scripts/rider_names.py. Results are looked up by race
    first, then by season, then by spelling. A result set to null there belongs
    to nobody we know and is left out. Returns the names that were guessed from
    the closest season, because the file does not cover the race yet.
    """
    renamed, by_year, by_result = names["renamed"], names["by_year"], names["by_result"]
    guessed = set()
    for race in races:
        year = int(race["date"][:4])
        rows = by_result.get(f"{race['date']} {race['id']}", {})
        out  = []
        for rank, name in race["results"]:
            if name in by_year:
                seasons = by_year[name]
                if str(rank) in rows:
                    name = rows[str(rank)]
                elif seasons:
                    near = {r: min(abs(year - y) for y in ys) for r, ys in seasons.items()}
                    best = min(near, key=near.get)
                    if near[best]:
                        guessed.add((name, year, best))
                    name = best
            else:
                name = renamed.get(name, name)
            if name is not None:
                out.append([rank, name])
        race["results"] = out
    return sorted(guessed)


def load_all_races(data_dir: Path) -> list[dict]:
    races = []
    for f in sorted(data_dir.glob("*.json")):
        with open(f, encoding="utf-8") as fh:
            data = json.load(fh)
        races.extend(data.get("races", []))
    races = [r for r in races if r.get("date") and r.get("results")]
    races.sort(key=lambda r: r["date"])
    if RIDER_NAMES.exists():
        apply_rider_names(races, json.loads(RIDER_NAMES.read_text(encoding="utf-8")))
    fill_missing_points(races)
    for i, race in enumerate(races):
        race["idx"] = i
    return races


def fill_missing_points(races):
    """Give races without winner points an estimate, in place.

    PCS shows no points for a winner who was later disqualified (every Tour GC
    from 1999 to 2006, for example). The race still happened, so the whole
    field must not lose it. Use the same race's points in the nearest year,
    else the median for that kind of race.
    """
    def kind(r):
        return r["category"], bool(r.get("is_ttt"))

    def series(r):
        base = re.sub(r"\s+(Stage \d+|Prologue|GC)\b.*$", "", r["name"])
        return (base, *kind(r))

    by_series, by_kind = {}, {}
    for r in races:
        if r.get("points") is not None:
            by_series.setdefault(series(r), []).append((int(r["date"][:4]), r["points"]))
            by_kind.setdefault(kind(r), []).append(r["points"])

    for r in races:
        if r.get("points") is None:
            year  = int(r["date"][:4])
            known = by_series.get(series(r))
            if known:
                r["points"] = min(known, key=lambda k: abs(k[0] - year))[1]
            else:
                r["points"] = float(np.median(by_kind.get(kind(r), [K_ANCHOR])))
            r["points_estimated"] = True


# ════════════════════════════════════════════════════════════════════════════
# Sprint-relabel diagnostic
# ════════════════════════════════════════════════════════════════════════════
RELABEL_TRACKS = ["sprint", "punch", "mountain"]


def suggest_sprint_relabels(races, final_ratings, *,
                            top_k=20, min_races=2, margin=1.0, z_safe=2.0):
    """For each race currently typed 'sprint', look at the top finishers and
    decide whether their sprint / punch / mountain safe-Elos suggest the race
    was actually a punch or mountain race that lost its PCS profile metadata.

    Scoring per race:
      - take top_k finishers
      - for each, compute safe-Elo (mu - z_safe*sigma) in {sprint, punch, mountain}
        using `final_ratings`: {track: ({rider: (mu, sigma)}, race_counts)}
      - z-score each rider's safe-Elo *within that track's final field*
        (riders qualified with >= min_races in that track)
      - weight rider by 1/rank, sum z-scores per discipline
      - propose relabel to argmax discipline if (winner_score - sprint_score) >= margin

    Returns the proposals, biggest gap first. Does NOT modify `races`.
    """
    tracks = RELABEL_TRACKS

    # Build the per-track z-score lookup using *final* engine state.
    track_z = {}
    for t in tracks:
        ratings, race_counts = final_ratings[t]
        qualified = {
            r: (mu - z_safe * sigma)
            for r, (mu, sigma) in ratings.items()
            if race_counts.get(r, 0) >= min_races
        }
        if not qualified:
            track_z[t] = {}
            continue
        vals = np.array(list(qualified.values()), dtype=float)
        mean, std = float(vals.mean()), float(vals.std())
        if std == 0.0:
            track_z[t] = {r: 0.0 for r in qualified}
        else:
            track_z[t] = {r: (v - mean) / std for r, v in qualified.items()}

    suggestions = []
    for race in races:
        if race.get("type") != "sprint":
            continue

        results = race.get("results", [])
        # `results` is a list of [rank, rider]; take top_k by rank
        top = sorted(results, key=lambda x: x[0])[:top_k]
        if len(top) < 3:
            continue

        scores = {t: 0.0 for t in tracks}
        contributing = {t: 0 for t in tracks}
        for rank, rider in top:
            w = 1.0 / float(rank)
            for t in tracks:
                if rider in track_z[t]:
                    scores[t] += w * track_z[t][rider]
                    contributing[t] += 1

        # Skip races where almost no top rider qualifies anywhere — too noisy.
        if max(contributing.values()) < 3:
            continue

        winner_disc = max(scores, key=scores.get)
        if winner_disc == "sprint":
            continue
        if (scores[winner_disc] - scores["sprint"]) < margin:
            continue

        top3 = [rider for _, rider in top[:3]]
        suggestions.append({
            "date":        race["date"],
            "name":        race.get("name", "?"),
            "current":     "sprint",
            "suggested":   winner_disc,
            "top3":        top3,
            "scores":      scores,
            "gap":         scores[winner_disc] - scores["sprint"],
        })

    suggestions.sort(key=lambda s: -s["gap"])

    return suggestions


# ════════════════════════════════════════════════════════════════════════════
# Export helpers
#
# Everything the site needs is written as many small files under <out-dir>/v2/
# so a page only downloads what it shows:
#
#   home.json          stats, model params, current top 10 of every track
#   riders.json        search index: one row per rider (row number = rider id)
#   races.json         one row per rated race (row number = race id)
#   top/<track>.json   weekly top 10, for the rankings time slider
#   hof/<track>.json   #1 reigns and all-time peaks
#   riders/<n>.json    full rating history of RIDERS_PER_SHARD riders
#
# Ratings are stored in display points: e = 1500 + 60·(mu − mu0), s = 60·sigma.
# The cautious ("safe") rating is always e − 2·s.
# ════════════════════════════════════════════════════════════════════════════
RIDERS_PER_SHARD = 32
EPOCH = date(1900, 1, 1)


def elo(mu, sigma, z=0.0):
    return DISPLAY_BASE + DISPLAY_SCALE * ((mu - z * sigma) - MU_INIT)


def _day(iso):
    return (date.fromisoformat(iso) - EPOCH).days


def _points(mu, sigma):
    """(rating, uncertainty) as whole display points."""
    return int(round(elo(mu, sigma))), int(round(DISPLAY_SCALE * sigma))


def build_series(eng, with_races=False):
    """{rider: {"d": days, "e": ratings, "s": uncertainties, ...}} for one track.

    "x": 1 marks a series whose last point is the synthetic inactivity-decay
    point rather than a real race. With `with_races`, "r" holds race ids and
    "p" finishing positions, aligned with the real race points.
    """
    series = {}
    for snap in eng.history:
        day = _day(snap["date"])
        decay = snap.get("is_decay_snapshot")
        for rider, (mu, sg) in snap["ratings"].items():
            e, s = _points(mu, sg)
            rec = series.get(rider)
            if rec is None:
                rec = series[rider] = {"d": [], "e": [], "s": []}
                if with_races:
                    rec["r"], rec["p"] = [], []
            if decay:
                if rec["d"] and rec["d"][-1] == day:
                    continue
                rec["x"] = 1
            rec["d"].append(day)
            rec["e"].append(e)
            rec["s"].append(s)
            if with_races and not decay:
                rec["r"].append(snap["race_idx"])
                rec["p"].append(snap["ranks"][rider])
    return series


def merge_reigns(leader_seq):
    """[(iso date, rider or None)] in order → merged spells at #1.

    A spell lasts until the next rider takes over.
    """
    reigns = []
    for day, name in leader_seq:
        if name is None:
            continue
        if reigns and reigns[-1]["name"] == name:
            reigns[-1]["end"] = day
        else:
            if reigns:
                reigns[-1]["end"] = day
            reigns.append({"name": name, "start": day, "end": day})
    for r in reigns:
        r["days"] = max(_day(r["end"]) - _day(r["start"]), 0)
    return reigns


def rank_history(eng, min_races, top_n=10, peak_n=25):
    """Walk one track's history once and return (weekly tops, hall of fame).

    Only riders who raced in this track within ACTIVE_DAYS_FOR_NO1 days of a
    snapshot can appear in its top 10 or hold #1: mu never decays, so without
    this rule riders who retired decades ago stay in the "current" ranking.
    All-time peaks are not activity-gated.
    """
    names = list(eng.ratings)
    index = {r: i for i, r in enumerate(names)}
    n     = len(names)
    mu    = np.zeros(n)
    sig   = np.zeros(n)
    count = np.zeros(n, dtype=np.int64)
    last  = np.full(n, -10**9, dtype=np.int64)

    tops, leaders = [], {"normal": [], "safe": []}
    peaks = {"normal": {}, "safe": {}}

    def best(values, eligible, k):
        idx = np.flatnonzero(eligible)
        k = min(k, len(idx))
        if k == 0:
            return []
        part = idx[np.argpartition(-values[idx], k - 1)[:k]]
        return part[np.argsort(-values[part], kind="stable")].tolist()

    for i, snap in enumerate(eng.history):
        day   = _day(snap["date"])
        decay = snap.get("is_decay_snapshot")
        for rider, (m, s) in snap["ratings"].items():
            j = index[rider]
            mu[j], sig[j] = m, s
            if decay:
                continue
            count[j] += 1
            last[j] = day
            if count[j] >= min_races:
                for metric, val in (("normal", m), ("safe", m - 2 * s)):
                    p = peaks[metric].get(rider)
                    if p is None or val > p[0]:
                        peaks[metric][rider] = (val, m, s, snap["date"], int(count[j]))

        eligible = (count >= min_races) & (day - last <= ACTIVE_DAYS_FOR_NO1)
        safe     = mu - 2 * sig
        for metric, values in (("normal", mu), ("safe", safe)):
            lead = best(values, eligible, 1)
            leaders[metric].append((snap["date"], names[lead[0]] if lead else None))

        # One ranking per race week is plenty for the slider: emit the last
        # snapshot of each Monday-to-Sunday week, and always the final one.
        nxt = eng.history[i + 1] if i + 1 < len(eng.history) else None
        if nxt is not None and _day(nxt["date"]) // 7 == day // 7:
            continue

        def rows(values):
            out = []
            for j in best(values, eligible, top_n):
                e, s = _points(mu[j], sig[j])
                out.append((names[j], e, s, int(count[j])))
            return out

        race_name = snap["race_name"]
        if decay and i > 0:
            race_name = eng.history[i - 1]["race_name"]
        tops.append({"date": snap["date"], "race": race_name,
                     "top": rows(mu), "safe": rows(safe)})

    hof = {}
    for metric in ("normal", "safe"):
        ranked = sorted(peaks[metric].items(), key=lambda kv: -kv[1][0])[:peak_n]
        hof[metric] = {
            "reigns": merge_reigns(leaders[metric]),
            "goat": [{"name": r, "e": _points(m, s)[0], "s": _points(m, s)[1],
                      "date": d, "races": c}
                     for r, (_, m, s, d, c) in ranked],
        }
    return tops, hof


# ════════════════════════════════════════════════════════════════════════════
# Per-track worker jobs — every track is independent, so they run in parallel
# ════════════════════════════════════════════════════════════════════════════
_RACES = None


def _init_worker(data_dir):
    global _RACES
    _RACES = load_all_races(Path(data_dir))


def _run_track(track, relabels):
    """Run one track ("ALL" or a BT_TRACKS key) over the worker's races."""
    eng = BTEngine()
    for race in _RACES:
        new_type = relabels.get((race["date"], race["name"]))
        if new_type and race["type"] != new_type:
            race = {**race, "type": new_type}
        if track == "ALL" or BT_TRACKS[track](race):
            eng.process_race(race)
    return eng


def job_ratings(track, relabels):
    """Final ratings only — all the relabel detector needs."""
    eng = _run_track(track, relabels)
    return ({r: (rt.mu, rt.sigma) for r, rt in eng.ratings.items()},
            eng.race_counts)


def job_export(track, relabels, min_races, years_to_cap):
    """Full run of one track, reduced to what the exports need."""
    eng = _run_track(track, relabels)
    final = ({r: (rt.mu, rt.sigma) for r, rt in eng.ratings.items()},
             dict(eng.race_counts))
    if years_to_cap > 0 and eng.last_race_date:
        # Reference date = this track's own latest race.
        eng.apply_inactivity_decay(max(eng.last_race_date.values()),
                                   years_to_cap=years_to_cap)
    tops, hof = rank_history(eng, min_races)
    return {"track": track, "final": final, "tops": tops, "hof": hof,
            "series": build_series(eng, with_races=(track == "ALL")),
            "counts": dict(eng.race_counts)}


# ════════════════════════════════════════════════════════════════════════════
# File writers
# ════════════════════════════════════════════════════════════════════════════
def _spark(rec, days=730, points=30):
    """Recent rating trend, thinned to at most `points` values."""
    end = rec["d"][-1]
    vals = [e for d, e in zip(rec["d"], rec["e"]) if end - d <= days]
    if len(vals) > points:
        pick = np.linspace(0, len(vals) - 1, points).round().astype(int)
        vals = [vals[i] for i in pick]
    return vals


def write_site_data(races, results, out_dir, min_races):
    v2 = out_dir / "v2"
    for sub in ("top", "hof", "riders"):
        (v2 / sub).mkdir(parents=True, exist_ok=True)

    tracks   = ["ALL"] + list(BT_TRACKS)
    all_res  = results["ALL"]
    counts   = all_res["counts"]
    riders   = sorted(r for r, n in counts.items() if n >= min_races)
    rider_id = {r: i for i, r in enumerate(riders)}
    first_year = lambda rec: (EPOCH + timedelta(days=rec["d"][0])).year

    # ── search index ─────────────────────────────────────────────────────────
    rows = []
    for r in riders:
        rec = all_res["series"][r]
        n = len(rec["r"])
        rows.append([r, first_year(rec),
                     (EPOCH + timedelta(days=rec["d"][n - 1])).year,
                     n, max(rec["e"][:n])])
    _write_json(rows, v2 / "riders.json")

    _write_json([[r["date"], r["name"], r["type"], r["category"],
                  # 0 = field size unknown: only the first finishers are listed.
                  0 if r.get("partial") and len(r["results"]) <= 10 else len(r["results"])]
                 for r in races], v2 / "races.json")

    # ── rider histories, RIDERS_PER_SHARD riders per file ────────────────────
    n_shards = 0
    for start in range(0, len(riders), RIDERS_PER_SHARD):
        shard = {}
        for r in riders[start:start + RIDERS_PER_SHARD]:
            shard[rider_id[r]] = {
                t: _delta(results[t]["series"][r])
                for t in tracks if r in results[t]["series"]}
        _write_json(shard, v2 / "riders" / f"{start // RIDERS_PER_SHARD}.json")
        n_shards += 1
    # Remove shards left over from an earlier, larger export.
    for old in (v2 / "riders").glob("*.json"):
        if old.stem.isdigit() and int(old.stem) >= n_shards:
            old.unlink()

    # ── weekly tops and hall of fame per track ───────────────────────────────
    pack = lambda rs: [[rider_id[n], e, s, c] for n, e, s, c in rs]
    for t in tracks:
        names = {}
        snaps = []
        for snap in results[t]["tops"]:
            for n, *_ in snap["top"] + snap["safe"]:
                names[rider_id[n]] = n
            snaps.append([snap["date"], snap["race"],
                          pack(snap["top"]), pack(snap["safe"])])
        _write_json({"names": names, "weeks": snaps}, v2 / "top" / f"{t}.json")
        _write_json(results[t]["hof"], v2 / "hof" / f"{t}.json")

    # ── landing page payload ─────────────────────────────────────────────────
    current = {}
    for t in tracks:
        snap = results[t]["tops"][-1]
        row = lambda x: {"name": x[0], "e": x[1], "s": x[2], "races": x[3],
                         "spark": _spark(results[t]["series"][x[0]])}
        current[t] = {"date": snap["date"],
                      "top":  [row(x) for x in snap["top"]],
                      "safe": [row(x) for x in snap["safe"]]}

    # The overall #1's whole career, for the landing page's profile drawing.
    leader = results["ALL"]["tops"][-1]["top"][0][0]
    rec = all_res["series"][leader]
    pick = sorted(set(np.linspace(0, len(rec["d"]) - 1, 240).round().astype(int)))
    hero = {"name": leader, "d": [rec["d"][i] for i in pick],
            "e": [rec["e"][i] for i in pick]}

    home = {
        "generated_at":      datetime.now(timezone.utc).isoformat(),
        "first_race_date":   races[0]["date"],
        "last_race_date":    races[-1]["date"],
        "total_races":       len(races),
        "total_riders":      len(counts),
        "qualifying_riders": len(riders),
        "estimated_points":  sum(bool(r.get("points_estimated")) for r in races),
        "type_counts":       dict(Counter(r["type"] for r in races)),
        "tracks":            tracks,
        "riders_per_shard":  RIDERS_PER_SHARD,
        "active_days":       ACTIVE_DAYS_FOR_NO1,
        "params": {
            "mu_init": MU_INIT, "sigma_init": SIGMA_INIT, "beta": BETA,
            "tau_base": TAU_BASE, "tau_per_day": TAU_PER_DAY,
            "window_size": WINDOW_SIZE, "k_anchor": K_ANCHOR,
            "display_base": DISPLAY_BASE, "display_scale": DISPLAY_SCALE,
            "beta_points": DISPLAY_SCALE * BETA,
        },
        "hero": hero,
        "current": current,
    }
    _write_json(home, v2 / "home.json")
    size = sum(f.stat().st_size for f in v2.rglob("*.json"))
    print(f"  ✓ {len(riders)} riders, {len(races)} races, "
          f"{n_shards} rider files, {size / 1e6:.0f} MB in total")


def _delta(rec):
    """Difference-encode the day and race columns: smaller, compresses better."""
    out = dict(rec)
    for k in ("d", "r"):
        if k in out:
            v = out[k]
            out[k] = v[:1] + [b - a for a, b in zip(v, v[1:])]
    return out


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════
# Races we know are genuine sprints despite the heuristic flagging them.
# Format: (date, race_name) — must match exactly what's in the JSON data.
RELABEL_EXCLUSIONS = {
    ("2020-09-04", "Tour de France Stage 7"),    # flat sprint to Lavaur, won by van Aert in a bunch
    ("2015-05-03", "Tour de Romandie Stage 6"),  # ITT finale, Tony Martin
    ("2017-06-12", "Tour de Suisse Stage 3"),    # sprint stage to Bern, Sagan/Matthews/Degenkolb
    ("2017-07-18", "Tour de France Stage 16"),   # reduced bunch sprint to Romans-sur-Isère
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--out-dir", default="./docs/outputs")
    parser.add_argument("--min-races", type=int, default=2)
    parser.add_argument("--relabel-iters", type=int, default=4,
                        help="Maximum sprint-relabel passes (default 4). Stops "
                             "early when a pass finds nothing to change.")
    parser.add_argument("--decay-years-to-cap", type=float, default=3.0,
                        help="Years of inactivity that inflate a rider's sigma "
                             "to the sigma_init cap in the current standings. "
                             "Set to 0 to disable inactivity decay.")
    parser.add_argument("--workers", type=int,
                        default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    races = load_all_races(Path(args.data_dir))
    if not races:
        raise SystemExit(f"No races found in {args.data_dir}/. Expected *.json files.")
    estimated = sum(bool(r.get("points_estimated")) for r in races)
    print(f"📂 {len(races)} races, {races[0]['date']} → {races[-1]['date']} "
          f"({estimated} with estimated points)")

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(args.data_dir,)) as pool:
        relabels = {}
        for i in range(max(0, args.relabel_iters)):
            print(f"🔍 Relabel pass {i + 1}/{args.relabel_iters} ...", flush=True)
            jobs = {t: pool.submit(job_ratings, t, relabels) for t in RELABEL_TRACKS}
            suggestions = [
                s for s in suggest_sprint_relabels(
                    races, {t: j.result() for t, j in jobs.items()},
                    min_races=args.min_races)
                if (s["date"], s["name"]) not in RELABEL_EXCLUSIONS]
            if not suggestions:
                break
            new = {(s["date"], s["name"]): s["suggested"] for s in suggestions}
            relabels.update(new)
            for race in races:
                key = (race["date"], race["name"])
                if key in new:
                    race["type"] = new[key]
            print(f"   {len(new)} sprint(s) moved, {len(relabels)} in total")

        print("⚙️  Running all tracks ...", flush=True)
        jobs = {t: pool.submit(job_export, t, relabels, args.min_races,
                               args.decay_years_to_cap)
                for t in ["ALL", *BT_TRACKS]}
        results = {t: j.result() for t, j in jobs.items()}

    print(f"💾 Writing {out_dir}/v2/ ...")
    write_site_data(races, results, out_dir, args.min_races)
    print("✅ Done.")


if __name__ == "__main__":
    main()
