"""Undervisited Radar: rank the next Roblox breakout (v23 design).

Reads each snapshot from the input directory (one *.in file per test) and
writes the ranked shortlist to the output directory (one *.out per test).

Design (locked by team lead, from the shared spec + dev-set measurements):
- eligible: visits < 25,000.
- dead-week gate: platform growth g3 < 1.08 AND g77 < 0.07 -> empty list.
  g3 = total daily visits of all games, last 3 days / first 3 days.
  g77 = total daily visits, last 7 days / first 7 days, minus 1.
- list length by platform g3: quiet (< 1.28) -> 6, normal (< 1.48) -> 8,
  viral -> 10.
- two-track percentile merge. A game is NEW when its first-3-days sum is 0
  (released inside the window), else MATURE. Each feature is turned into a
  percentile rank inside its own track (average ranks for ties, scaled to
  [0, 1] as (rank - 1) / (n - 1)), then weighted:
    NEW:    2 * need + 1 * l3 + 2 * favshare + 2 * session
    MATURE: 2 * g77 + 2 * need + 1 * favshare + 1 * session + 1 * young
  where need = days at the recent daily rate to reach 100k visits,
  l3 = visits of the last 3 days, favshare = favorites / visits,
  g77 = the game's own last-7-days / first-7-days growth minus 1,
  young = -days_since_release.
  Each track's weighted sum is itself turned into a percentile inside the
  track; the two tracks are merged on that percentile.
- classic spike trap is discarded: one day above 3x the median of the other
  days AND the last 3 days below half the peak (a one-day spike that already
  faded; no breakout in the dev set has it).
- isolated peak is penalised: a peak day above 2.0x the median of its
  immediate neighbours loses 0.25 of merged percentile (an end-of-window
  spike artefact, not a breakout).

Stdlib only. Deterministic: no randomness, no clock, ties broken by game id.
"""

import json
import math
import os
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
GATE_G3 = 1.08
GATE_G77 = 0.07
QUIET_G3 = 1.28
NORMAL_G3 = 1.48
K_QUIET = 6
K_NORMAL = 8
K_VIRAL = 10
SPIKE_MULT = 3.0
ISO_MULT = 2.0
ISO_PENALTY = 0.25


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def percentiles(values):
    """Percentile rank of each value in [0, 1], average ranks for ties.

    percentile = (average 1-based rank - 1) / (n - 1); 0.0 when n <= 1.
    """
    n = len(values)
    out = [0.0] * n
    if n <= 1:
        return out
    order = sorted(range(n), key=lambda i: values[i])
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        p = (avg_rank - 1.0) / (n - 1.0)
        for k in range(i, j + 1):
            out[order[k]] = p
        i = j + 1
    return out


def analyse(game):
    """Per-game features; None when the game is a faded one-day spike."""
    daily = game["daily_visits"]
    first3 = sum(daily[:3])
    last3 = sum(daily[-3:])
    first7 = sum(daily[:7])
    last7 = sum(daily[7:])
    peak = max(daily) if daily else 0
    peak_i = daily.index(peak) if daily else 0
    others = [v for j, v in enumerate(daily) if j != peak_i]
    med_others = median(others)
    if peak > 0 and peak > SPIKE_MULT * med_others and last3 < 0.5 * peak:
        return None
    neighbours = []
    if peak_i > 0:
        neighbours.append(daily[peak_i - 1])
    if peak_i < len(daily) - 1:
        neighbours.append(daily[peak_i + 1])
    med_neigh = median(neighbours) if neighbours else 0.0
    isolated = peak > 0 and med_neigh > 0 and peak > ISO_MULT * med_neigh
    visits = game["visits"]
    recent_rate = max(last3 / 3.0, 1.0)
    return {
        "id": game["id"],
        "first3": first3,
        "last3": last3,
        "favshare": (game["favorites"] / visits) if visits else 0.0,
        "session": game["avg_session_min"],
        "days": game["days_since_release"],
        "growth7": (last7 / first7 - 1.0) if first7 > 0 else 0.0,
        "need": (BREAKOUT_TARGET - visits) / recent_rate,
        "isolated": isolated,
    }


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    if not games:
        return []
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    if not eligible:
        return []
    ndays = len(eligible[0]["daily_visits"])
    totals = [sum(g["daily_visits"][i] for g in games) for i in range(ndays)]
    first3_total = sum(totals[:3])
    first7_total = sum(totals[:7])
    g3 = sum(totals[-3:]) / first3_total if first3_total else 0.0
    g77 = sum(totals[7:]) / first7_total - 1.0 if first7_total else 0.0
    if g3 < GATE_G3 and g77 < GATE_G77:
        return []
    if g3 < QUIET_G3:
        k = K_QUIET
    elif g3 < NORMAL_G3:
        k = K_NORMAL
    else:
        k = K_VIRAL

    feats = []
    for game in eligible:
        item = analyse(game)
        if item is not None:
            feats.append(item)
    new_track = [f for f in feats if f["first3"] == 0]
    mature_track = [f for f in feats if f["first3"] > 0]

    merged = {}

    def score_track(track, weights):
        if not track:
            return {}
        columns = {}
        for name, weight, lower_is_better in weights:
            raw = [f[name] for f in track]
            if lower_is_better:
                raw = [-v for v in raw]
            columns[name] = percentiles(raw)
        scores = {}
        for idx, item in enumerate(track):
            total = 0.0
            for name, weight, _ in weights:
                total += weight * columns[name][idx]
            scores[item["id"]] = total
        return scores

    for track, weights in (
        (new_track, (("need", 2, True), ("last3", 1, False),
                     ("favshare", 2, False), ("session", 2, False))),
        (mature_track, (("growth7", 2, False), ("need", 2, True),
                        ("favshare", 1, False), ("session", 1, False),
                        ("days", 1, True))),
    ):
        scores = score_track(track, weights)
        if not scores:
            continue
        ids = [f["id"] for f in track]
        merged_pct = percentiles([scores[i] for i in ids])
        for idx, gid in enumerate(ids):
            merged[gid] = merged_pct[idx]

    by_id = {f["id"]: f for f in feats}
    for gid in merged:
        if by_id[gid]["isolated"]:
            merged[gid] -= ISO_PENALTY

    ranked = sorted(merged, key=lambda gid: (-merged[gid], gid))
    return ranked[:k]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names = sorted(
        name for name in os.listdir(INPUT_DIR) if name.endswith(".in")
    )
    for name in names:
        case_id = name[:-3]
        with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
        out_path = os.path.join(OUTPUT_DIR, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
