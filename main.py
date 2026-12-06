"""Undervisited Radar -- rank the next Roblox breakout.

Fresh implementation of the locked v23 team design: a dead-week gate,
a two-track percentile-merge ranker (new vs mature games), and a soft
isolated-peak penalty. Standard library only; no network, no clock,
no randomness. Deterministic: identical input bytes give identical
output bytes.
"""

import json
import os
import statistics

ELIGIBLE_VISITS = 25000
BREAKOUT_TARGET = 100000
GATE_G3 = 1.08
GATE_G77 = 0.07
QUIET_G3 = 1.28
NORMAL_G3 = 1.48
K_QUIET = 6
K_NORMAL = 8
K_VIRAL = 10
PEAK_THR = 2.0
PEAK_PENALTY = 0.25
PEAK_MIN_DAYS = 4


def _num(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _count(value, default=0):
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _median(values):
    if not values:
        return 0.0
    return float(statistics.median(values))


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_game(raw):
    """Type validation for one snapshot row (Yuko I/O gate).

    A row is valid only if it is a dict with a string/int id, numeric
    visits/favorites/session, an optional numeric days_since_release
    (absent means unknown -> youth -1, as in v23), and a daily_visits
    list of numbers. Anything else is malformed input, not a game.
    """
    if not isinstance(raw, dict):
        return False
    gid = raw.get("id")
    if gid is None or isinstance(gid, bool) or not isinstance(gid, (str, int)):
        return False
    for key in ("visits", "favorites", "avg_session_min"):
        if key not in raw or not _is_number(raw[key]):
            return False
    days = raw.get("days_since_release")
    if days is not None and not _is_number(days):
        return False
    daily = raw.get("daily_visits")
    if not isinstance(daily, list):
        return False
    return all(_is_number(v) for v in daily)


class Game:
    """One snapshot row with its derived features."""

    def __init__(self, raw):
        self.gid = str(raw.get("id"))
        self.visits = _count(raw.get("visits"))
        self.favorites = _count(raw.get("favorites"))
        self.session = _num(raw.get("avg_session_min"))
        days = raw.get("days_since_release")
        if days is None:
            self.youth = -1.0
        else:
            self.youth = -float(max(1, _count(days)))
        daily = raw.get("daily_visits") or []
        self.daily = [_count(v) for v in daily]
        self.first3 = sum(self.daily[:3])
        self.last3 = sum(self.daily[-3:])
        self.first7 = sum(self.daily[:7])
        self.last7 = sum(self.daily[-7:])
        headroom = BREAKOUT_TARGET - self.visits
        self.need = (self.last3 / 3.0 * 30.0) / headroom if headroom > 0 else 0.0
        self.growth = (self.last7 / self.first7) if self.first7 > 0 else 0.0
        if self.visits > 0:
            self.favshare = self.favorites / self.visits
        else:
            self.favshare = float(self.favorites)
        self.peaked = self._has_isolated_peak()

    def _has_isolated_peak(self):
        daily = self.daily
        if len(daily) < PEAK_MIN_DAYS:
            return False
        peak = max(daily)
        idx = daily.index(peak)
        # Neighbours are the DAYS ADJACENT to the peak day only: a
        # one-day spike towers over the days right around it, while a
        # launch-day high decays gradually into its neighbours and is
        # not an isolated peak. (Median of all other days would flag
        # nearly every game with a strong launch day.)
        neighbours = []
        if idx > 0:
            neighbours.append(daily[idx - 1])
        if idx + 1 < len(daily):
            neighbours.append(daily[idx + 1])
        return peak > PEAK_THR * max(_median(neighbours), 1.0)

    @property
    def eligible(self):
        return self.visits < ELIGIBLE_VISITS


def _positions(items):
    """Rank positions (0 = best) of (gid, value) pairs, best first.

    Higher value is better; ties break by id ascending so the order is
    fully deterministic.
    """
    order = sorted(items, key=lambda pair: (-pair[1], pair[0]))
    return {gid: pos for pos, (gid, _value) in enumerate(order)}


def _track_percentiles(games, columns):
    """Percentile (0 = best) of each game from weighted rank-sums."""
    n = len(games)
    if n == 0:
        return {}
    if n == 1:
        return {games[0].gid: 0.0}
    rank_sum = {g.gid: 0.0 for g in games}
    for weight, key in columns:
        pos = _positions([(g.gid, key(g)) for g in games])
        for g in games:
            rank_sum[g.gid] += weight * pos[g.gid]
    order = sorted(games, key=lambda g: (rank_sum[g.gid], g.gid))
    return {g.gid: idx / (n - 1) for idx, g in enumerate(order)}


def rank_snapshot(snapshot):
    """Return the ranked id list for one snapshot dict."""
    if not isinstance(snapshot, dict):
        return []
    raw_games = snapshot.get("games")
    if not isinstance(raw_games, list):
        return []
    if any(not _valid_game(raw) for raw in raw_games):
        return []
    games = [Game(raw) for raw in raw_games]
    if not games:
        return []
    total_first3 = sum(g.first3 for g in games)
    total_last3 = sum(g.last3 for g in games)
    total_first7 = sum(g.first7 for g in games)
    total_last7 = sum(g.last7 for g in games)
    if total_first3 == 0 and total_last3 == 0:
        g3 = 0.0
    else:
        g3 = total_last3 / max(total_first3, 1.0)
    if total_first7 == 0:
        g77 = 0.0 if total_last7 == 0 else 1e9
    else:
        g77 = (total_last7 - total_first7) / total_first7
    if g3 < GATE_G3 and g77 < GATE_G77:
        return []
    if g3 < QUIET_G3:
        limit = K_QUIET
    elif g3 < NORMAL_G3:
        limit = K_NORMAL
    else:
        limit = K_VIRAL
    eligible = [g for g in games if g.eligible]
    if not eligible:
        return []
    new_games = [g for g in eligible if g.first3 == 0]
    mature_games = [g for g in eligible if g.first3 > 0]
    percentiles = {}
    percentiles.update(_track_percentiles(
        new_games,
        [(2.0, lambda g: g.need),
         (1.0, lambda g: float(g.last3)),
         (2.0, lambda g: g.favshare),
         (2.0, lambda g: g.session)]))
    percentiles.update(_track_percentiles(
        mature_games,
        [(2.0, lambda g: g.growth),
         (2.0, lambda g: g.need),
         (1.0, lambda g: g.favshare),
         (1.0, lambda g: g.session),
         (1.0, lambda g: g.youth)]))
    scored = []
    for g in eligible:
        pct = percentiles[g.gid]
        if g.peaked:
            pct = min(1.0, pct + PEAK_PENALTY)
        scored.append((pct, g.gid))
    scored.sort(key=lambda pair: (pair[0], pair[1]))
    return [gid for _pct, gid in scored[:limit]]


def _process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
    except OSError:
        pass


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        return
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        _process_file(os.path.join(in_dir, name),
                      os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
