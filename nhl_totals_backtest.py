"""Evaluate Over 4.5 candidates using entire slates and strictly prior results."""

import argparse
import csv
import datetime as dt
from collections import defaultdict, deque
from itertools import groupby
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nhl_data import Client, atomic_json, collect_season, date_string, history_before, load_xg, season
from nhl_model import estimate
from nhl_v2 import calibrated, fit_calibrator

TRAIN_START = "2024-10-01"
TEST_START = "2025-10-01"
MIN_GOALIE_GAMES = 200
XG_FEATURES = ("raw", "matchup_xg", "xg_coverage")


def read_goalies(path):
    """Read UTC snapshots of pregame projected GSAx/60 for both teams."""
    snapshots = defaultdict(list)
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            timestamp = dt.datetime.fromisoformat(row["snapshot_utc"].replace("Z", "+00:00"))
            ratings = tuple(float(row[key]) for key in ("away_gsax60", "home_gsax60"))
            if timestamp.utcoffset() != dt.timedelta(0) or not all(map(math.isfinite, ratings)):
                raise ValueError("Goalie snapshots require UTC timestamps and finite ratings")
            snapshots[row["game_id"]].append((timestamp, ratings))
    return snapshots


def goalie_rating(game, snapshots):
    if game["id"] not in snapshots:
        return None
    start = dt.datetime.fromisoformat(game["start_utc"].replace("Z", "+00:00"))
    before_start = [entry for entry in snapshots[game["id"]] if entry[0] < start]
    return sum(max(before_start)[1]) if before_start else None


def feature_rows(games, xg, snapshots):
    history = []
    team_xg = defaultdict(lambda: deque(maxlen=50))
    league_results = deque(maxlen=1312)
    ordered = sorted(games, key=lambda game: (game["date"], game["id"]))
    for date, group in groupby(ordered, key=lambda game: game["date"]):
        slate = list(group)
        if date >= TRAIN_START and len(history) >= 150:
            for game in slate:
                home = team_xg[game["home"]]
                away = team_xg[game["away"]]
                observed = [row for row in (*home, *away) if row is not None]
                # Each team's two rates appear once in the implied matchup total.
                implied = sum((row["xf"] + row["xa"]) / 2 for row in observed)
                missing = len(home) + len(away) - len(observed)
                count = len(home) + len(away)
                yield {
                    "id": game["id"], "date": date, "start_utc": game["start_utc"],
                    "actual": int(game["hg"] + game["ag"] >= 5),
                    "league": (sum(league_results) + 1) / (len(league_results) + 2),
                    "raw": estimate(game["home"], game["away"], history)["probability_over_4_5"],
                    "matchup_xg": 2 * (implied + 3 * (missing + 15)) / (count + 15),
                    "xg_coverage": len(observed) / max(1, count),
                    "goalie": goalie_rating(game, snapshots),
                }
        for game in slate:
            history.append(game)
            league_results.append(int(game["hg"] + game["ag"] >= 5))
            for team in (game["home"], game["away"]):
                row = xg.get((game["id"], team))
                if row is not None and row["date"] != date:
                    raise ValueError(f"xG date mismatch for game {game['id']}")
                team_xg[team].append(row)


def fitted_predictions(train, holdout, features):
    def matrix(rows):
        return [[row[key] for key in features] for row in rows]

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(matrix(train), [row["actual"] for row in train])
    return model.predict_proba(matrix(holdout))[:, 1]


def measure(rows, probabilities):
    actual = np.array([row["actual"] for row in rows])
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    slates = defaultdict(list)
    for row, probability in zip(rows, probabilities, strict=True):
        slates[row["date"]].append((probability, row["id"], row["actual"]))
    metrics = {
        "games": len(rows),
        "brier": float(np.mean((probabilities - actual) ** 2)),
        "log_loss": float(-np.mean(actual * np.log(probabilities) + (1 - actual) * np.log1p(-probabilities))),
        "mean_probability": float(probabilities.mean()),
        "actual_over_rate": float(actual.mean()),
    }
    for legs in (2, 3):
        picks = [sorted(slate, key=lambda item: (-item[0], item[1]))[:legs]
                 for slate in slates.values() if len(slate) >= legs]
        metrics[f"top_{legs}"] = {
            "slates": len(picks),
            "leg_hit_rate": sum(pick[2] for slate in picks for pick in slate) / (legs * len(picks)) if picks else None,
            "combo_hit_rate": sum(all(pick[2] for pick in slate) for slate in picks) / len(picks) if picks else None,
        }
    return metrics


def evaluate(rows, test_start, prices=None, venue=None):
    train = [row for row in rows if row["date"] < test_start]
    holdout = [row for row in rows if row["date"] >= test_start]
    if len(train) < 200 or not holdout or len({row["actual"] for row in train}) < 2:
        raise ValueError("Need at least 200 training games with both outcomes and a later holdout")
    calibrator = fit_calibrator([
        {"probability_over_4_5": row["raw"], "actual": row["actual"]} for row in train
    ])
    series = {
        "league": [row["league"] for row in holdout],
        "current_raw": [row["raw"] for row in holdout],
        "current_calibrated": [calibrated(row["raw"], calibrator) for row in holdout],
        "current_plus_xg": fitted_predictions(train, holdout, XG_FEATURES),
    }
    report = {
        "train_games": len(train), "holdout_start": test_start,
        "holdout_end": holdout[-1]["date"],
        "holdout_mean_historical_xg_coverage": float(np.mean([row["xg_coverage"] for row in holdout])),
        "models": {name: measure(holdout, values) for name, values in series.items()},
    }
    # Whole slates preserve the two- and three-leg ranking comparisons.
    goalie_train = [row for row in train if row["goalie"] is not None]
    incomplete_dates = {row["date"] for row in holdout if row["goalie"] is None}
    goalie_test = [row for row in holdout if row["date"] not in incomplete_dates]
    goalie = {"train_games": len(goalie_train), "complete_slate_holdout_games": len(goalie_test)}
    if (min(len(goalie_train), len(goalie_test)) >= MIN_GOALIE_GAMES
            and len({row["actual"] for row in goalie_train}) == 2):
        goalie["status"] = "evaluated"
        for name, features in (("xg", XG_FEATURES), ("xg_plus_goalies", (*XG_FEATURES, "goalie"))):
            goalie[name] = measure(goalie_test, fitted_predictions(goalie_train, goalie_test, features))
    else:
        goalie["status"] = "insufficient pregame goalie snapshot coverage"
    report["goalies"] = goalie
    report["prices"] = (price_returns(holdout, series, prices, venue) if prices
                        else {"status": "no timestamped combo quotes supplied"})
    return report


def price_returns(rows, series, path, venue):
    """Grade fixed top-two and top-three picks against directly quoted combo prices."""
    starts = {row["id"]: dt.datetime.fromisoformat(row["start_utc"].replace("Z", "+00:00"))
              for row in rows}
    quotes = {}
    with path.open(newline="") as stream:
        for quote in csv.DictReader(stream):
            if quote["venue"] != venue or quote["market"] != "official_final_score_over_4.5":
                continue
            ids = tuple(sorted(quote["game_ids"].split("|")))
            if len(ids) not in (2, 3) or len(set(ids)) != len(ids) or not all(g in starts for g in ids):
                continue
            captured = dt.datetime.fromisoformat(quote["snapshot_utc"].replace("Z", "+00:00"))
            if captured.utcoffset() != dt.timedelta(0):
                raise ValueError("Price snapshots require UTC timestamps")
            # Fix execution at 30 minutes before the earliest selected game.
            deadline = min(starts[g] for g in ids) - dt.timedelta(minutes=30)
            if not deadline - dt.timedelta(minutes=5) <= captured <= deadline:
                continue
            cost, payout = (float(quote[key]) for key in ("cost_including_fees", "net_win_payout"))
            if not (math.isfinite(cost) and math.isfinite(payout) and 0 < cost < payout):
                raise ValueError("Invalid all-in cost or net win payout")
            if ids in quotes and captured == quotes[ids][0] and (cost, payout) != quotes[ids][1:]:
                raise ValueError("Conflicting quotes for the same venue, legs and time")
            if ids not in quotes or captured > quotes[ids][0]:
                quotes[ids] = captured, cost, payout

    results = {}
    for name, values in series.items():
        slates = defaultdict(list)
        for row, probability in zip(rows, values, strict=True):
            slates[row["date"]].append((probability, row["id"], row["actual"]))
        model = {}
        for size in (2, 3):
            eligible = priced = 0
            profit = 0.
            for slate in slates.values():
                if len(slate) < size:
                    continue
                eligible += 1
                legs = sorted(slate, key=lambda item: (-item[0], item[1]))[:size]
                ids = tuple(sorted(leg[1] for leg in legs))
                if ids not in quotes:
                    continue
                _, cost, payout = quotes[ids]
                priced += 1
                profit += (payout / cost if all(leg[2] for leg in legs) else 0.) - 1.
            model[f"top_{size}"] = {"eligible_slates": eligible, "priced_slates": priced,
                                    "flat_unit_roi": profit / priced if priced else None}
        results[name] = model
    return {"venue": venue, "quote_window_minutes_before_first_leg": [30, 35],
            "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date_string, help="Exclusive history cutoff")
    parser.add_argument("--test-start", default=TEST_START, type=date_string)
    parser.add_argument("--goalies-csv", type=Path, help="Columns: game_id,snapshot_utc,away_gsax60,home_gsax60")
    parser.add_argument("--output", type=Path, default=Path("output/totals/backtest.json"))
    parser.add_argument("--combo-prices-csv", type=Path,
                        help="Columns: venue,market,game_ids,snapshot_utc,cost_including_fees,net_win_payout")
    parser.add_argument("--venue", help="Exact venue name used in the combo quotes CSV")
    args = parser.parse_args()
    if bool(args.combo_prices_csv) != bool(args.venue):
        parser.error("--combo-prices-csv and --venue must be supplied together")
    client = Client()
    games = [game for year in range(2023, season(args.date) + 1)
             for game in collect_season(client, year, args.date)]
    snapshots = read_goalies(args.goalies_csv) if args.goalies_csv else {}
    rows = list(feature_rows(history_before(games, args.date), load_xg(client), snapshots))
    report = evaluate(rows, args.test_start, args.combo_prices_csv, args.venue)
    report["history_cutoff_exclusive"] = args.date
    report["limitations"] = [
        "Historical MoneyPuck xG is a retrospective snapshot.",
        "Goalie inputs must use ratings available at the recorded snapshot time.",
        "Market and combo prices are required to evaluate profitability.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    print(args.output.read_text())


if __name__ == "__main__":
    main()
