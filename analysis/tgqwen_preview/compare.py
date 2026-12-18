"""TGQwen-Causilo 1.5's preview runs against Causilo 1.5 with every other encoder, on the folds they share."""
import argparse
import os

import numpy as np
import pandas as pd

from multabench.leaderboard.elo import leaderboard

HERE = os.path.dirname(__file__)
LEADERBOARD = os.path.join(HERE, "..", "..", "multabench", "leaderboard")
# (results file, text encoder, name), RandomForest as the Elo anchor.
SETUPS = [("models/RandomForest.csv", "e5-small", "RandomForest"),
          ("models/Causilo 1.5.csv", "e5-small", "e5-small"),
          ("models_large/Causilo 1.5.csv", "e5-large", "e5-large"),
          ("models_tfidf/Causilo 1.5.csv", "tfidf", "tfidf"),
          ("models_tar/Causilo 1.5.csv", "e5-small-tar", "e5-small-tar"),
          ("models_large_tar/Causilo 1.5.csv", "e5-large-tar", "e5-large-tar"),
          ("models_lighttar/Causilo 1.5.csv", "e5-small-lighttar", "LightTAR-S"),
          ("models_large_lighttar/Causilo 1.5.csv", "e5-large-lighttar", "LightTAR-L"),
          ("models_mmview/MMView-Causilo 1.5.csv", "e5-small", "MMView e5-small"),
          ("models_large_mmview/MMView-Causilo 1.5.csv", "e5-large", "MMView e5-large"),
          ("models_case/CASE-Causilo 1.5.csv", "e5-small", "CASE")]


def errors(path: str, encoder: str, name: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[(d["size"] == "10k") & (d.status == "ok") & (d.text_encoder == encoder)]
    return d[["dataset", "fold", "test_error"]].drop_duplicates(["dataset", "fold"]).rename(columns={"test_error": name})


def gmean(x: pd.Series) -> float:
    return float(np.exp(np.log(x).mean()))


def table() -> pd.DataFrame:
    t = errors(os.path.join(HERE, "TGQwen-Causilo 1.5.csv"), "e5-small", "TG-Qwen")
    for path, encoder, name in SETUPS:
        t = t.merge(errors(os.path.join(LEADERBOARD, path), encoder, name), on=["dataset", "fold"])
    return t.set_index(["dataset", "fold"])


def head_to_head(t: pd.DataFrame):
    datasets = t.index.get_level_values(0)
    task = pd.Series(np.where(datasets.str.startswith("REG"), "reg", "cls"), index=t.index)
    r = t["TG-Qwen"] / t["CASE"]
    print(f"{len(t)} folds, {datasets.nunique()} datasets")
    for name, mask in [("all", task.notna()), ("cls", task == "cls"), ("reg", task == "reg"),
                       ("reg without Video games", (task == "reg") & (datasets != "REG_TEXT_VIDEO_GAMES_SALES"))]:
        s = t[mask]
        print(f"{name:24} folds {len(s):3} | TG-Qwen beats CASE {(s['TG-Qwen'] < s['CASE']).mean():.0%} | "
              f"TG-Qwen/CASE {gmean(r[mask]):.3f} | TG-Qwen/e5-small {gmean(s['TG-Qwen'] / s['e5-small']):.3f} | "
              f"CASE/e5-small {gmean(s['CASE'] / s['e5-small']):.3f}")
    per_dataset = pd.DataFrame({"TG-Qwen/CASE": r.groupby(level=0).apply(gmean),
                                "folds won": (t["TG-Qwen"] < t["CASE"]).groupby(level=0).sum(),
                                "folds": r.groupby(level=0).size()})
    print(per_dataset.sort_values("TG-Qwen/CASE").round(3).to_string())


def encoders(t: pd.DataFrame):
    setups = t.columns.drop("RandomForest")
    ranks = t[setups].rank(axis=1)
    rows = [{"setup": c, "error/e5-small": gmean(t[c] / t["e5-small"]),
             "TG-Qwen wins": f"{(t['TG-Qwen'] < t[c]).mean():.0%}", "mean rank": ranks[c].mean()} for c in setups]
    print(pd.DataFrame(rows).sort_values("mean rank").round(3).to_string(index=False))


def elo(t: pd.DataFrame, bootstraps: int):
    regression = t.index.get_level_values(0).str.startswith("REG")
    for name, s in [("all", t), ("cls", t[~regression]), ("reg", t[regression])]:
        board = leaderboard(s, bootstraps=bootstraps)
        print(f"\nElo, {name}: {len(s)} folds")
        print(board[["model", "elo", "elo_low", "elo_high", "win_rate", "avg_rank"]].round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elo", action="store_true", help="also the Elo, which needs bencheval")
    parser.add_argument("--bootstraps", type=int, default=1000)
    args = parser.parse_args()
    t = table()
    head_to_head(t)
    encoders(t)
    if args.elo:
        elo(t, args.bootstraps)
