"""Offline MovieLens evaluation with one sampled candidate set per query."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .experiment import study
from .ratings import read_ratings


def plot(report, path):
    rows = report["protocols"]
    x = np.arange(len(rows))
    labels = [str(r["competitors"]).capitalize() for r in rows]
    selected = np.array([r["gap_pp"] for r in rows])
    averages = [r["uniform_target_mean"] for r in rows]
    uniform = np.array([100*(v["jaccard"] - v["popularity"]) for v in averages])
    navy, teal, orange, gray = "#142E43", "#007568", "#C35222", "#506779"
    shade = "#D5DEE5"
    with plt.rc_context({"font.size": 10.5, "text.color": navy, "axes.labelcolor": gray,
                         "xtick.color": gray, "ytick.color": gray}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 6.1))
        fig.subplots_adjust(left=.074, right=.97, top=.708, bottom=.256, wspace=.235)
        fig.text(.05, .90, "Does a smaller movie catalog change the winner?",
                 fontsize=21, weight="bold")
        fig.text(.05, .824, f"MovieLens 100K    /    {report['split']['queries']} returning users"
                 f"    /    Hit@{report['k']}    /    one target plus the competitors shown below",
                 fontsize=11, color=gray)
        for ax in (a, b):
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.set_xticks(x, labels)
            ax.set_xlim(-.55, len(rows)-.45)
            ax.tick_params(length=0, pad=7)
            ax.grid(axis="y", color="#E1E9ED", lw=.8)
            ax.set_xlabel("Number of competitors", labelpad=9)
        a.set_title("A    Expected gap in percentage points", loc="left",
                    fontsize=11.8, color=navy, weight="bold", pad=15)
        a.axhline(0, color=navy, lw=1.15, ls="--")
        limit = max(1, np.ceil(max(abs(selected).max(), abs(uniform).max()) + .4))
        a.set_ylim(-limit, limit)
        for i, fixed, average in zip(x, selected, uniform, strict=True):
            a.plot([i-.13, i+.13], [fixed, average], color="#ADC0CC", lw=2)
        a.scatter(x-.13, selected, s=62, color=navy, label="Fixed targets", zorder=3)
        a.scatter(x+.13, uniform, s=57, edgecolor=navy, linewidths=1.6, facecolor="white",
                  label="Average over targets", zorder=4)
        a.legend(loc="upper center", bbox_to_anchor=(.5, -.236), ncol=2, frameon=False,
                 fontsize=10, columnspacing=1.3, handletextpad=.3)
        b.set_title("B    Who wins a single evaluation?", loc="left",
                    fontsize=11.8, color=navy, weight="bold", pad=15)
        base = np.zeros(len(rows))
        for key, color, name in [("jaccard_wins", teal, "Jaccard"), ("ties", shade, "Tie"),
                                 ("popularity_wins", orange, "Popularity")]:
            p = np.array([r["shared"][key] for r in rows])
            b.bar(x, p, bottom=base, width=.68, color=color, label=name)
            for i, value in enumerate(p):
                if value > .55:
                    b.text(i, base[i] + value/2, f"{value:.0%}", fontsize=9.2,
                           color="white", ha="center", va="center", weight="bold")
            base += p
        b.set_ylim(0, 1)
        b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        b.legend(loc="upper center", bbox_to_anchor=(.5, -.236), ncol=3, frameon=False,
                 fontsize=10, handlelength=1.2, columnspacing=1.5)
        fig.text(.05, .034, "A subtracts popularity from Jaccard. B fixes one target per user and "
                 "shares a uniform competitor sample between models.", fontsize=9.8, color=gray)
        fig.savefig(path, dpi=150, metadata={"Software": "hitstudy"})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".ratings.zip"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    result = study(read_ratings(args.archive))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot(result, args.output / "comparison.png")
    print("Competitors   Jaccard   Popularity   P(Jaccard wins)   P(tie)")
    for r in result["protocols"]:
        paired = r["shared"]
        print(f"{r['competitors']:>11} {r['jaccard']:9.2%} {r['popularity']:12.2%} "
              f"{paired['jaccard_wins']:17.2%} {paired['ties']:8.2%}")


if __name__ == "__main__":
    main()
