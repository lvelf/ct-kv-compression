"""Rebuild the November 30 report figures and reconciled method-cost table.

Run with Python 3 and matplotlib from any directory. Inputs live in ../tables.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
TASKS = {"boolean_expressions": "Boolean Expressions", "date_understanding": "Date Understanding"}
SHOTS = (5, 10, 20)
STEPS = (4, 8, 16)
STYLES = {
    "ICL": ("#283c4a", "D", "None"),
    "CT-KV only": ("#ab580c", "^", "-"),
    "TTT only": ("#326698", "s", "--"),
    "TTT + CT8": ("#00796f", "o", "-"),
}


def read_csv(filename):
    with (TABLES / filename).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def build_cost_rows(conditions, paired):
    """Retain original unadapted-model baselines. Replace all positive TTT arms as matched pairs."""
    rows = []
    for row in conditions:
        if row["stage"] == "ttt" and int(row["ttt_steps"]) == 0:
            updates = int(row["updates"])
            rows.append(dict(task=row["task"], shots=int(row["shots"]), method="CT-KV only" if updates else "ICL",
                             ttt_steps=0, ct_steps=updates, n_demo_seeds=int(row["n_demo_seeds"]),
                             accuracy_pct=row["test_accuracy_pct"], adaptation_s=row["adaptation_s"],
                             source="original_standalone_no_ttt"))
    for row in paired:
        for ct, method in ((0, "TTT only"), (8, "TTT + CT8")):
            rows.append(dict(task=row["task"], shots=int(row["shots"]), method=method,
                             ttt_steps=int(row["ttt_steps"]), ct_steps=ct, n_demo_seeds=int(row["n_paired_seeds"]),
                             accuracy_pct=row[f"accuracy_ct{ct}_pct"], adaptation_s=row[f"adaptation_ct{ct}_s"],
                             source=row["evidence"]))
    design = {(0, 0), (0, 4), (0, 8), (0, 16)} | {(t, c) for t in STEPS for c in (0, 8)}
    keys = {(r["task"], r["shots"], r["ttt_steps"], r["ct_steps"]) for r in rows}
    expected = {(task, shots, t, c) for task in TASKS for shots in SHOTS for t, c in design}
    if keys != expected or len(rows) != len(expected) or any(r["n_demo_seeds"] != 3 for r in rows):
        raise ValueError("Expected 60 distinct three-seed conditions in six task/shot panels.")
    return sorted(rows, key=lambda r: (r["task"], r["shots"], r["ttt_steps"], r["ct_steps"]))


def style_axis(ax):
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=0.9, color="#dce2e6")
    ax.tick_params(length=0, colors="#42525d", labelsize=9.5, pad=3)


def make_cost_figure(rows):
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7), sharey="row", sharex="col")
    fig.subplots_adjust(left=.108, right=.985, bottom=.17, top=.747, wspace=.12, hspace=.19)
    fig.text(.035, .929, "BBH test accuracy versus total adaptation time",
             fontsize=19, weight="bold", color="#172c3a")
    fig.text(.036, .875, "Three budgets per line, in order of 4, 8 and 16 updates to CT-KV alone or to TTT.",
             color="#415565", fontsize=11.5)
    handles = [Line2D([], [], color=c, marker=m, lw=2, ls=ls, label=name, ms=6)
               for name, (c, m, ls) in STYLES.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.029, .85), ncol=4, frameon=False, columnspacing=2)
    limits = {5: (16.5, (0, 5, 10, 15)), 10: (29, (0, 5, 10, 15, 20, 25)), 20: (58, (0, 10, 20, 30, 40, 50))}
    for i, (task, label) in enumerate(TASKS.items()):
        for j, shot in enumerate(SHOTS):
            ax = axes[i, j]
            style_axis(ax)
            if i == 0:
                ax.set_title(f"{shot} demonstrations", fontsize=12.5, weight="bold", pad=8, color="#172c3a")
            max_time, ticks = limits[shot]
            ax.set_xlim(-.035 * max_time, max_time)
            ax.set_xticks(ticks)
            ax.set_ylim((67, 89) if i == 0 else (44, 68))
            ax.set_yticks((70, 75, 80, 85) if i == 0 else (45, 50, 55, 60, 65))
            if j == 0:
                ax.set_ylabel(label + "\nAccuracy (%)", fontweight="bold", color="#243b48", fontsize=10.4)
            for method, (color, marker, line) in STYLES.items():
                arm = [r for r in rows if r["task"] == task and r["shots"] == shot and r["method"] == method]
                # One point per independently budgeted run; stay within the same task and shot count.
                arm.sort(key=lambda r: (r["ttt_steps"], r["ct_steps"]))
                ax.plot([float(r["adaptation_s"]) for r in arm], [float(r["accuracy_pct"]) for r in arm],
                        lw=2, color=color, marker=marker, markersize=5.5, linestyle=line)
    fig.text(.54, .094, "Total adaptation time (seconds)", ha="center", fontsize=11, color="#243b48")
    fig.text(.036, .032,
             "Horizontal scales vary by demonstration count. Each point averages 3 seeds. "
             "TTT + CT8 includes TTT time and 8 extra CT-KV steps. Test decoding is excluded.",
             fontsize=9.0, color="#445967")
    fig.savefig(FIGURES / "accuracy_vs_time.png", dpi=170, facecolor="white")
    plt.close(fig)


def make_gain_figure(paired):
    values = {(r["task"], int(r["shots"]), int(r["ttt_steps"])): float(r["accuracy_delta_pp"]) for r in paired}
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.7), sharey=True)
    fig.subplots_adjust(left=.074, right=.984, top=.708, bottom=.202, wspace=.14)
    fig.text(.038, .937, "Does adding 8 CT-KV steps after TTT improve accuracy?",
             fontsize=21, weight="bold", color="#172c3a")
    fig.text(.039, .867, "Change in test accuracy relative to TTT alone, in percentage points",
             fontsize=12, color="#415565")
    styles = {"boolean_expressions": ("#783d94", "o"), "date_understanding": ("#007a72", "s")}
    handles = [Line2D([], [], color=c, marker=m, lw=2.4, label=TASKS[t], ms=6) for t, (c, m) in styles.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.032, .836), frameon=False,
               ncol=2, borderaxespad=0, handlelength=2.2, columnspacing=2)
    for ax, shot in zip(axes, SHOTS):
        style_axis(ax)
        ax.set_title(f"{shot} demonstrations", fontsize=12.5, weight="bold", pad=8, color="#172c3a")
        ax.set_xlim(-.22, 2.23)
        ax.set_ylim(-5.2, 16.6)
        ax.set_xticks(range(3), STEPS)
        ax.set_yticks((-4, 0, 4, 8, 12, 16))
        ax.axhline(0, color="#3b4954", linewidth=1.05, ls="--")
        for task, (color, marker) in styles.items():
            ys = [values[task, shot, step] for step in STEPS]
            ax.plot(range(3), ys, color=color, marker=marker, linewidth=2.4, markersize=6.5)
            for i in ((0, 1, 2) if shot == 20 else (0, 2)):
                other = next(t for t in TASKS if t != task)
                above = ys[i] > values[other, shot, STEPS[i]]
                ax.annotate(f"{ys[i]:+.2f}", (i, ys[i]), xytext=(0, 6 if above else -7),
                            textcoords="offset points", ha="center", va="bottom" if above else "top",
                            color=color, fontsize=9, fontweight="bold")
    fig.text(.528, .099, "TTT steps before CT-KV", ha="center", color="#253c49", fontsize=12)
    fig.text(.039, .029, "Full demonstration cache. Each point averages 3 paired demonstration seeds on the same 200 questions per task.",
             fontsize=9.6, color="#465c66")
    fig.savefig(FIGURES / "ttt_stacked_gain.png", dpi=185, facecolor="white")
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    paired = read_csv("ttt_stacked_gain.csv")
    rows = build_cost_rows(read_csv("conditions.csv"), paired)
    with (TABLES / "method_costs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    make_cost_figure(rows)
    make_gain_figure(paired)


if __name__ == "__main__":
    main()
