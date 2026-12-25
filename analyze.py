"""Turn matched F1TENTH rollouts into repeatable tables and figures."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from matplotlib.colors import ListedColormap
from prepare import UPSTREAM

ROOT = Path(__file__).resolve().parent
METHODS = ["bc", "dagger", "balanced_dagger", "route_dagger"]
NAMES = {"bc": "BC", "dagger": "DAgger", "balanced_dagger": "Scaled DAgger",
         "route_dagger": "Route-conditioned DAgger", "expert": "Pure Pursuit"}
COLORS = {"bc": "#677b94", "dagger": "#b56945", "balanced_dagger": "#846da3",
          "route_dagger": "#158678", "expert": "#282c35"}
TRACKS = {"train": "Seen track", "transfer": "Held-out track"}


def load_frames(root, filename):
    frames = [pd.read_csv(file) for file in sorted(root.glob(f"*/{filename}"))]
    if not frames:
        raise ValueError(f"No {filename} data in {root}")
    return pd.concat(frames, ignore_index=True)


def summarize(data):
    return data.groupby(["method", "track"], as_index=False).agg(
        episodes=("finished", "size"), seeds=("train_seed", "nunique"),
        laps=("finished", "sum"), finish_rate=("finished", "mean"),
        collision_rate=("collision", "mean"), mean_progress=("progress_fraction", "mean"),
        mean_distance_m=("distance_m", "mean"), mean_episode_rmse_m=("rmse_m", "mean"),
        mean_completed_lap_s=("lap_time_s", "mean"),
    )


def compare_figure(summary, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.45), layout="constrained")
    cols = [("finish_rate", "Completed laps (%)"), ("collision_rate", "Collision episodes (%)"),
            ("mean_progress", "Mean lap progress (%)")]
    x = np.arange(len(TRACKS))
    for ax, (column, title) in zip(axes, cols):
        methods = METHODS + (["expert"] if "expert" in summary.method.values else [])
        offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * .155
        for dx, method in zip(offsets, methods):
            values = summary[summary.method == method].set_index("track").loc[list(TRACKS), column]
            bars = ax.bar(x + dx, values * 100, .14, color=COLORS[method], label=NAMES[method])
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
        ax.set_xticks(x, TRACKS.values())
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_ylim(0, 117)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Closed-loop F1TENTH imitation policy evaluation", fontweight="bold")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def clearance_figure(training, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), layout="constrained")
    for ax, column, ylabel in zip(
        axes, ["selected_clearance_m", "mean_abs_label_steer_rad"],
        ["Mean side clearance of labeled states (m)", "Mean absolute expert steering (rad)"],
    ):
        for method in METHODS:
            subset = training[training.method == method]
            for _, seeds in subset.groupby("train_seed"):
                ax.plot(seeds.expert_labels, seeds[column], color=COLORS[method], alpha=.24)
            values = subset.groupby("expert_labels")[column].mean()
            ax.plot(values.index, values, marker="o", color=COLORS[method], label=NAMES[method], lw=2)
        ax.set(xlabel="Cumulative expert labels", ylabel=ylabel)
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Expert labels under a matched closed-loop budget", fontweight="bold")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def trajectory_figure(root, seed, output):
    traces = {}
    for method in METHODS + ["expert"]:
        folder = root / f"{method}-{0 if method == 'expert' else seed}"
        path = folder / "trajectories.json"
        if path.exists():
            traces[method] = json.loads(path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.25), layout="constrained")
    for ax, track in zip(axes, TRACKS):
        for method, records in traces.items():
            record = next(r for r in records if r["track"] == track and r["episode"] == 0)
            xy = np.asarray(record["path"])
            if method == "bc":
                ax.plot(*np.asarray(record["centerline"]).T, linestyle="--", color="#bbb", label="Reference line")
            style = "--" if method == "expert" else "-"
            layer = 4 if method == "route_dagger" else 3
            ax.plot(*xy.T, lw=1.9, linestyle=style, zorder=layer, color=COLORS[method], label=NAMES[method])
            ax.scatter(*xy[-1], s=28, marker="x", color=COLORS[method])
        ax.set(title=f"{TRACKS[track]} · reset 0", xlabel="World x (m)", ylabel="World y (m)", aspect="equal")
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("Paired closed-loop trajectories", fontweight="bold")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def scene_grid(root, seed, output):
    """Plot paired paths for all recorded starting positions and both tracks."""
    traces = {}
    for method in ["expert", *METHODS]:
        path = root / f"{method}-{0 if method == 'expert' else seed}" / "trajectories.json"
        if method == "expert" and not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        traces[method] = {(row["track"], row["episode"]): row for row in rows}
    resets = sorted({k[1] for k in traces["bc"]})
    fig, axes = plt.subplots(2, len(resets), figsize=(12, 5.2), layout="constrained", squeeze=False)
    for row, track in enumerate(TRACKS):
        for col, reset in enumerate(resets):
            ax = axes[row, col]
            key = (track, reset)
            start = traces["bc"][key]["path"][0]
            for method, data in traces.items():
                xy = np.asarray(data[key]["path"])
                if not np.allclose(xy[0], start):
                    raise ValueError(f"Different starting points at {key}")
                ax.plot(*xy.T, lw=1.8, color=COLORS[method], label=NAMES[method],
                        linestyle="--" if method == "expert" else "-")
                ax.scatter(*xy[-1], marker="x", color=COLORS[method], s=45, zorder=6)
            ax.set_aspect("equal")
            ax.set_title(f"{TRACKS[track]}    reset {reset}", fontsize=11)
            ax.axis("off")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center",
               ncol=len(traces), frameon=False, fontsize=11)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def collision_detail(root, learners, upstream, output):
    failures = learners.query("method == 'route_dagger' and track == 'train' and collision == 1")
    if failures.empty:
        return
    folder = upstream / "imitation_learning/map/example_map"
    spec = yaml.safe_load((folder/"example_map.yaml").read_text())
    x0, y0, _ = spec["origin"]
    image = np.flipud(np.asarray(Image.open(folder/spec["image"]).convert("L"))) > 128
    scale = spec["resolution"]
    h, w = image.shape
    columns = min(3, len(failures))
    rows = (len(failures) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4*columns,4.6*rows), layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, case in zip(axes.flat, failures.itertuples()):
        data = json.loads((root / f"route_dagger-{case.train_seed}/trajectories.json").read_text())
        trial = next(t for t in data if t["track"]=="train" and t["episode"]==case.episode)
        xy = np.array(trial["path"])
        x,y = xy[-1]
        ax.imshow(image, extent=(x0,x0+w*scale,y0,y0+h*scale),origin="lower",
                  cmap=ListedColormap(["#cbd6df","#f8fafb"]),interpolation="nearest")
        ax.plot(*np.array(trial["centerline"]).T,"--",color="#526b86",label="Reference",lw=2)
        ax.plot(*xy.T,color="#008676",lw=2.8,label="Route-conditioned DAgger")
        ax.scatter(x,y,s=140,marker="x",color="#cf502a",lw=3,label="Collision",zorder=6)
        ax.set(xlim=(x-4,x+4),ylim=(y-4,y+4),aspect="equal")
        ax.set_title(f"Seed {case.train_seed}, reset {case.episode}     {case.progress_fraction:.1%}",fontsize=13)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False,fontsize=11)
    fig.savefig(output,dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "report")
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    figures = args.figures or args.output
    figures.mkdir(parents=True, exist_ok=True)
    data = load_frames(args.runs, "eval.csv")
    learners = data[data.method.isin(METHODS)]
    keys = ["train_seed", "track", "episode"]
    if learners.empty or learners.duplicated([*keys, "method"]).any():
        raise ValueError("Missing or duplicate learner evaluations")
    if learners.groupby(keys)[["start_fraction","offset_m","yaw_error_rad"]].nunique().gt(1).any().any():
        raise ValueError("Different start poses across learners")
    pairs = learners.pivot(index=keys, columns="method", values=["finished", "collision", "progress_fraction", "rmse_m"])
    if len(pairs.columns) != 16 or pairs.isna().any().any():
        raise ValueError("All four learner methods must be evaluated on each paired reset")
    training = load_frames(args.runs, "train.csv")
    budgets = training.groupby(["train_seed", "method"])[["expert_labels", "optimizer_updates"]].max()
    if budgets.groupby(level="train_seed").nunique().gt(1).any().any():
        raise ValueError("Training budget mismatch")
    standard = pairs.xs("dagger", level="method", axis=1)
    scaled = pairs.xs("balanced_dagger", level="method", axis=1)
    routed = pairs.xs("route_dagger", level="method", axis=1)
    differences = pd.concat(
        [(scaled - standard).add_prefix("scaled_vs_standard_"),
         (routed - scaled).add_prefix("route_vs_scaled_"),
         (routed - standard).add_prefix("route_vs_standard_")],
        axis=1,
    )
    differences.to_csv(args.output / "paired.csv", float_format="%.6f")
    data.to_csv(args.output / "runs.csv", index=False, float_format="%.6f")
    summary = summarize(data)
    summary.to_csv(args.output / "summary.csv", index=False, float_format="%.6f")
    learners.groupby(["method", "train_seed", "track"])[["finished", "collision", "progress_fraction", "rmse_m"]].mean().to_csv(
        args.output / "by-seed.csv", float_format="%.6f")
    training.to_csv(args.output / "training.csv", index=False, float_format="%.6f")
    metadata = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.runs.glob("*/run.json"))]
    pd.DataFrame(metadata).to_csv(args.output / "training-budget.csv", index=False, float_format="%.3f")
    compare_figure(summary, figures / "closed-loop-results.png")
    clearance_figure(training, figures / "label-budget.png")
    trajectory_figure(args.runs, int(learners.train_seed.min()), figures / "trajectory-comparison.png")
    for seed in sorted(learners.train_seed.unique()):
        scene_grid(args.runs, seed, figures / f"scenes-{seed}.png")
    if (args.upstream / "imitation_learning/map/example_map/example_map.yaml").is_file():
        collision_detail(args.runs, learners, args.upstream, figures/"collision-detail.png")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
