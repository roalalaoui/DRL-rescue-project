"""
STAGE 5 - Build comparison tables and plots from the saved evaluation CSVs and training logs.

    python compare.py
Outputs (results/ and figures/):
    results/summary_primary.csv|md   main comparison table (TP maze, 100 episodes)
    results/summary_heldout.csv|md   generalisation table (30 unseen mazes)
    figures/comparison_metrics.png   the four required metrics side by side
    figures/return_boxplot.png       distribution of cumulative reward
    figures/collision_breakdown.png  wall bumps / moving obstacles / fire
    figures/training_curves.png      learning curves of DQN and PPO
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from utils import moving_average, wilson_ci

COLORS = {"DQN→static": "#3a86ff", "DQN→dynamic": "#8338ec", "PPO→dynamic": "#e4572e", "PPO→static": "#ffbe0b"}


def load_eval():
    frames = [pd.read_csv(f"{config.RESULTS_DIR}/{f}") for f in ("eval_dqn.csv", "eval_ppo.csv")
              if os.path.exists(f"{config.RESULTS_DIR}/{f}")]
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["agent"] + "→" + df["eval_env"]                # e.g. DQN→dynamic = DQN evaluated in dynamic
    return df


def summarise(df):
    rows = []
    for label, g in df.groupby("label", sort=False):
        n = len(g)
        lo, hi = wilson_ci(int(g["success"].sum()), n)
        rows.append({
            "Evaluation (agent→env)": label,
            "Trained on": g["train_env"].iloc[0],
            "Episodes": n,
            "Success rate": f"{g['success'].mean():.1%} [{lo:.0%}-{hi:.0%}]",
            "Cumulative reward": f"{g['ret'].mean():.2f} ± {g['ret'].std():.2f}",
            "Avg steps / episode": f"{g['steps'].mean():.0f} ± {g['steps'].std():.0f}",
            "Collisions / episode": f"{g['collisions'].mean():.1f} ± {g['collisions'].std():.1f}",
            "Collisions / 100 steps": f"{100 * g['collisions'].sum() / g['steps'].sum():.2f}",
            "Wall bumps": f"{g['wall_bumps'].mean():.1f}",
            "Mover hits": f"{g['mover_hits'].mean():.2f}",
            "Fire-contact steps": f"{g['fire_steps'].mean():.1f}",
            "Deaths": f"{g['died'].mean():.1%}",
            "_success": g["success"].mean(), "_ret": g["ret"].mean(), "_n": n,
            "Steps (successful episodes)": (f"{g[g.success == 1]['steps'].mean():.0f}"
                                            if g["success"].sum() else "n/a"),
        })
    return pd.DataFrame(rows)


def save_table(tab, name):
    pub = tab[[c for c in tab.columns if not c.startswith("_")]]
    pub.to_csv(f"{config.RESULTS_DIR}/{name}.csv", index=False)
    with open(f"{config.RESULTS_DIR}/{name}.md", "w", encoding="utf-8") as f:
        f.write(pub.to_markdown(index=False))
    print(f"\n=== {name} ===")
    print(pub.to_string(index=False))


def bar_panel(ax, df, col, title, labels, percent=False):
    means = [df[df.label == l][col].mean() * (100 if percent else 1) for l in labels]
    if col == "success":
        errs = []
        for l in labels:
            g = df[df.label == l]
            lo, hi = wilson_ci(int(g.success.sum()), len(g))
            m = g.success.mean()
            errs.append([(m - lo) * 100, (hi - m) * 100])
        errs = np.clip(np.array(errs).T, 0, None)   # float rounding can give -1e-16 at 0%/100%
    else:
        errs = [df[df.label == l][col].std() / np.sqrt(len(df[df.label == l])) * 1.96 for l in labels]
    ax.bar(range(len(labels)), means, yerr=errs, capsize=4, color=[COLORS.get(l, "gray") for l in labels])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.3)


def plot_metrics(df, labels, fname, suffix):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    bar_panel(axes[0], df, "ret", "Cumulative reward (mean, 95% CI)", labels)
    bar_panel(axes[1], df, "success", "Rescue success rate % (Wilson 95% CI)", labels, percent=True)
    bar_panel(axes[2], df, "collisions", "Collisions per episode (mean, 95% CI)", labels)
    bar_panel(axes[3], df, "steps", "Steps per episode (mean, 95% CI)", labels)
    fig.suptitle(f"DQN (trained static) vs PPO (trained dynamic) - {suffix}", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{config.FIGURES_DIR}/{fname}", dpi=140)
    plt.close(fig)


def plot_boxplot(df, labels):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = [df[df.label == l]["ret"].values for l in labels]
    bp = ax.boxplot(data, patch_artist=True, tick_labels=labels, showmeans=True)
    for patch, l in zip(bp["boxes"], labels):
        patch.set_facecolor(COLORS.get(l, "gray")); patch.set_alpha(0.6)
    ax.set_ylabel("cumulative reward per episode"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Distribution of cumulative reward (100 evaluation episodes)")
    fig.tight_layout(); fig.savefig(f"{config.FIGURES_DIR}/return_boxplot.png", dpi=140); plt.close(fig)


def plot_collisions(df, labels):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    parts = [("wall_bumps", "wall bumps", "#2d3142"), ("mover_hits", "moving-obstacle hits", "#9a4ddb"),
             ("fire_steps", "steps in fire", "#e4572e")]
    bottom = np.zeros(len(labels))
    for col, name, color in parts:
        vals = np.array([df[df.label == l][col].mean() for l in labels])
        ax.bar(range(len(labels)), vals, bottom=bottom, label=name, color=color)
        bottom += vals
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("mean count per episode"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Collision breakdown")
    fig.tight_layout(); fig.savefig(f"{config.FIGURES_DIR}/collision_breakdown.png", dpi=140); plt.close(fig)


def plot_training_curves():
    logs = {"DQN (static env)": ("dqn", COLORS["DQN→static"]), "PPO (dynamic env)": ("ppo", COLORS["PPO→dynamic"])}
    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    for name, (key, color) in logs.items():
        ep_path, val_path = f"{config.LOGS_DIR}/{key}_train_episodes.csv", f"{config.LOGS_DIR}/{key}_validation.csv"
        if not os.path.exists(ep_path):
            continue
        ep = pd.read_csv(ep_path).sort_values("step")
        w = 50
        axes[0, 0].plot(ep.step, moving_average(ep.ret, w), color=color, label=name)
        axes[0, 1].plot(ep.step, moving_average(ep.success, w) * 100, color=color, label=name)
        axes[0, 2].plot(ep.step, moving_average(ep.collisions, w), color=color, label=name)
        axes[1, 0].plot(ep.step, moving_average(ep.steps, w), color=color, label=name)
        if os.path.exists(val_path):
            v = pd.read_csv(val_path)
            axes[1, 1].plot(v.step, v.success * 100, "o-", color=color, label=name)
            axes[1, 2].plot(v.step, v.ret, "o-", color=color, label=name)
    titles = ["Training episode return (moving avg 50 ep.)", "Training success rate % (moving avg 50 ep.)",
              "Collisions per training episode", "Steps per training episode",
              "Validation success % (greedy, 8 fixed seeds)", "Validation return (greedy, 8 fixed seeds)"]
    for ax, t in zip(axes.ravel(), titles):
        ax.set_title(t, fontsize=10); ax.set_xlabel("environment steps"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Training curves - each algorithm in the environment it was trained in", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{config.FIGURES_DIR}/training_curves.png", dpi=140); plt.close(fig)


def main():
    df = load_eval()
    prim = df[df.protocol == "primary"]
    tab = summarise(prim); save_table(tab, "summary_primary")
    main_labels = [l for l in ["DQN→static", "DQN→dynamic", "PPO→dynamic"] if l in set(prim.label)]
    plot_metrics(prim, main_labels, "comparison_metrics.png", "TP maze, 100 episodes")
    plot_boxplot(prim, main_labels)
    plot_collisions(prim, main_labels)
    extra = [l for l in ["DQN→static", "DQN→dynamic", "PPO→dynamic", "PPO→static"] if l in set(prim.label)]
    plot_metrics(prim, extra, "comparison_metrics_all4.png", "all four agent/environment pairs")

    held = df[df.protocol == "heldout"]
    if len(held):
        save_table(summarise(held), "summary_heldout")
        plot_metrics(held, [l for l in extra if l in set(held.label)], "comparison_heldout.png",
                     "30 UNSEEN mazes (generalisation)")
    plot_training_curves()
    print("\nFigures saved in", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
