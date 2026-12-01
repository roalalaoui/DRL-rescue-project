"""Mean ± std across training seeds, from runs/seed*/results/eval_*.csv (primary protocol)."""
import glob
import os

import pandas as pd

import config

frames = []
for d in sorted(glob.glob(os.path.join(config.ROOT, "runs", "seed*"))):
    for f in ("eval_dqn.csv", "eval_ppo.csv"):
        p = os.path.join(d, "results", f)
        if os.path.exists(p):
            frames.append(pd.read_csv(p).assign(train_seed=os.path.basename(d)))

df = pd.concat(frames, ignore_index=True)
df = df[df.protocol == "primary"].copy()
df["label"] = df.agent + "→" + df.eval_env

# 1) one number per (agent→env, training seed)
per_seed = (df.groupby(["label", "train_seed"])
              .agg(success=("success", "mean"), ret=("ret", "mean"),
                   steps=("steps", "mean"), collisions=("collisions", "mean"))
              .reset_index())
per_seed.to_csv(os.path.join(config.RESULTS_DIR, "per_seed_results.csv"), index=False)

# 2) mean ± std across the training seeds
rows = []
for label, g in per_seed.groupby("label", sort=False):
    rows.append({
        "Evaluation (agent→env)": label,
        "Training seeds": len(g),
        "Success rate": f"{100*g.success.mean():.1f}% ± {100*g.success.std():.1f}",
        "Cumulative reward": f"{g.ret.mean():.2f} ± {g.ret.std():.2f}",
        "Avg steps / episode": f"{g.steps.mean():.0f} ± {g.steps.std():.0f}",
        "Collisions / episode": f"{g.collisions.mean():.1f} ± {g.collisions.std():.1f}",
    })
out = pd.DataFrame(rows)
out.to_csv(os.path.join(config.RESULTS_DIR, "summary_multiseed.csv"), index=False)
with open(os.path.join(config.RESULTS_DIR, "summary_multiseed.md"), "w", encoding="utf-8") as f:
    f.write(out.to_markdown(index=False))
print(out.to_string(index=False))