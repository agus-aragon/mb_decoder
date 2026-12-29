# %%
# Permutation test of the final models (run_permutations.sh, 01_train.py
# --permute): is each model above chance?
# For every seed: mean over subjects of the per-subject AUC (TR and trial) of
#   A  IPCnoLowOrdernoGSR, C  DISTANCESLOSO + GSbrain, and
#   B  the ensemble of IPCnoLowOrdernoGSR, DISTANCESLOSO, GSbrain, built as in
#      02_ensemble.py (logit, z-score with the other subjects, mean) from the
#      fold predictions (the z-score only uses analysis TRs, so it is the same)
# p = (1 + number of seeds with AUC >= real AUC) / (1 + number of seeds)
# Real values: the same computation on the real runs (cv_loso).
# Run in the mb_decoder env (matplotlib).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

target = 'BlankvsMS'
window = '-10-0'
models = {  # label: base features (one: single model, several: ensemble)
    'A  IPC higher-order': ['IPCnoLowOrdernoGSR'],
    'B  Ensemble': ['IPCnoLowOrdernoGSR', 'DISTANCESLOSO', 'GSbrain'],
    'C  Distances + GS': ['DISTANCESLOSO_GSbrain'],
}
colors = {'A  IPC higher-order': '#257de0', 'B  Ensemble': '#6a4ce2', 'C  Distances + GS': '#00b894'}
save = False

decoder_path = Path("/data/project/mb_decoder/output/03_analysis/decoder")
real_path = decoder_path / "cv_loso"
perm_path = decoder_path / "permutations" / "cv_loso"
out_path = decoder_path / "comparison" / "final_models"
prefix = f"model-logithc_target-{target}_window-{window}_features-"


def read(path, features, seed=None):
    perm = f"_perm-{seed}" if seed is not None else ""
    f = path / f"{prefix}{features}{perm}_fold_predictions.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, sep=";", index_col=0)
    d = d.loc[:, ~d.columns.duplicated()]  # subject is written twice
    return d.set_index(["subject", "timepoint"]).sort_index()


def logit(p):
    p = p.clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def score(path, base, seed=None):
    """Score of every analysis TR (single model: P(Blank), ensemble: mean z)."""
    runs = [read(path, f, seed) for f in base]
    if any(r is None for r in runs):
        return None
    d = runs[0][["n_trial", "target"]].copy()
    if len(base) == 1:
        d["score"] = runs[0]["proba_repeat0_p1"]
        return d
    for f, r in zip(base[1:], runs[1:]):  # same shuffle in every base model
        if not r["target"].reindex(d.index).equals(d["target"]):
            raise ValueError(f"seed {seed}: labels of {f} differ from {base[0]}")
    s = pd.DataFrame({f: logit(r["proba_repeat0_p1"].reindex(d.index)) for f, r in zip(base, runs)})
    subject = d.index.get_level_values("subject")
    z = pd.DataFrame(index=d.index, columns=base, dtype=float)
    for sub in subject.unique():
        is_s = subject == sub
        train = s[~is_s]
        z[is_s] = ((s[is_s] - train.mean()) / train.std()).to_numpy()
    d["score"] = z.mean(axis=1)
    return d


def mean_auc(d):
    """Mean over subjects of the per-subject AUC, per TR and per trial."""
    tr = d.groupby("subject")[["target", "score"]].apply(lambda g: roc_auc_score(g["target"], g["score"]))
    t = d.groupby(["subject", "n_trial"]).agg(target=("target", "first"), score=("score", "mean"))
    trial = t.groupby("subject")[["target", "score"]].apply(
        lambda g: roc_auc_score(g["target"], g["score"]) if g["target"].nunique() == 2 else np.nan)
    return tr.mean(), trial.mean()


# %%
# 1) Real and permuted mean AUC
seeds = sorted({int(f.name.split("_perm-")[1].split("_")[0]) for f in perm_path.glob("*_perm-*_scores.csv")})
real, null = {}, []
for label, base in models.items():
    real[label] = mean_auc(score(real_path, base))
    for seed in seeds:
        d = score(perm_path, base, seed)
        if d is not None:  # all base runs of the seed are done
            null.append({"model": label, "seed": seed, **dict(zip(["AUC TR", "AUC trial"], mean_auc(d)))})
null = pd.DataFrame(null)

# %%
# 2) p-values
rows = []
for label in models:
    n = null[null.model == label]
    for i, metric in enumerate(["AUC TR", "AUC trial"]):
        obs = real[label][i]
        rows.append({"model": label, "metric": metric, "real": obs, "null_mean": n[metric].mean(),
                     "null_95%": n[metric].quantile(0.95), "n_perm": len(n),
                     "p": (1 + (n[metric] >= obs).sum()) / (1 + len(n))})
result = pd.DataFrame(rows)
print(result.round(4).to_string(index=False))

# %%
# 3) Figure: null distributions and the real value
fig, axes = plt.subplots(2, len(models), figsize=(13, 6.5), sharex=True, sharey="row")
for j, label in enumerate(models):
    for i, metric in enumerate(["AUC TR", "AUC trial"]):
        ax = axes[i, j]
        r = result[(result.model == label) & (result.metric == metric)].iloc[0]
        ax.hist(null.loc[null.model == label, metric], bins=25, color="#9c9c9c", alpha=0.7)
        ax.axvline(r.real, color=colors[label], lw=2.5)
        ax.axvline(0.5, color="#666666", ls=(0, (4, 3)), lw=1)
        ax.text(r.real, 0.95, f" {r.real:.3f}\n p = {r.p:.3f}", transform=ax.get_xaxis_transform(),
                va="top", fontsize=10, color=colors[label])
        ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            ax.set_title(label, loc="left")
        if j == 0:
            ax.set_ylabel(f"{metric}\npermutations")
        if i == 1:
            ax.set_xlabel("mean AUC over subjects")
fig.suptitle(f"{target.replace('vs', ' vs ')}, LOSO: real AUC vs {len(seeds)} label permutations "
             "(labels shuffled between the trials of each subject)", x=0.01, ha="left")
fig.tight_layout()
if save:
    out_path.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(out_path / f"permutations_{target}.{ext}", bbox_inches="tight")
    result.to_csv(out_path / f"permutations_{target}.csv", sep=";", index=False)
    null.to_csv(out_path / f"permutations_null_{target}.csv", sep=";", index=False)
plt.show()
