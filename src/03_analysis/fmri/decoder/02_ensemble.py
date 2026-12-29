# %%
# Ensemble of LOSO base models (equal-weight average, nothing is trained here).
# Each model's P(Blank) is turned into a logit, log(p / (1 - p)), and z-scored
# with the mean and SD of that model's scores in the TRAINING subjects (for
# held-out subject s: the analysis TRs of the other subjects). The ensemble
# score of a TR is the mean of the models' z-scores:
#   - all models count the same (IPC scores spread much more than DISTANCES)
#   - works TR by TR (real time) and uses nothing of the test subject
# decision_p0 = ensemble score (0 = the models' average output).
# proba_p1 = P(Blank) from a 1-input logistic regression (balanced classes,
#   like the base models) fitted on the training subjects' ensemble scores:
#   0.5 = equal evidence for Blank and MS. Same AUC as decision_p0.
# AUC on the analysis TRs.
# Needs the *_fullrecording_predictions.csv of every base model
# (run_final_models.sh with FULL_RECORDING=1).
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
from sklearn import metrics
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

model = 'logithc'
target = 'BlankvsMS'
window_start = -10
window_end = 0
features = ['IPCnoLowOrdernoGSR', 'DISTANCESLOSO', 'GSbrain']

data_path = Path("/data/project/mb_decoder/output/03_analysis/decoder/cv_loso")
out_path = data_path
prefix = f"target-{target}_window-{window_start}-{window_end}_features-"
ensemble_name = f"model-ensemble_{prefix}{'_'.join(features)}"


def logit(p):
    p = p.clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# %%
# 1) Full recording predictions of each base model, as logits
full = {
    f: pd.read_csv(
        data_path / f"model-{model}_{prefix}{f}_fullrecording_predictions.csv",
        sep=";", index_col=0,
    ).set_index(["subject", "timepoint"]).sort_index()
    for f in features
}
df = full[features[0]].drop(columns=["predict_p0", "proba_p0", "proba_p1",
                                     "decision_p0"], errors="ignore")
scores = pd.DataFrame({f: logit(full[f]["proba_p1"]) for f in features})
subject = scores.index.get_level_values("subject")
in_analysis = df["in_analysis"].to_numpy()
pos_class = target.split("vs")[0]
is_pos = (df["response_prompt"] == pos_class).to_numpy()

# 2) z-score each model with the training subjects' analysis TRs, then average
z = pd.DataFrame(index=scores.index, columns=features, dtype=float)
for s in subject.unique():
    is_s = subject == s
    train = scores[~is_s & in_analysis]
    z[is_s] = ((scores[is_s] - train.mean()) / train.std()).to_numpy()
df["decision_p0"] = z.mean(axis=1)

# 3) Ensemble score -> P(Blank): logistic regression on the training subjects
x = df[["decision_p0"]].to_numpy()
for s in subject.unique():
    is_s = subject == s
    train = ~is_s & in_analysis
    cal = LogisticRegression(class_weight="balanced")
    cal.fit(x[train], is_pos[train])
    df.loc[is_s, "proba_p1"] = cal.predict_proba(x[is_s])[:, 1]
df["proba_p0"] = 1 - df["proba_p1"]
df["predict_p0"] = (df["proba_p1"] > 0.5).astype(int)
df = df.reset_index()
df.to_csv(out_path / f"{ensemble_name}_fullrecording_predictions.csv", sep=";")

# Scale for new subjects (external datasets): all 46 subjects' analysis TRs
scale = pd.DataFrame({"mean": scores[in_analysis].mean(),
                      "sd": scores[in_analysis].std()})
scale.index.name = "model"
# Calibration for new subjects: fitted on all 46 subjects' LOSO ensemble scores
cal = LogisticRegression(class_weight="balanced").fit(
    x[in_analysis], is_pos[in_analysis]
)
scale.loc["calibration"] = [cal.intercept_[0], cal.coef_[0, 0]]
scale.to_csv(out_path / f"{ensemble_name}_scale.csv", sep=";")
# (calibration row: mean = intercept, sd = slope;
#  P(Blank) = 1 / (1 + exp(-(intercept + slope * ensemble score))))

# 4) Fold predictions = analysis TRs, same columns as 01_train.py
fold = df[df["in_analysis"]].copy()
fold["target"] = (fold["response_prompt"] == pos_class).astype(int)
fold["fold_repeat0"] = fold["fold"]
fold = fold.rename(columns={"decision_p0": "decision_repeat0_p0",
                            "predict_p0": "predict_repeat0_p0",
                            "proba_p0": "proba_repeat0_p0",
                            "proba_p1": "proba_repeat0_p1"})
fold = fold[["subject", "timepoint", "n_trial", "seconds_to_probe",
             "fold_repeat0", "fold", "predict_repeat0_p0", "proba_repeat0_p0",
             "proba_repeat0_p1", "decision_repeat0_p0", "target"]]
fold.to_csv(out_path / f"{ensemble_name}_fold_predictions.csv", sep=";")

# %%
# 5) Per-subject AUC (TR and trial level) of each base model and the ensemble


def subject_auc(d, score):
    tr = d.groupby("subject").apply(
        lambda g: roc_auc_score(g["target"], g[score])
    )
    t = d.groupby(["subject", "n_trial"]).agg(target=("target", "first"),
                                              score=(score, "mean"))
    trial = t.groupby(level="subject").apply(
        lambda g: roc_auc_score(g["target"], g["score"])
        if g["target"].nunique() == 2 else np.nan
    )
    return tr, trial


analysis = fold.set_index(["subject", "timepoint"])
for f in features:
    analysis[f] = full[f]["proba_p1"]
analysis = analysis.reset_index()

ens_tr, ens_trial = subject_auc(analysis, "decision_repeat0_p0")
summary = []
for name in [*features, "decision_repeat0_p0"]:
    tr, trial = subject_auc(analysis, name)
    is_ens = name == "decision_repeat0_p0"
    summary.append({
        "model": "ENSEMBLE" if is_ens else name,
        "auc_tr": tr.mean(),
        "n>0.5_tr": (tr > 0.5).sum(),
        "auc_trial": trial.mean(),
        "p_vs_ensemble_tr": np.nan if is_ens else wilcoxon(tr, ens_tr).pvalue,
        "p_vs_ensemble_trial": np.nan if is_ens
        else wilcoxon(trial, ens_trial, nan_policy="omit").pvalue,
    })
summary = pd.DataFrame(summary)
print(summary.round(3).to_string(index=False))

# 6) Scores per held-out subject (same test_ metrics as 01_train.py)
# roc_auc, average_precision: from the score; the rest: from P(Blank) > 0.5
scoring = {
    "balanced_accuracy": metrics.balanced_accuracy_score,
    "f1": metrics.f1_score,
    "f1_macro": lambda y, p: metrics.f1_score(y, p, average="macro"),
    "average_precision": metrics.average_precision_score,
    "roc_auc": metrics.roc_auc_score,
    "matthews_corrcoef": metrics.matthews_corrcoef,
    "recall": metrics.recall_score,
    "recall_macro": lambda y, p: metrics.recall_score(y, p, average="macro"),
    "precision": metrics.precision_score,
    "precision_macro":
        lambda y, p: metrics.precision_score(y, p, average="macro"),
}
uses_score = ["roc_auc", "average_precision"]
subject_scores = pd.DataFrame({
    "fold": analysis.groupby("subject")["fold"].first()
})
for name, fun in scoring.items():
    col = "decision_repeat0_p0" if name in uses_score else "predict_repeat0_p0"
    subject_scores[f"test_{name}"] = analysis.groupby("subject").apply(
        lambda g: fun(g["target"], g[col])
    )
subject_scores["test_roc_auc_trial"] = ens_trial
subject_scores = subject_scores.reset_index()
subject_scores["model"] = "ensemble"
subject_scores["features"] = "_".join(features)
subject_scores["repeat"] = 0
subject_scores["n_test"] = analysis.groupby("subject").size().to_numpy()
subject_scores["n_train"] = len(analysis) - subject_scores["n_test"]
# Same run info as the base models (02_compare.py and plot_scores need it)
base = pd.read_csv(data_path / f"model-{model}_{prefix}{features[0]}_scores.csv", sep=";", index_col=0)
for col in ["cv_mdsum", "tune_threshold", "cv_kind", "target", "window", "dimred", "aggregate", "confounds", "mil"]:
    subject_scores[col] = base[col].iloc[0]
subject_scores.to_csv(out_path / f"{ensemble_name}_scores.csv", sep=";")
summary.to_csv(out_path / f"{ensemble_name}_summary.csv", sep=";", index=False)
print(subject_scores.filter(like="test_").mean().round(3).to_string())
print(f"Saved: {ensemble_name}_*")
