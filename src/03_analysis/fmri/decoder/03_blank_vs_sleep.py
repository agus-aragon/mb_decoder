# %%
# Blank vs Sleep with BlankvsMS models (no retraining).
# Sleep TRs are never used for training: in LOSO each subject's TRs are
# scored by the model that did not see that subject (fullrecording files).
# Per subject AUC (TR and trial level) of the model's Blank score for:
#   Blank vs MS    -> what the model was trained for
#   Blank vs Sleep -> ~0.5: Blank score = low vigilance; > 0.5: Blank-specific
#   Sleep vs MS    -> > 0.5: Sleep looks Blank-like
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

target = 'BlankvsMS'
window_start = -10
window_end = 0
models = {
    'IPCnoLowOrdernoGSR': 'logithc',
    'IPCnoLowOrder': 'logithc',
    'GSbrain': 'logithc',
    'DISTANCESLOSO': 'logithc',
    'BOLD': 'logithc',
    'IPCnoLowOrder_GSbrain_DISTANCESLOSO_BOLD': 'ensemble',
}
comparisons = {
    'Blank_vs_MS': (['Blank'], ['Thought', 'Sensation']),
    'Blank_vs_Sleep': (['Blank'], ['Sleep']),
    'Sleep_vs_MS': (['Sleep'], ['Thought', 'Sensation']),
}

data_path = Path("/data/project/mb_decoder/output/03_analysis/decoder/cv_loso")
out_path = data_path
prefix = f"target-{target}_window-{window_start}-{window_end}_features-"


def auc(d, pos, neg):
    d = d[d["response_prompt"].isin(pos + neg)]
    y = d["response_prompt"].isin(pos).astype(int)
    if y.nunique() < 2:
        return np.nan
    return roc_auc_score(y, d["score"])


# %%
# 1) Per subject AUC for each model and comparison
rows = []
for features, model in models.items():
    d = pd.read_csv(data_path / f"model-{model}_{prefix}{features}_fullrecording_predictions.csv", sep=";", index_col=0)
    d = d[d["seconds_to_probe"].between(window_start, window_end)].copy()
    d["score"] = d["decision_p0"]  # same AUC as proba_p1
    trial = d.groupby(["subject", "n_trial", "response_prompt"], as_index=False)["score"].mean()
    for s in d["subject"].unique():
        for comp, (pos, neg) in comparisons.items():
            rows.append({"features": features, "model": model, "subject": s, "comparison": comp,
                         "auc_tr": auc(d[d["subject"] == s], pos, neg),
                         "auc_trial": auc(trial[trial["subject"] == s], pos, neg)})
scores = pd.DataFrame(rows)

# %%
# 2) Summary: mean AUC over subjects, Wilcoxon vs 0.5
summary = []
for (features, comp), g in scores.groupby(["features", "comparison"], sort=False):
    row = {"features": features, "comparison": comp}
    for level in ["tr", "trial"]:
        a = g[f"auc_{level}"].dropna()
        row[f"auc_{level}"] = a.mean()
        row[f"p_{level}"] = wilcoxon(a - 0.5).pvalue
    row["n_subjects"] = len(a)
    summary.append(row)
summary = pd.DataFrame(summary)
print(summary.round(3).to_string(index=False))

scores.to_csv(out_path / f"blank_vs_sleep_{prefix[:-10]}_scores.csv", sep=";")
summary.to_csv(out_path / f"blank_vs_sleep_{prefix[:-10]}_summary.csv", sep=";")
