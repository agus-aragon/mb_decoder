# %%
import ast
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from julearn.viz import plot_scores
from argparse import ArgumentParser

parser = ArgumentParser(description="Compare models.")

valid_targets = ["BlankvsMS", "BlankvsSleep", "ALLvsMS", "ALLvsSleep", "BlankvsThought", "BlankvsSensation"]  # TODO
parser.add_argument(
    "--target",
    metavar="target",
    type=str,
    choices=valid_targets,
    help=(
        "Target state vs. MS or ALL (e.g., BlankvsMS Blank vs Mental States)",
    ),
    required=True,
)

parser.add_argument(
    "--window",
    metavar="window",
    type=int,
    help="Window of samples to use for each trial (in seconds).",
    required=True,
    nargs=2,
)

valid_models = [
    "rf",
    "et",
    "svm",
    "linearsvm",
    "gsrf",
    "gset",
    "gssvm",
    "gslinearsvm",
    "gssvm_rbf",
    "gssvm_rbf2",
    "linearsvchc",
    "logithc",
    "gslogit",
    "dummy",
    "dummy_stratified",
    "optunasvm_rbf",
    "optunasvm",
    "ridge",
    "gsridge",
    "sgdenet",
    "gssgdenet",
    "xgb",
    "optunaxgb",
    "xgbes",
    "gsxgb",
    "gsxgbes",
    # instance-space MIL (01_train.py --mil MISVM ...)
    "milMISVM",
    "milmiSVM",
    "milMISVMrbf",
    "milmiSVMrbf",
]
parser.add_argument(
    "--model",
    metavar="model",
    type=str,
    choices=valid_models,
    nargs="+",
    help="Model to plot (default: all)",
    required=False,
)

parser.add_argument(
    "--features",
    metavar="features",
    type=str,
    nargs="+",
    help="Only runs whose features contain ANY of these values ANYWHERE "
    "(e.g. 'GS' also matches IPC_ONLYCORTICALNETWORKS_GSbrain). Default: all.",
    required=False,
    default=None,
)

parser.add_argument(
    "--dimred",
    metavar="dimred",
    type=str,
    choices=["yes", "no"],
    help="Include, exclude, or ignore dimensionality reduction models",
    required=False,
    default=None
)

parser.add_argument(
    "--data",
    metavar="project_path",
    type=Path,
    help="Path to data",
    required=True,
)


parser.add_argument(
    "--cv",
    metavar="cv",
    type=str,
    choices=["loso", "kfold", "nosplit"],
    help="Cross Validation strategy to compute (choices: %(choices)s)",
    required=True,
)

parser.add_argument(
    "--since",
    metavar="since",
    type=str,
    help="Only runs whose scores file was written on/after this date "
    "(YYYY-MM-DD or 'YYYY-MM-DD HH:MM'), e.g. to leave out older runs of "
    "a previous pipeline version. Default: all.",
    required=False,
    default=None,
)

parser.add_argument(
    "--display",
    action="store_true",
    help="Open and show interactive html",
)

parser.add_argument(
    "--save",
    action="store_true",
    help="Save the interactive html",
)

args = parser.parse_args()

target_args = args.target
cv = args.cv
data_path = args.data
dimred = args.dimred
IS_DISPLAY = args.display
IS_SAVE = args.save
models = args.model
features = args.features
since = pd.Timestamp(args.since) if args.since else None

FAMILY_PREFIXES = ("IPC", "GRAPH", "GS", "DISTANCES")
# Parts of family names replaced by a short form (e.g. GRAPHipcnoLowOrder ->
# GRAPHipcnLO, GSbrain -> GSbr). Anything not listed is kept.
FAMILY_SHORT = {
    "DISTANCES": "DIS",
    "noLowOrder": "nLO",
    "noHighOrder": "nHO",
    "noAttLimb": "nAL",
    "brain": "br",
}
# Sub-features whose first CUT_LEN letters would be the same
SUB_SHORT = {
    "ONLYCORTICALNETWORKS": "ONLYCOR",
    "ONLYNETWORKS": "ONLYNET",
}
CUT_LEN = 3
METRIC_SEP = "+"
legend = {}


def short_family(token):
    for long_name, short_name in FAMILY_SHORT.items():
        token = token.replace(long_name, short_name)
    return token


def short_features(features):
    groups, family = {}, None
    for token in features.split("_"):
        if token.startswith(FAMILY_PREFIXES):
            family = short_family(token)
            groups.setdefault(family, [])
        elif family is not None:
            groups[family].append(SUB_SHORT.get(token, token[:CUT_LEN]))
    parts = [
        f"{fam}_{METRIC_SEP.join(subs)}" if subs else fam
        for fam, subs in groups.items()
    ]
    return METRIC_SEP.join(parts) or features
# %%
################################################
# Directories & Data
################################################
models_path = data_path / f"cv_{cv}"

window_start = args.window[0]
window_end = args.window[1]
window_str = f"{window_start}-{window_end}"

# features_suffix = "_".join(features_args) if features_args else None

out_path = data_path / "comparison"
out_path.mkdir(parents=True, exist_ok=True)

filename_pattern = "model-*"
filename_pattern += f"_target-{target_args}"
filename_pattern += f"_window-{window_start}-{window_end}"
filename_pattern += "_features-*"

filename_pattern += "_scores.csv"
scores = {}
i = 0


for model_file in sorted(models_path.glob(filename_pattern)):
    i += 1
    if dimred == "no" and "_dimred-" in str(model_file):
        continue
    if dimred == "yes" and "_dimred-" not in str(model_file):
        continue
    if since is not None and (
        pd.Timestamp.fromtimestamp(model_file.stat().st_mtime) < since
    ):
        continue
    # How the TRs of a trial were used, read from the file name so older
    # runs work too: TR (every TR a sample), agg-mean / agg-var (one row per
    # trial), mil-min / mil-max (embedded MIL), mil-MISVM... (instance MIL,
    # model-milMISVM). Older runs have agg-trial (= mean).
    agg_match = re.search(r"_agg-([^_]+)", model_file.name)
    mil_match = re.search(r"_mil-([^_]+)", model_file.name)
    inst_match = re.match(r"model-mil([^_]+)_", model_file.name)
    if agg_match:
        agg_label = f"agg-{agg_match.group(1)}"
    elif mil_match:
        agg_label = f"mil-{mil_match.group(1)}"
    elif inst_match:
        agg_label = f"mil-{inst_match.group(1)}"
    else:
        agg_label = "TR"
    # Decision threshold tuned for balanced accuracy (--tune-threshold)
    thr_label = " | thr-tuned" if "_thr-tuned" in model_file.name else ""
    # Older scores files have no "confounds" column, so read it from the name
    conf_match = re.search(r"_confounds-([^_]+)", model_file.name)
    conf_label = f"conf-{conf_match.group(1)}" if conf_match else "noconf"

    df = pd.read_csv(model_file, sep=";", index_col=0)
    full = df["features"].iloc[0]
    feats = base = short_features(full)
    n = 1
    while legend.get(feats, full) != full:  # same short label, DIFFERENT run
        n += 1  # (plot_scores would merge them into one group)
        feats = f"{base}#{n}"
    legend[feats] = full
    if models and df["model"].iloc[0] not in models:
        continue
    if features and not any(f in df["features"].iloc[0] for f in features):
        continue
    print(f"Loading model {i}: {model_file}")

    model_label = (
        f"{df['model'].iloc[0]} | {feats} | "
        f"{df['dimred'].iloc[0]} | {agg_label} | {conf_label}{thr_label}"
    )
    scores[model_file.stem] = df.assign(model=model_label, model_id=i)

################################################
# Best hyperparameters
################################################
# Each outer split runs its own search, so there is one best value per split.
# Values picked by few splits (grid) are shown as counts, values that differ
# in almost every split (optuna ranges) as median [min - max].


def parse_params(params_str):
    # Newer numpy writes floats as np.float64(0.1): keep only the number
    params_str = re.sub(r"np\.\w+\(([^()]*)\)", r"\1", params_str)
    return ast.literal_eval(params_str)


def summarize_values(values):
    values = pd.Series(values)
    n_splits = len(values)
    is_numeric = pd.api.types.is_numeric_dtype(values)
    if is_numeric and values.nunique() > 5:
        return (
            f"median {values.median():.3g} "
            f"[{values.min():.3g} - {values.max():.3g}]"
        )
    counts = values.value_counts()
    if is_numeric:
        counts = counts.sort_index()
    return ", ".join(
        f"{v:.3g} ({c}/{n_splits})" if is_numeric else f"{v} ({c}/{n_splits})"
        for v, c in counts.items()
    )


best_params_rows = []
for t_scores in scores.values():
    if "best_params" not in t_scores.columns:
        continue
    t_params = pd.DataFrame(
        [parse_params(p) for p in t_scores["best_params"].dropna()]
    )
    for t_param in t_params.columns:
        best_params_rows.append(
            {
                "model": t_scores["model"].iloc[0],
                "param": t_param,
                "n_splits": t_params[t_param].notna().sum(),
                "selected": summarize_values(t_params[t_param].dropna()),
            }
        )

if best_params_rows:
    best_params_df = pd.DataFrame(best_params_rows)
    with pd.option_context(
        "display.max_rows", None,
        "display.max_colwidth", None,
        "display.width", None,
    ):
        print("\nBest hyperparameters per outer split:")
        print(best_params_df.to_string(index=False))
else:
    best_params_df = None
    print("\nNo hyperparameter search in the loaded models.")

panel = plot_scores(*scores.values())

filename = filename_pattern.replace("*", "ALL")
filename = filename.replace(".csv","")
if models:
    filename += "_model-" + "-".join(models)
if features:
    filename += "_feature-" + "-".join(features)
if since is not None:
    filename += "_since-" + since.strftime("%Y%m%d")

if IS_SAVE:
    panel.save(out_path / f"{filename}.html")
    if best_params_df is not None:
        best_params_df.to_csv(
            out_path / f"{filename}_best_params.csv", sep=";", index=False
        )

if IS_DISPLAY:
    panel.show()

