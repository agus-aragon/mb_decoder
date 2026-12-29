#  %%
import re
import logging
import sys
import time
import zlib
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from datatable import fread
import joblib
from joblib import parallel_config
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    check_cv,
    StratifiedKFold,
    TunedThresholdClassifierCV,
)
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import BaggingClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.cluster import FeatureAgglomeration
import julearn
from julearn import run_cross_validation
from julearn.config import set_config
from julearn.model_selection import RepeatedContinuousStratifiedGroupKFold
from julearn.models import get_model
from julearn.pipeline import PipelineCreator
from julearn.utils.logging import configure_logging, logger, raise_error

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "lib"))
from nimrls.ml import LinearSVCHeuristicC, LogisticRegressionHeuristicC

# set_config("disable_x_verbose", True)
# set_config("disable_xtypes_verbose", True)
# set_config("disable_xtypes_check", True)
# set_config("disable_x_check", True)
set_config("enable_auto_escape_parenthesis", False)


# %%
################################################
# Argument parsing
################################################
start_time = time.time()

parser = ArgumentParser(description="Run the predictive models.")

valid_targets = [
    "BlankvsMS",
    "BlankvsSleep",
    "BlankvsALL",
    "ALLvsSleep",
    "BlankvsThought",
    "BlankvsSensation",
]  # TODO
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
    "lda",
    "baglogit",
]
parser.add_argument(
    "--model",
    metavar="model",
    type=str,
    choices=valid_models,
    help="Model to use",
    required=True,
)

valid_features = [  # TODO
    "IPC",
    "IPC_DEFAULT",
    "IPC_VIS",
    "IPC_CONT",
    "IPC_DORSATTN",
    "IPC_LIMBIC",
    "IPC_SALVENTATTN",
    "IPC_SOMMOT",
    "IPC_SUBCORTEX",
    "IPC_INTERNETWORK",
    "IPC_ONLYCORTICALNETWORKS",
    "IPC_ONLYNETWORKS",
    "IPCgsr",
    "IPCgsr_DEFAULT",
    "IPCgsr_VIS",
    "IPCgsr_CONT",
    "IPCgsr_DORSATTN",
    "IPCgsr_LIMBIC",
    "IPCgsr_SALVENTATTN",
    "IPCgsr_SOMMOT",
    "IPCgsr_SUBCORTEX",
    "IPCgsr_INTERNETWORK",
    "IPCgsr_ONLYCORTICALNETWORKS",
    "IPCgsr_ONLYNETWORKS",
    "IPCnoHighOrder",
    "IPCnoHighOrder_VIS",
    "IPCnoHighOrder_SOMMOT",
    "IPCnoHighOrder_SUBCORTEX",
    "IPCnoHighOrder_INTERNETWORK",
    "IPCnoHighOrder_ONLYCORTICALNETWORKS",
    "IPCnoHighOrder_ONLYNETWORKS",
    "IPCnoLowOrdernoAttLimb",
    "IPCnoLowOrdernoAttLimb_DEFAULT",
    "IPCnoLowOrdernoAttLimb_CONT",
    "IPCnoLowOrdernoAttLimb_INTERNETWORK",
    "IPCnoLowOrdernoAttLimb_ONLYCORTICALNETWORKS",
    "IPCnoLowOrdernoAttLimbnoGSR",
    "IPCnoLowOrdernoAttLimbnoGSR_DEFAULT",
    "IPCnoLowOrdernoAttLimbnoGSR_CONT",
    "IPCnoLowOrdernoAttLimbnoGSR_INTERNETWORK",
    "IPCnoLowOrdernoAttLimbnoGSR_ONLYCORTICALNETWORKS",
    "IPCnoLowOrder",
    "IPCnoLowOrder_DEFAULT",
    "IPCnoLowOrder_CONT",
    "IPCnoLowOrder_DORSATTN",
    "IPCnoLowOrder_LIMBIC",
    "IPCnoLowOrder_SALVENTATTN",
    "IPCnoLowOrder_INTERNETWORK",
    "IPCnoLowOrder_ONLYCORTICALNETWORKS",
    # IPCnoLowOrder without global signal regression
    # (02_markers/IPC/01_compute_IPC_noLowOrder.yaml)
    "IPCnoLowOrdernoGSR",
    "IPCnoLowOrdernoGSR_DEFAULT",
    "IPCnoLowOrdernoGSR_CONT",
    "IPCnoLowOrdernoGSR_DORSATTN",
    "IPCnoLowOrdernoGSR_LIMBIC",
    "IPCnoLowOrdernoGSR_SALVENTATTN",
    "IPCnoLowOrdernoGSR_INTERNETWORK",
    "IPCnoLowOrdernoGSR_ONLYCORTICALNETWORKS",
    # Default + Cont only, without global signal regression
    # (02_markers/IPC/01_compute_IPC_noLowOrdernoAttLimb.yaml)
    "IPCnoLowOrdernoAttLimbnoGSR",
    "IPCnoLowOrdernoAttLimbnoGSR_DEFAULT",
    "IPCnoLowOrdernoAttLimbnoGSR_CONT",
    "IPCnoLowOrdernoAttLimbnoGSR_INTERNETWORK",
    "IPCnoLowOrdernoAttLimbnoGSR_ONLYCORTICALNETWORKS",
    "DISTANCES",
    "DISTANCES_distance",
    "DISTANCES_cluster_assignments",
    "GSgm",
    "GSgm_mean",
    "GSgm_power",
    "GSgm_derivative",
    "GSwm",
    "GSwm_mean",
    "GSwm_power",
    "GSwm_derivative",
    "GScsf",
    "GScsf_mean",
    "GScsf_power",
    "GScsf_derivative",
    "GSbrain",
    "GSbrain_mean",
    "GSbrain_power",
    "GSbrain_derivative",
    "SUBJECT",
    "DISTANCEPARCELLED",
    "DISTANCEPARCELLED_DEFAULT",
    "DISTANCEPARCELLED_VIS",
    "DISTANCEPARCELLED_CONT",
    "DISTANCEPARCELLED_DORSATTN",
    "DISTANCEPARCELLED_LIMBIC",
    "DISTANCEPARCELLED_SALVENTATTN",
    "DISTANCEPARCELLED_SOMMOT",
    "BOLD",
    "BOLD_DEFAULT",
    "BOLD_VIS",
    "BOLD_CONT",
    "BOLD_DORSATTN",
    "BOLD_LIMBIC",
    "BOLD_SALVENTATTN",
    "BOLD_SOMMOT",
    "BOLD_SUBCORTEX",
    # 42 spheres of Demertzi et al. (2019), Table S2
    # (02_markers/BOLD/01_compute_BOLD_spheres.yaml)
    "BOLDspheres",
    "BOLDspheres_DEFAULT",
    "BOLDspheres_FRONTOPARIETAL",
    "BOLDspheres_SALIENCE",
    "BOLDspheres_AUDITORY",
    "BOLDspheres_SENSORIMOTOR",
    "BOLDspheres_VISUAL",
    # root sum of squares of the edge time series: whole-brain co-fluctuation
    # per TR, 1 feature (02_markers/RSS/01_compute_RSS.yaml)
    "RSS",
    # sliding window FC (02_markers/dFC): 20 s windows ending at each TR, and
    # one 15 s window per trial ending at the probe (static, 1 TR per trial)
    "dFC20",
    "dFC20noLowOrder",
    "dFC15static",
    "dFC15staticnoLowOrder",
    "LEIDA",
    "LEIDA_DEFAULT",
    "LEIDA_VIS",
    "LEIDA_CONT",
    "LEIDA_DORSATTN",
    "LEIDA_LIMBIC",
    "LEIDA_SALVENTATTN",
    "LEIDA_SOMMOT",
    "LEIDA_SUBCORTEX",
    "LEIDA_ONLYCORTICALNETWORKS",
    "LEIDA_ONLYNETWORKS",
]
graph_families = [
    "GRAPHipc",
    "GRAPHipcgsr",
    "GRAPHipcnoHighOrder",
    "GRAPHipcnoLowOrder",
    "GRAPHipcnoLowOrdernoAttLimb",
]
graph_families += [f"{family}sum" for family in graph_families]
graph_metrics = [
    # no threshold
    "STRENGTHSUNDSIGN",
    "COMMUNITYLOUVAIN",
    "STRENGTHSUND",
    "CLUSTERINGCOEFWU",
    "EIGENVECTORCENTRALITYUND",
    "ASSORTATIVITYWEI",
    # thresholded (p = 0.2 -> P02)  # modify if defaults are not used
    "DEGREESUNDP02",
    "EFFICIENCYWEIP02",
    "TRANSITIVITYWUP02",
    "BETWEENNESSWEIP02",
    "DENSITYUNDSIGN",
    # "EDGEBETWEENNESSWEIP02",
    "DISTANCEWEIP02",
    # rich club (p = 0.2, klevel = 10)  # modify if defaults are not used
    "RICHCLUBWUP02K10",
]
valid_features += graph_families
# Distances to k-means centroids of ALL subjects (same script, DISTANCESALL*):
# for the final model (--cv nosplit) only; in LOSO / kfold the centroids have
# seen the test subjects.
valid_features += [
    f"DISTANCESALL{variant}"
    for variant in ["", "gsr", "noHighOrder", "noLowOrder", "noLowOrdernoGSR",
                    "noLowOrdernoAttLimb", "noLowOrdernoAttLimbnoGSR"]
]
# Fold-specific distances (02_markers/distances/03_compute_distances_loso.py):
# one copy of every TR per LOSO fold (column fold_subject), with k-means
# centroids fitted without the fold's held-out subject. Only with --cv loso.
valid_features += [
    f"DISTANCESLOSO{variant}"
    for variant in ["", "gsr", "noHighOrder", "noLowOrder", "noLowOrdernoGSR",
                    "noLowOrdernoAttLimb", "noLowOrdernoAttLimbnoGSR"]
]
valid_features += [
    f"{family}_{metric}"
    for family in graph_families
    for metric in graph_metrics
]
parser.add_argument(
    "--feature",
    metavar="feature",
    type=str,
    choices=valid_features,
    nargs="+",
    help="Features to use (METRIC_subtype (eg., IPC or IPC_DMN))",
    required=True,
)

valid_dimred = [
    "pca",
    "pca95",
    "pca90",
    "pca85",
    "pca80",
    "selectkbest10",
    "selectkbest20",
    "selectkbest50",
    "cbpm",
    "sfm_lasso",
    # one value per X type per TR: mean / variance over the type's columns
    # (types split by network, see "Network types" below)
    "netmean",
    "netvar",
]
parser.add_argument(
    "--dimred",
    metavar="dimred",
    type=str,
    choices=valid_dimred,
    help="Optional dimensionality reduction method (eg., pca95)",
    required=False,
    default=None,
    nargs="*",
)

parser.add_argument(
    "--data",
    metavar="project_path",
    type=Path,
    help="Path to data",
    required=True,
)

parser.add_argument(
    "--out-path",
    metavar="out-path",
    type=Path,
    help="Path to store results",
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
    "--debug",
    action="store_true",
    help="Run a fast sanity-check pass with less subjects.",
)

parser.add_argument(
    "--mil",
    metavar="mil",
    type=str,
    choices=["min", "max", "MISVM", "miSVM", "MISVMrbf", "miSVMrbf"],
    default=None,
    help=(
        "Multiple instance learning (bag = trial, instances = TRs). "
        "'min'/'max': each trial is collapsed into one row with the min/max "
        "of its TRs before the pipeline, then any --model is used "
        "(embedded space). "
        "'MISVM'/'miSVM': instance-space classifiers from misvm with a "
        "linear kernel, --model is ignored. 'MISVMrbf'/'miSVMrbf': the same "
        "with an rbf kernel (grid over C and gamma). "
        "Cannot be used together with --aggregate."
    ),
)

parser.add_argument(
    "--aggregate",
    metavar="aggregate",
    type=str,
    choices=["mean", "var"],
    default=None,
    help=(
        "Collapse TRs of each trial into one row BEFORE the pipeline. "
        "'mean': average across TRs (IS Collective). "
        "'var': variance across TRs (bag instability). "
        "Cannot be used together with --MIL."
    ),
)

parser.add_argument(
    "--confounds",
    metavar="confounds",
    type=str,
    choices=["subject"],
    default=None,
    help="Confounds to regress out of the features in each training fold "
    "(subject: one-hot subject columns, removes each subject's mean). "
    "Default: no confound removal.",
)

parser.add_argument(
    "--tune-threshold",
    action="store_true",
    help="Wrap the model in TunedThresholdClassifierCV: an inner CV picks "
    "the decision threshold that maximizes balanced accuracy. AUC does not "
    "change, only the predicted labels (BA, recall, f1...). About 6x slower. "
    "Default: off (the model's own threshold, with class_weight='balanced').",
)

parser.add_argument(
    "--full_recording",
    "--full-recording",
    action="store_true",
    help="Only with --cv loso. After the CV, each fold's model also predicts "
    "every TR of its left-out subject (all trials, all seconds to probe, also "
    "the trials whose label is not in --target), saved in "
    "*_fullrecording_predictions.csv. The scores are not changed: they are "
    "still computed only on the TRs inside --window with a --target label.",
)

parser.add_argument(
    "--permute",
    type=int,
    default=None,
    metavar="SEED",
    help="Permutation test (null model): shuffle the labels between the "
    "trials of each subject (all TRs of a trial keep one label, every subject "
    "keeps its number of trials per label) with this seed, after the window "
    "and --target filters. The same seed gives the same shuffle for any "
    "--feature, so the base models of an ensemble share it. Outputs get "
    "_perm-SEED; no final model is fitted or saved. Not with --full_recording "
    "or --cv nosplit.",
)

parser.add_argument(
    "--n_jobs",
    "--n-jobs",
    type=int,
    default=32,
    help="Parallel worker processes of the slow models: the inner grid "
    "search (e.g. gsxgbes) or, for --mil MISVM / miSVM, the outer CV folds. "
    "Each worker holds its own copy of the data. Default: 32.",
)

args = parser.parse_args()

N_REPEATS = 5
N_SPLITS = 5
# Parallel workers for the inner grid search of the slow models (eg., gsxgbes)
# and the outer folds of instance-space MIL (--n_jobs)
N_JOBS_SEARCH = args.n_jobs
DEBUG_N_SUBJECTS = 5
DEBUG_N_OPTUNA_TRIALS = 3

target_args = args.target
model_name = args.model
features_args = args.feature
cv = args.cv
dimred = args.dimred[0] if args.dimred is not None else None
data_path = args.data
out_path = args.out_path
mil = args.mil
IS_DEBUG_TEST = args.debug
aggregate = args.aggregate
confounds = args.confounds
TUNE_THRESHOLD = args.tune_threshold
FULL_RECORDING = args.full_recording
PERMUTE = args.permute

# %%
################################################
# Directories & Data
################################################

window_start = args.window[0]
window_end = args.window[1]

features_suffix = "_".join(features_args)
dimred_suffix = f"_dimred-{dimred}" if dimred else ""
aggregate_suffix = f"_agg-{aggregate}" if aggregate else ""
confounds_suffix = f"_confounds-{confounds}" if confounds else ""
# Instance MIL (MISVM, miSVM...) is already in the model name
# (model-milMISVM), so only the embedded min / max get a suffix
mil_suffix = f"_mil-{mil}" if mil in ["min", "max"] else ""
threshold_suffix = "_thr-tuned" if TUNE_THRESHOLD else ""
perm_suffix = f"_perm-{PERMUTE}" if PERMUTE is not None else ""

# min/max: trials collapsed to one row before the pipeline (embedded space)
# MI-SVM / mi-SVM: replace the --model classifier (instance space)
MIL_EMBEDDED_METHODS = ["min", "max"]
MIL_INSTANCE_METHODS = ["MISVM", "miSVM", "MISVMrbf", "miSVMrbf"]
if mil in MIL_INSTANCE_METHODS:
    model_name = f"mil{mil}"

filename_path = f"cv_{cv}"
filename_suffix = (
    f"model-{model_name}_"
    f"target-{target_args}_"
    f"window-{window_start}-{window_end}_"
    f"features-{features_suffix}"
    f"{dimred_suffix}"
    f"{aggregate_suffix}"
    f"{confounds_suffix}"
    f"{mil_suffix}"
    f"{threshold_suffix}"
    f"{perm_suffix}"
)

out_path = out_path / filename_path
out_path.mkdir(parents=True, exist_ok=True)

log_file = out_path / f"{filename_suffix}_log.log"
julearn.utils.configure_logging(level="INFO", fname=log_file, overwrite=False)

lh = logging.StreamHandler(sys.stdout)
output_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
formatter = logging.Formatter(fmt=output_format)
lh.setFormatter(formatter)  # set formatter
logger.setLevel("INFO")  # set level
logger.addHandler(lh)  # set handler
logger.info(f"Output filename path: {out_path}")
logger.info(f"Output filename suffix: {filename_suffix}")


## Validation of arguments
if not data_path.exists():
    raise_error(f"Data path '{data_path}' does not exist.")
if not data_path.is_dir():
    raise_error(f"Data path '{data_path}' is not a directory.")

logger.info(f"Target (args): {target_args}")

target_classes = target_args.split("vs")
pos_labels = target_classes[0]
logger.info(f"Target classes: {target_classes} | Positive label: {pos_labels}")

if window_start >= window_end:
    raise_error(
        f"Invalid window: start ({window_start}) must be less than end ({window_end})."
    )
else:
    logger.info(f"Window: {window_start} to {window_end} seconds")

logger.info(f"Model: {model_name}")
logger.info(f"Features: {features_args}")
logger.info(f"Dimensionality Reduction: {dimred if dimred else 'None'}")
logger.info(f"Cross-Validation: {cv if cv else 'None'}")
logger.info(f"Confounds: {confounds if confounds else 'None'}")
logger.info(f"Tune decision threshold (balanced accuracy): {TUNE_THRESHOLD}")
logger.info(f"MIL: {mil if mil else 'None'}")

# MIL needs the TRs of each trial (the instances of the bag)
if mil is not None and aggregate is not None:
    raise_error(
        "--mil cannot be used with --aggregate: MIL needs the TRs of each "
        "trial as the instances of the bag."
    )
if mil in MIL_INSTANCE_METHODS:
    logger.warning(
        f"--mil {mil} is the classifier: --model {args.model} is ignored."
    )

# The subject columns of a left-out subject are all 0, so the confound model
# removes nothing subject-specific from the test fold
if confounds == "subject" and cv == "loso":
    raise_error(
        "--confounds subject does not work with --cv loso: the test subject "
        "is not in the training fold."
    )

logger.info(f"Full recording predictions: {FULL_RECORDING}")
# --full_recording predicts every TR of the left-out subject with the model
# of its fold. It needs one row per TR (no trial-level rows or bags), and the
# left-out subject must not be in the training fold (only loso).
if FULL_RECORDING:
    if cv != "loso":
        raise_error(
            "--full_recording only works with --cv loso: with kfold / "
            "nosplit the other TRs of the subject are in the training fold."
        )
    if aggregate is not None:
        raise_error(
            "--full_recording cannot be used with --aggregate: there is one "
            "row per trial, not per TR."
        )
    # MISVM / miSVM are fitted on bags but score instances, so every TR can
    # be predicted on its own (see the full recording predictions below)
    if mil in MIL_EMBEDDED_METHODS:
        raise_error(
            "--full_recording cannot be used with --mil min/max: they give "
            "one row per trial, not per TR."
        )
    static_features = [f for f in features_args if f.startswith("dFC15static")]
    if static_features:
        raise_error(
            f"--full_recording cannot be used with {static_features}: they "
            "have one TR per trial, not the full recording."
        )

if PERMUTE is not None and (FULL_RECORDING or cv == "nosplit"):
    raise_error(
        "--permute needs --cv loso or kfold (a null of the test scores) and "
        "cannot be used with --full_recording."
    )

if IS_DEBUG_TEST:
    logger.warning(
        "Running in --debug mode: data is subsampled and outputs are "
        "prefixed with DEBUG_."
    )
##


## Read features
TASK_COLS = [
    "n_trial",
    "event",
    "seconds_to_probe",
    "response_prompt",
    "rt_prompt",
    "response_arousal",
    "rt_arousal",
    # fold-specific features (DISTANCESLOSO*): held-out subject of the fold
    "fold_subject",
]

df = None
read_features = []
for this_feature in features_args:
    if "_" in this_feature:
        this_feature = this_feature.split("_")[0]
    if this_feature in read_features:
        continue
    logger.info(f"Loading feature: {this_feature}")
    t_df = fread(data_path / f"{this_feature}.jay")
    t_df = t_df.to_pandas().set_index(["subject", "timepoint"])
    col_rename = {
        col: f"{this_feature}_{col}"
        for col in t_df.columns
        if col not in TASK_COLS
    }
    t_df = t_df.rename(columns=col_rename)
    if df is None:
        df = t_df
    else:
        columns_to_merge = [
            col for col in t_df.columns if col not in df.columns
        ]
        df = df.join(t_df[columns_to_merge], how="inner")
    read_features.append(this_feature)

# Connectivity files (IPC*) contain the connection of each region with itself
# (e.g. IPC_DEFAULT_LH_Default_1~LH_Default_1), which is always 1. Constant
# columns add nothing to any model, but they would dilute --dimred netmean /
# netvar (more for small networks), so they are dropped here.
self_edges = [
    c for c in df.columns
    if c.count("~") == 1 and c.split("~")[0].endswith("_" + c.split("~")[1])
]
if self_edges:
    df = df.drop(columns=self_edges)
    logger.info(f"Dropped {len(self_edges)} self-connection columns (always 1)")

# TODO: fix the logic so no matter which labels,
# only relevant subjects are kept.
has_target = (
    df["response_prompt"].eq("Blank").groupby(level="subject").transform("any")
)
df = df[has_target]

# Log info
logger.info(
    f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns, "
    f"{df.index.get_level_values('subject').nunique()} subjects"
)

kept_subjects = df.index.get_level_values("subject").unique()
logger.info(
    f"Keeping {len(kept_subjects)} subject(s) with target '{pos_labels}'"
)

if IS_DEBUG_TEST:
    rng = np.random.RandomState(42)
    all_subjects = df.index.get_level_values("subject").unique()
    debug_subjects = rng.choice(
        all_subjects, size=DEBUG_N_SUBJECTS, replace=False
    )
    df = df[df.index.get_level_values("subject").isin(debug_subjects)]
    logger.info(
        f"DEBUG: kept {DEBUG_N_SUBJECTS} subjects -> {df.shape[0]} rows"
    )

# Fold-specific features (DISTANCESLOSO*): every TR is there once per LOSO
# fold (fold_subject = the fold's held-out subject). Fold s trains on the rows
# with fold_subject == s of the other subjects and tests on the rows of s, so
# the features of the fold never used the held-out subject. Other feature
# families joined above are copied to every fold copy of the TR.
FOLD_FEATURES = "fold_subject" in df.columns
if FOLD_FEATURES:
    fold_incompatible = {
        "--cv loso": cv != "loso",
        "--aggregate": bool(aggregate),
        "--mil": bool(mil),
    }
    bad = [k for k, v in fold_incompatible.items() if v]
    if bad:
        raise_error(
            f"Fold-specific features (fold_subject column) need --cv loso and "
            f"cannot be used with --aggregate or --mil. Check: {bad}"
        )
    kept = df.index.get_level_values("subject").unique()
    df = df[df["fold_subject"].isin(kept)]
    logger.info(
        f"Fold-specific features: {df['fold_subject'].nunique()} folds, "
        f"{df.shape[0]} rows (each TR once per fold)"
    )
###################################################
# Data filtering based on window and target classes
###################################################
# Define length of events based on pre-defined window
logger.info(
    f"Filtering data based on window: {window_start} to {window_end} seconds"
)
# All TRs of the kept subjects, before the window and label filters (for
# --full_recording). The filters below make new frames, so no copy is needed.
df_full = df if FULL_RECORDING else None
window_mask = (df["seconds_to_probe"] >= window_start) & (
    df["seconds_to_probe"] <= window_end
)
df = df[window_mask]

logger.info(
    f"Filtered data: {df.shape[0]} rows, {df.shape[1]} columns, "
    f"{df.index.get_level_values('subject').nunique()} subjects"
)
# Define target based on the target categories
target_labels = []
for t_target in target_classes:
    if t_target == "Blank":
        target_labels.append("Blank")
    elif t_target == "Sleep":
        target_labels.append("Sleep")
    elif t_target == "Sensation":
        target_labels.append("Sensation")
    elif t_target == "Thought":
        target_labels.append("Thought")
    elif t_target == "MS":
        target_labels.append("Sensation")
        target_labels.append("Thought")
    elif t_target in ["NoBlank", "ALL"]:
        # ALL = every other report (e.g. BlankvsALL: Blank vs Sensation +
        # Thought + Sleep)
        target_labels.append("Sensation")
        target_labels.append("Thought")
        target_labels.append("Sleep")

logger.info(f"Target labels: {target_labels}")
# Filter the dataframe to only include the target labels
df = df[df["response_prompt"].isin(target_labels)]

# --permute: shuffle the labels between the trials of each subject. Trials
# sorted by n_trial and a generator seeded by (seed, subject), so the same
# trials get the same shuffle whatever the features (fold copies of a TR
# too, they share subject and n_trial).
if PERMUTE is not None:
    trials = (df.reset_index().groupby(["subject", "n_trial"])["response_prompt"]
              .first().sort_index())
    shuffled = []
    for subject, t in trials.groupby(level="subject"):
        rng = np.random.default_rng([PERMUTE, zlib.crc32(subject.encode())])
        shuffled.append(pd.Series(rng.permutation(t.to_numpy()), index=t.index))
    shuffled = pd.concat(shuffled)
    keys = pd.MultiIndex.from_arrays(
        [df.index.get_level_values("subject"), df["n_trial"]])
    df["response_prompt"] = shuffled.reindex(keys).to_numpy()
    logger.info(
        f"PERMUTATION seed {PERMUTE}: labels shuffled between the trials of "
        f"each subject ({len(trials)} trials, "
        f"{(shuffled != trials).mean():.0%} changed label)"
    )

# Log info
counts = df.groupby(["subject", "n_trial"]).size()
logger.info(
    f"Filtered data: {df.shape[0]} rows, {df.shape[1]} columns, "
    f"Target Window: {window_start}s - {window_end}s | Total Obs: {len(df)} | "
    f"Avg TRs/Trial: {counts.mean():.2f} | {counts.value_counts().to_dict()}"
)
# Aggregate TRs of the trial into 1 value (if specified). --mil min/max
# (embedded space) also collapses each trial (bag) into one row here, so no
# TR is duplicated and the CV / scores are per trial, as with --aggregate.

# The difference is that --aggregate collapses all TR into one, while min/max
# choses the min or max from all the TR (no agregation and actual values).

if aggregate or mil in MIL_EMBEDDED_METHODS:
    keys = ["subject", "n_trial"]

    feature_cols = [c for c in df.columns if c not in TASK_COLS]
    first_cols = [
        c
        for c in TASK_COLS
        if c in df.columns and c not in ("n_trial", "seconds_to_probe")
    ]
    n_trs = len(df)
    grouped = df.groupby(keys)
    if aggregate == "mean":
        df_agg = grouped[feature_cols].mean().join(grouped[first_cols].first())
    elif aggregate == "var":
        df_agg = grouped[feature_cols].var().join(grouped[first_cols].first())
    elif mil in MIL_EMBEDDED_METHODS:
        from ml.mil import embed_bags

        df_agg = embed_bags(df, mil, keys, feature_cols, first_cols)

    df = df_agg.reset_index("n_trial")
    logger.info(
        f"Aggregated per trial ({aggregate or f'mil-{mil}'}): "
        f"{n_trs} TRs -> {len(df)} samples "
        f"({df.index.nunique()} subjects)"
    )


target1_freq = df["response_prompt"].value_counts()[pos_labels]
target0_freq = df["response_prompt"].value_counts().sum() - target1_freq
logger.info(
    f"Target {pos_labels}: {target1_freq} observations "
    f"- {round(target1_freq / len(df) * 100, 2)}%"
    f" | Other {target_classes[1]}: {target0_freq} observations "
)

################################################
# Feature Selection
################################################
X = []
X_types = {}

for t_feature in features_args:
    t_subfeature = None
    if "_" in t_feature:
        feature_splits = t_feature.split("_")
        t_feature = feature_splits[0]
        t_subfeature = feature_splits[1]

    # Using all features from that feature family
    if t_subfeature is None:
        X.append(f"{t_feature}_.*")

        # TODO: add subfeature type logic here
        # For now, we just use the feature family as the type
        X_types[t_feature] = [f"{t_feature}_.*"]

    # Loading only some subfeatures from that feature family
    else:
        if t_subfeature in [
            "DEFAULT",
            "VIS",
            "CONT",
            "DORSATTN",
            "LIMBIC",
            "SALVENTATTN",
            "SOMMOT",
            "SUBCORTEX",
            "INTERNETWORK",
            # networks of the Demertzi et al. (2019) spheres (BOLDspheres)
            "FRONTOPARIETAL",
            "SALIENCE",
            "AUDITORY",
            "SENSORIMOTOR",
            "VISUAL",
        ]:
            X.append(f"{t_feature}_{t_subfeature}_.*")
            if t_feature not in X_types:
                X_types[t_feature] = []
            X_types[f"{t_feature}"].extend([f"{t_feature}_{t_subfeature}_.*"])
        elif t_subfeature == "ONLYCORTICALNETWORKS":
            X.append(
                f"{t_feature}_(DEFAULT|VIS|CONT|DORSATTN|LIMBIC|SALVENTATTN|SOMMOT)_.*"
            )
            if t_feature not in X_types:
                X_types[t_feature] = []
            X_types[f"{t_feature}"].extend(
                [
                    f"{t_feature}_(DEFAULT|VIS|CONT|DORSATTN|LIMBIC|SALVENTATTN|SOMMOT)_.*"
                ]
            )
        elif t_subfeature == "ONLYNETWORKS":
            X.append(
                f"{t_feature}_(DEFAULT|VIS|CONT|DORSATTN|LIMBIC|SALVENTATTN|SOMMOT|SUBCORTEX)_.*"
            )
            if t_feature not in X_types:
                X_types[t_feature] = []
            X_types[f"{t_feature}"].extend(
                [
                    f"{t_feature}_(DEFAULT|VIS|CONT|DORSATTN|LIMBIC|SALVENTATTN|SOMMOT|SUBCORTEX)_.*"
                ]
            )
        elif t_subfeature in ["mean", "power", "derivative"]:
            if t_feature == "GSgm":
                t_feature_expand = "global_signal"
            elif t_feature == "GSwm":
                t_feature_expand = "white_matter"
            elif t_feature == "GScsf":
                t_feature_expand = "csf"
            X.append(f"{t_feature_expand}_{t_subfeature.lower()}.*")
            if t_feature_expand not in X_types:
                X_types[t_feature_expand] = []
            X_types[f"{t_feature_expand}"].extend(
                [f"{t_feature_expand}_{t_subfeature.lower()}.*"]
            )
        elif t_subfeature in ["distance", "cluster_assignments"]:
            X.append(f"{t_feature}_{t_subfeature.lower()}.*")
            if t_feature not in X_types:
                X_types[t_feature] = []
            X_types[f"{t_feature}"].extend(
                [f"{t_feature}_{t_subfeature.lower()}.*"]
            )
        elif t_subfeature in graph_metrics:
            X.append(f"{t_feature}_{t_subfeature}_.*")
            if t_feature not in X_types:
                X_types[t_feature] = []
            X_types[f"{t_feature}"].extend([f"{t_feature}_{t_subfeature}_.*"])

################################################
# Network types (only for --dimred netmean / netvar)
################################################
# Each family is split into one X type per network found in its column
# names: within-network columns ({family}_{NETWORK}_..., e.g. IPC_DEFAULT_ or
# BOLD_DEFAULT_) and, for connectivity, between-network pairs
# ({family}_INTERNETWORK_{A}_{B}_..., e.g. IPC_INTERNETWORK_Cont_Default_).
# A family without network names (e.g. DISTANCES, GRAPH) stays one type.
# Every type with more than one column is then averaged (netmean) or its
# variance across columns is taken (netvar), giving one value per type per TR.
NETWORK_DIMRED = ["netmean", "netvar"]
NETWORK_NAMES = [
    # Schaefer 7 networks + Tian subcortex (SUBCORTEX; SUBCORTICAL in BOLD.jay
    # files joined before 2026-11-25)
    "DEFAULT",
    "VIS",
    "CONT",
    "DORSATTN",
    "LIMBIC",
    "SALVENTATTN",
    "SOMMOT",
    "SUBCORTEX",
    "SUBCORTICAL",
    # Demertzi et al. (2019) spheres (01_compute_BOLD_spheres.yaml)
    "FRONTOPARIETAL",
    "SALIENCE",
    "AUDITORY",
    "SENSORIMOTOR",
    "VISUAL",
]
pooled_types = []  # types reduced to one value by netmean / netvar
if dimred in NETWORK_DIMRED:
    net_regex = "|".join(NETWORK_NAMES)
    splix_full_types = {}
    for t_type, t_patterns in X_types.items():
        t_cols = [
            c for c in df.columns
            if any(re.fullmatch(p, c) for p in t_patterns)
        ]
        groups = {}
        for col in t_cols:
            match = re.match(
                rf"{re.escape(t_type)}_"
                rf"(INTERNETWORK_[A-Za-z]+_[A-Za-z]+|{net_regex})_",
                col,
            )
            groups.setdefault(match.group(1) if match else None, []).append(
                col
            )
        for group, cols in groups.items():
            if group is None:
                # columns without a network name: the family type itself
                new_type = t_type
                splix_full_types[new_type] = (
                    t_patterns
                    if len(groups) == 1
                    else [re.escape(c) for c in cols]
                )
            else:
                new_type = f"{t_type}_{group}"
                splix_full_types[new_type] = [
                    rf"{re.escape(t_type)}_{group}_.*"
                ]
            if len(cols) > 1:
                pooled_types.append(new_type)
            logger.info(
                f"Network type {new_type}: {len(cols)} columns"
                + (" -> 1" if len(cols) > 1 else " (kept as is)")
            )
    X_types = splix_full_types

# Feature types only (before adding the bag / confound columns)
feature_types = list(X_types.keys())

################################################
# Multiple instance learning (optional)
################################################
# Instance space (MISVM / miSVM): bag = trial (subject + n_trial). The bag
# ID is passed as an X column of type "bag" so the classifier can group the
# TRs inside the pipeline. (min/max were already collapsed per trial above.)
if mil in MIL_INSTANCE_METHODS:
    df["mil_bag"] = df.groupby(["subject", "n_trial"]).ngroup()
    X.append("mil_bag")
    X_types["bag"] = ["mil_bag"]
    logger.info(f"MIL: {df['mil_bag'].nunique()} bags (trials)")

################################################
# General pipeline (applicable to any models)
################################################

# Instance-space MIL: the bag column has to reach the classifier, so the
# preprocessing steps only apply to the feature types (the bag column is
# passed through unchanged).
creator = PipelineCreator(
    problem_type="classification",
    apply_to=feature_types if mil in MIL_INSTANCE_METHODS else "*",
)

# Regress the confounds out of every feature type before z-scoring. The
# confound model is fitted on the training fold only, and the confound
# columns are dropped afterwards (keep_confounds=False).
if confounds is not None:
    creator.add(
        "confound_removal",
        apply_to=feature_types,
        confounds="confound",
    )
creator.add("zscore")

scoring = [
    "balanced_accuracy",
    "f1",
    "f1_macro",
    "average_precision",
    "roc_auc",
    "matthews_corrcoef",
    "recall",
    "recall_macro",
    "precision",
    "precision_macro",
]


################################################
# Feature dimensionality reduction (optional)
################################################
# PCA and SelectKBest are applied to each feature type (family) separately:
# one step per type, e.g. --feature IPCnoLowOrder GRAPHipc gives one PCA on
# the IPCnoLowOrder columns and another one on the GRAPHipc columns.
# Subfeatures of the same family (e.g. GRAPHipc_X GRAPHipc_Y) share one type,
# so they stay together. With a single family this is the same as before.
# For selectkbest, k is per family (a family with fewer than k columns keeps
# all of them, sklearn only warns). cbpm and sfm_lasso still use all
# features together.
per_type_dimred = {
    "pca": ("pca", {}),
    "pca95": ("pca", {"n_components": 0.95}),
    "pca90": ("pca", {"n_components": 0.90}),
    "pca85": ("pca", {"n_components": 0.85}),
    "pca80": ("pca", {"n_components": 0.80}),
    "selectkbest10": ("select_k", {"k": 10}),
    "selectkbest20": ("select_k", {"k": 20}),
    "selectkbest50": ("select_k", {"k": 50}),
}
if dimred in per_type_dimred:
    step, step_params = per_type_dimred[dimred]
    for t_type in feature_types:
        creator.add(step, apply_to=t_type, **step_params)
    logger.info(f"Dimred {dimred}: one {step} step per type {feature_types}")
elif dimred in NETWORK_DIMRED:
    # FeatureAgglomeration with one cluster pools all columns of a type with
    # pooling_func (per TR, nothing is learned from the labels). The inputs
    # were z-scored above (per column, on the training fold), so this is the
    # mean / variance of the standardized columns. The pooled values are
    # z-scored again so all features have the same scale for the model.
    pooling_func = np.mean if dimred == "netmean" else np.var
    for t_type in pooled_types:
        creator.add(
            FeatureAgglomeration(n_clusters=1, pooling_func=pooling_func),
            apply_to=t_type,
            name=f"{dimred}_{t_type}",
        )
    # pooled outputs get julearn's default type "continuous"
    creator.add("zscore", apply_to=[*feature_types, "continuous"])
    logger.info(
        f"Dimred {dimred}: {len(pooled_types)} pooled types, "
        f"{len(feature_types) - len(pooled_types)} single-column types kept"
    )
elif dimred == "cbpm":
    creator.add(
        "cbpm",
        significance_threshold=0.05,
        corr_sign="posneg",
    )
elif dimred == "sfm_lasso":
    selector = SelectFromModel(
        LinearSVC(penalty="l1", dual=False, C=0.01, class_weight="balanced")
    )
    creator.add(selector, name="select_from_model")

################################################
# Define model for binary clasification
################################################
search_params = None
# joblib backend of the inner search (None: default, worker processes)
search_backend = None
# Parallel jobs over the outer CV folds (None: one fold after the other)
cv_n_jobs = None

# Decision threshold (only with --tune-threshold; otherwise the model is
# added as it is and uses its own threshold). Every model (except the dummy
# baselines) is wrapped in sklearn's TunedThresholdClassifierCV. Hyperparameters are still selected
# on AUC, which does not depend on the threshold. Then, inside each training
# fold, an inner CV picks the threshold that maximizes balanced accuracy and
# the model is refitted on the whole training fold. The scores (proba /
# decision), and so AUC, do not change; the predicted labels (balanced
# accuracy, recall, f1...) use the tuned threshold. The inner CV is grouped,
# so the TRs of a trial (kfold) or a subject (loso) stay together; the groups
# reach it through sklearn's metadata routing.
THRESHOLD_SCORING = "balanced_accuracy"
THRESHOLD_CV_SPLITS = 5
if IS_DEBUG_TEST:
    # --debug keeps DEBUG_N_SUBJECTS subjects: with loso a training fold has
    # only 4 subjects, too few groups for 5 threshold folds
    THRESHOLD_CV_SPLITS = 3


def add_model(model, name, apply_to=None, grouped=True, **params):
    """Add the model to the creator (wrapped in TunedThresholdClassifierCV
    with --tune-threshold).

    model is a julearn model name (e.g. "rf") or an estimator. params are
    the model's own parameters (lists / tuples are tuned by the search); with
    the wrapper they get its "estimator__" prefix. grouped=False for the
    optuna searches, which don't receive the groups: their threshold CV is
    then ungrouped, like their search CV.
    """
    if isinstance(model, str):
        model = get_model(model, "classification")
    if not TUNE_THRESHOLD:
        step_params = dict(params)
        if apply_to is not None:
            step_params["apply_to"] = apply_to
        creator.add(model, name=name, **step_params)
        return
    # --cv nosplit has no groups (its outer CV is ungrouped too)
    grouped = grouped and cv != "nosplit"
    threshold_cv = (StratifiedGroupKFold if grouped else StratifiedKFold)(
        n_splits=THRESHOLD_CV_SPLITS, shuffle=True, random_state=42
    )
    wrapped = TunedThresholdClassifierCV(
        model, scoring=THRESHOLD_SCORING, cv=threshold_cv
    )
    step_params = {f"estimator__{k}": v for k, v in params.items()}
    if apply_to is not None:
        step_params["apply_to"] = apply_to
    creator.add(wrapped, name=name, **step_params)


# Instance-space MIL: gets all columns (features + bag ID) and returns the
# bag score for every TR of the bag
if mil in MIL_INSTANCE_METHODS:
    from ml.mil import MILInstanceClassifier

    # "MISVMrbf" -> method "MISVM" with an rbf kernel
    mil_kernel = "rbf" if mil.endswith("rbf") else "linear"
    mil_grid = {
        # C=1 is left out: with the balanced class weights it regularizes so
        # much that the scores are almost constant (all trials one class)
        "C": [10, 100, 1000],
    }
    if mil_kernel == "rbf":
        # rbf width as a multiple of sklearn's gamma="scale"
        # (1 / (n_features * variance of X)), computed on the training data
        # inside fit, so it adapts to the number of features after dimred
        mil_grid["gamma_scale"] = [0.1, 1, 10]
    add_model(
        MILInstanceClassifier(
            method=mil.removesuffix("rbf"),
            kernel=mil_kernel,
            max_iters=50,
            class_weight="balanced",
            bag_type="bag",
        ),
        name=model_name,
        apply_to="*",
        **mil_grid,
    )
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    }
    # misvm fits are slow (one QP per fit): run the outer folds in parallel
    # worker processes, each fitting its grid search sequentially
    cv_n_jobs = N_JOBS_SEARCH

elif model_name in ["rf", "et"]:
    add_model(
        model_name, name=model_name, class_weight="balanced", random_state=42
    )

elif model_name == "svm":
    add_model(
        model_name,
        name=model_name,
        probability=True,
        class_weight="balanced",
        random_state=42,
    )

elif model_name == "linearsvm":
    model = LinearSVC()
    add_model(
        model,
        name="linearsvc",
        C=0.01,
        dual=False,
        penalty="l1",
        class_weight="balanced",
    )

elif model_name == "gsrf":
    n_estimators = [200, 500]
    criterion = ["gini", "entropy", "log_loss"]
    max_features = ["sqrt", "log2"]
    add_model(
        "rf",
        name="rf",
        n_estimators=n_estimators,
        criterion=criterion,
        max_features=max_features,
        n_jobs=1,
        class_weight="balanced",
        random_state=42,
    )
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    }

elif model_name == "gset":
    n_estimators = [200, 500]
    max_features = ["sqrt", "log2"]
    criterion = ["gini", "entropy", "log_loss"]
    add_model(
        "et",
        name="et",
        n_estimators=n_estimators,
        criterion=criterion,
        max_features=max_features,
        n_jobs=1,
        random_state=42,
        class_weight="balanced",
    )
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    }

elif model_name == "gssvm":
    add_model(
        "svm",
        name="svm",
        C=[0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 1000000],
        kernel="linear",
        probability=True,
        class_weight="balanced",
        random_state=42,
    )
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    }

elif model_name == "gssvm_rbf":
    # Nonlinear SVM (rbf kernel), C and gamma tuned by a grouped grid search.
    # Small grid (3 x 3) to keep the run time reasonable; gamma="scale" is
    # 1 / (n_features * variance of X), ~1/n_features for z-scored features.
    # No probability=True: it fits 5 extra internal models per fit just for
    # predict_proba; AUC uses the decision function instead. Use it with
    # --aggregate mean (one row per trial): per TR it would take days.
    add_model(
        "svm",
        name="svm",
        C=[0.1, 1, 10],
        gamma=[1e-4, "scale", 1e-3],
        kernel="rbf",
        class_weight="balanced",
        random_state=42,
    )
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
        "n_jobs": 8,
    }

elif model_name == "gssvm_rbf2":
    # Same as gssvm_rbf with the grid moved further out: in gssvm_rbf every
    # LOSO fold chose the grid edge (C=10, gamma=1e-4). Smaller gamma makes
    # the rbf kernel closer to linear.
    add_model(
        "svm",
        name="svm",
        C=[10, 100, 1000],
        gamma=[1e-5, 3e-5, 1e-4],
        kernel="rbf",
        class_weight="balanced",
        random_state=42,
    )
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
        "n_jobs": 8,
    }

elif model_name == "gslinearsvm":
    model = LinearSVC()
    add_model(
        model,
        name="linearsvc",
        C=[0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 1000000],
        class_weight="balanced",
        random_state=42,
    )
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "pre_dispatch": "all",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    }


elif model_name == "linearsvchc":
    model = LinearSVCHeuristicC()
    add_model(
        model,
        name="linearsvcheuristicc",
        dual=False,
        penalty="l1",
        class_weight="balanced",
    )
    n_jobs = 1

elif model_name == "logithc":
    model = LogisticRegressionHeuristicC()
    add_model(
        model,
        name="logithc",
        dual=False,
        penalty="l1",
        solver="liblinear",
        class_weight="balanced",
        random_state=42,
    )

elif model_name == "gslogit":
    add_model(
        "logit",
        name="logit",
        C=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1],
        penalty="l1",
        solver="liblinear",
        class_weight="balanced",
        random_state=42,
    )
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    }


elif model_name == "dummy":
    creator.add("dummy")

elif model_name == "dummy_stratified":
    creator.add("dummy", strategy="stratified", random_state=42)

elif model_name == "optunasvm_rbf":
    add_model(
        "svm",
        name="svm",
        grouped=False,
        C=(0.0001, 10000, "log-uniform"),
        kernel="rbf",
        gamma=(1e-7, 1000, "log-uniform"),
        probability=True,
        random_state=42,
        class_weight="balanced",
    )
    search_params = {
        "kind": "optuna",
        "scoring": "roc_auc",
        "n_trials": 50,
        # julearn's OptunaSearchCV doesn't receive groups (no metadata
        # routing), so the inner CV can't be grouped: default ungrouped
        # 5-fold. Inner folds leak TRs of a trial unless --aggregate trial.
        "random_state": 42,
    }

elif model_name == "optunasvm":
    add_model(
        "svm",
        name="svm",
        grouped=False,
        C=(0.0001, 10000, "log-uniform"),
        kernel="linear",
        probability=True,
        random_state=42,
        class_weight="balanced",
    )
    search_params = {
        "kind": "optuna",
        "scoring": "roc_auc",
        "n_trials": 50,
        # julearn's OptunaSearchCV doesn't receive groups (no metadata
        # routing), so the inner CV can't be grouped: default ungrouped
        # 5-fold. Inner folds leak TRs of a trial unless --aggregate trial.
        "random_state": 42,
    }

elif model_name == "ridge":
    add_model("ridge", name="ridge", class_weight="balanced")

elif model_name == "gsridge":
    add_model(
        "ridge",
        name="ridge",
        alpha=[1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7],
        class_weight="balanced",
    )
    # alpha only changes how well the scores separate the classes (the
    # threshold is set by class_weight), so select it on the threshold-free
    # AUC, which is less noisy than balanced accuracy on small inner folds.
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    }

elif model_name == "sgdenet":
    add_model(
        "sgd",
        name="sgd",
        loss="log_loss",
        penalty="elasticnet",
        # Same as gssgdenet: the default max_iter=1000 may stop before
        # converging
        max_iter=5000,
        tol=1e-4,
        class_weight="balanced",
        random_state=42,
    )

elif model_name == "gssgdenet":
    add_model(
        "sgd",
        name="sgd",
        loss="log_loss",
        penalty="elasticnet",
        alpha=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1],
        l1_ratio=[0.1, 0.5, 0.9],
        max_iter=5000,
        tol=1e-4,
        class_weight="balanced",
        random_state=42,
    )
    # Same as gsridge: regularization is selected on AUC
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
        "n_jobs": N_JOBS_SEARCH,
    }

# Shrinkage LDA: the covariance shrinkage is set from each training fold
# (Ledoit-Wolf), so there is nothing to tune. LDA has no class_weight: equal
# priors keep the decision threshold from favouring the majority class.
# julearn treats any step with a transform method as a transformer, and LDA
# has one. OneVsRestClassifier hides it; with 2 classes it fits a single LDA
# and gives the same predictions, probabilities and decision scores.
elif model_name == "lda":
    model = OneVsRestClassifier(
        LinearDiscriminantAnalysis(
            solver="lsqr",
            shrinkage="auto",
            priors=[0.5, 0.5],
        )
    )
    add_model(model, name="lda")

# Bagged logithc: each of the n_estimators models is fitted on a bootstrap
# sample of the rows and a random 10% of the features (all features are used
# across models), and their predictions are averaged. The heuristic C is
# computed inside every fit, from that model's training data only.
elif model_name == "baglogit":
    base_model = LogisticRegressionHeuristicC(
        dual=False,
        penalty="l1",
        solver="liblinear",
        class_weight="balanced",
        random_state=42,
    )
    model = BaggingClassifier(estimator=base_model)
    add_model(
        model,
        name="baglogit",
        n_estimators=200,
        max_features=0.1,
        max_samples=1.0,
        bootstrap=True,
        bootstrap_features=False,
        random_state=42,
        n_jobs=1,
    )

# XGBoost has no class_weight: XGBClassifierBalanced computes balanced
# sample weights from each training fold (locally developed)
elif model_name == "xgb":
    from ml.xgb import XGBClassifierBalanced

    model = XGBClassifierBalanced()
    add_model(
        model,
        name="xgb",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=1,
    )

elif model_name == "optunaxgb":
    from ml.xgb import XGBClassifierBalanced

    model = XGBClassifierBalanced()
    add_model(
        model,
        name="xgb",
        grouped=False,
        n_estimators=(100, 1000, "uniform"),
        max_depth=(2, 8, "uniform"),
        learning_rate=(1e-3, 0.3, "log-uniform"),
        subsample=(0.5, 1.0, "uniform"),
        colsample_bytree=(0.3, 1.0, "uniform"),
        min_child_weight=(1, 10, "uniform"),
        reg_lambda=(1e-3, 100, "log-uniform"),
        tree_method="hist",
        random_state=42,
        n_jobs=1,
    )
    search_params = {
        "kind": "optuna",
        "scoring": "roc_auc",
        "n_trials": 50,
        # julearn's OptunaSearchCV doesn't receive groups (no metadata
        # routing), so the inner CV can't be grouped: default ungrouped
        # 5-fold. Inner folds leak TRs of a trial unless --aggregate trial.
        "random_state": 42,
    }

# Tree size and number of trees tuned by grid search. Class balance is
# handled per training fold by XGBClassifierBalanced, so it is not tuned.
elif model_name == "gsxgb":
    from ml.xgb import XGBClassifierBalanced

    model = XGBClassifierBalanced()
    add_model(
        model,
        name="xgb",
        max_depth=[2, 3, 4],
        n_estimators=[100, 300, 600],
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=1,
    )
    search_params = {
        "kind": "grid",
        "scoring": "roc_auc",
        "cv": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    }

elif model_name in ["xgbes", "gsxgbes"]:
    from sklearn.base import BaseEstimator
    from sklearn.utils import ClassifierTags

    from julearn.models.xgb_cvearlystopping import XGBClassifierCVEarlyStopping

    # julearn bug: BaseEstimator comes before ClassifierMixin in the class
    # bases, so sklearn >= 1.6 tags it as a regressor and roc_auc /
    # average_precision fail (NaN). Tag it as a classifier here.
    def _classifier_tags(self):
        tags = BaseEstimator.__sklearn_tags__(self)
        tags.estimator_type = "classifier"
        tags.classifier_tags = ClassifierTags()
        tags.target_tags.required = True
        return tags

    XGBClassifierCVEarlyStopping.__sklearn_tags__ = _classifier_tags

    if model_name == "xgbes":
        # test_size and early_stopping_rounds have no defaults.
        # test_size=None uses the sklearn split default (0.2 of the groups
        # when groups are given)
        model = XGBClassifierCVEarlyStopping(
            test_size=None,
            early_stopping_rounds=10,
            random_state=42,
        )
        add_model(model, name="xgb")
    else:
        # Early stopping picks the number of trees (n_estimators is only
        # the cap); the grid tunes tree size, leaf size, feature subsampling
        # and class balance. A small
        # learning_rate lets the validation loss decrease gradually so early
        # stopping finds a real minimum. scale_pos_weight is tuned instead of
        # set to n_neg / n_pos, which would use the test folds' labels.
        model = XGBClassifierCVEarlyStopping(
            test_size=None,
            early_stopping_rounds=30,
            n_estimators=2000,
            learning_rate=0.05,
            subsample=0.8,
            tree_method="hist",
            random_state=42,
            n_jobs=1,
        )
        # Inside the grid search, groups only reach the early-stopping
        # train/validation split if the model requests them
        model.set_fit_request(groups=True)
        add_model(
            model,
            name="xgb",
            max_depth=[2, 3, 4],
            scale_pos_weight=[1, 2, 4],
            # min_child_weight: minimum sum of instance weights (hessian) in a
            # leaf, higher values give more conservative splits
            min_child_weight=[1, 5],
            colsample_bytree=[0.5, 0.8],
        )
        # Selected on AUC like the other models (the threshold is tuned by
        # TunedThresholdClassifierCV with --tune-threshold). scale_pos_weight mostly shifts the
        # threshold and barely changes the ranking, so AUC may not tell its
        # values apart (it could be fixed to 1 to cut the grid by 3).
        search_params = {
            "kind": "grid",
            "scoring": "roc_auc",
            "cv": StratifiedGroupKFold(
                n_splits=5, shuffle=True, random_state=42
            ),
            "n_jobs": N_JOBS_SEARCH,
            # sklearn's metadata routing setting is per thread. With n_jobs,
            # joblib clones the candidates in a background thread where it is
            # off, and XGBClassifierCVEarlyStopping.__init__ then fails.
            # "all" clones them up front in the main thread.
            "pre_dispatch": "all",
        }
        # The classifier-tag fix above only exists in this process. The
        # default joblib workers are new processes without it, so the AUC
        # scorer and TunedThresholdClassifierCV see a regressor there and
        # fail. Threads share the fix (xgboost releases the GIL while
        # training, so the threads still run in parallel).
        search_backend = "threading"

else:
    raise_error(
        f"Model '{model_name}' not recognized. Choose a valid model string."
    )

# julearn bug (since 0.3.5): its vendored OptunaSearchCV lost the @property
# on these methods, so sklearn's scorers call e.g. predict(X) on a method that
# takes no X and every outer test score is NaN. Put the properties back as in
# julearn 0.3.4. Only for the affected versions: in the released julearn
# 0.3.6 these methods take X again, and a property would break them.
# julearn 0.3.6 bug: the methods always exist, even when the model doesn't
# have them (e.g. xgb has no decision_function). sklearn's AUC scorer then
# calls decision_function and the outer roc_auc / average_precision are NaN.
# Expose each method only if the model has it, as sklearn's GridSearchCV does.
if search_params is not None and search_params.get("kind") == "optuna":
    import inspect

    from sklearn.utils.metaestimators import available_if

    from julearn.external.optuna_searchcv import OptunaSearchCV

    def _search_has(attr):
        def check(self):
            return hasattr(
                getattr(self, "best_estimator_", self.estimator), attr
            )

        return check

    for method in [
        "decision_function",
        "inverse_transform",
        "predict",
        "predict_log_proba",
        "predict_proba",
        "transform",
    ]:
        func = OptunaSearchCV.__dict__[method]
        if isinstance(func, property):
            continue
        if "X" not in inspect.signature(func).parameters:
            setattr(OptunaSearchCV, method, property(func))
        else:
            setattr(OptunaSearchCV, method, available_if(_search_has(method))(func))

if (
    IS_DEBUG_TEST
    and search_params is not None
    and search_params.get("kind") == "optuna"
):
    logger.info(
        f"DEBUG: shrinking optuna n_trials {search_params['n_trials']} "
        f"-> {DEBUG_N_OPTUNA_TRIALS}"
    )
    search_params["n_trials"] = DEBUG_N_OPTUNA_TRIALS

################################################
# Define CV & Run Model
################################################
groups = None
groups_col = None
cv_splitter = None
# julearn binarizes y with pos_labels (pos = 1) before splitting. Use the same
# y whenever the splits are recomputed here, otherwise targets that merge
# labels (e.g. MS = Sensation + Thought) are stratified on 3 classes and the
# folds don't match julearn's.
y_bin = (df["response_prompt"] == pos_labels).astype(int).values
if cv == "loso" and FOLD_FEATURES:
    df = df.reset_index()
    groups_col = "subject"
    groups = df[groups_col].values
    # One fold per held-out subject s: train = the other subjects' rows of
    # fold s, test = the rows of s in fold s. Given to julearn as a list of
    # (train, test) indices (sklearn's check_cv wraps it as a splitter).
    fold_splits = []
    for s in np.unique(groups):
        in_fold = (df["fold_subject"] == s).to_numpy()
        is_s = groups == s
        fold_splits.append(
            (np.flatnonzero(in_fold & ~is_s), np.flatnonzero(in_fold & is_s))
        )
    cv_splitter = check_cv(fold_splits)
    # sklearn's wrapper of fixed splits doesn't request groups, so metadata
    # routing refuses them (they are still needed by the inner grouped CVs).
    # Request them as for kfold below; the fixed splits ignore them.
    type(cv_splitter).__metadata_request__split = {"groups": True}
    logger.info(
        f"LOSO with fold-specific features: {len(fold_splits)} folds | "
        f"train rows per fold: {fold_splits[0][0].size} | test rows of the "
        f"first fold: {fold_splits[0][1].size}"
    )
elif cv == "loso":
    df = df.reset_index()
    groups_col = "subject"
    groups = df[groups_col].values
    n_subjects = len(np.unique(groups))
    cv_splitter = StratifiedGroupKFold(
        n_splits=n_subjects, random_state=42, shuffle=True
    )
    logger.info(f"LOSO: {n_subjects} subjects -> {n_subjects} folds")

elif cv == "kfold":
    df = df.reset_index()
    trial_id = (
        df["subject"].astype(str) + "_trial-" + df["n_trial"].astype(str)
    )
    groups_col = "trial_group"
    df[groups_col] = trial_id
    # sklearn has no repeated StratifiedGroupKFold. julearn's continuous
    # version with n_bins=2 bins the 0/1 target into its two classes, so it
    # is a repeated StratifiedGroupKFold (repeat 0 = the previous single
    # StratifiedGroupKFold(shuffle=True, random_state=42) split).
    # julearn bug: it inherits sklearn's _RepeatedSplits, which marks groups
    # as unused, so metadata routing refuses to pass them. Request them the
    # way sklearn's own group splitters do (GroupsConsumerMixin).
    RepeatedContinuousStratifiedGroupKFold.__metadata_request__split = {
        "groups": True
    }
    cv_splitter = RepeatedContinuousStratifiedGroupKFold(
        n_bins=2,
        method="binning",
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=42,
    )
    for i_split, (train_idx, test_idx) in enumerate(
        cv_splitter.split(df, y_bin, groups=df[groups_col])
    ):
        i_repeat, i_fold = divmod(i_split, N_SPLITS)
        logger.info(
            f"KFold repeat {i_repeat} fold {i_fold}: {len(train_idx)} train "
            f"rows | {len(test_idx)} test rows"
        )
        n_pos_train = (
            df.iloc[train_idx]["response_prompt"] == pos_labels
        ).sum()
        n_pos_test = (df.iloc[test_idx]["response_prompt"] == pos_labels).sum()
        n_neg_train = len(train_idx) - n_pos_train
        n_neg_test = len(test_idx) - n_pos_test
        logger.info(
            f"Class balance: {n_pos_train} pos / {len(train_idx)} train "
            f"(pos:neg = 1:{n_neg_train / n_pos_train:.2f}) | "
            f"{n_pos_test} pos / {len(test_idx)} test "
            f"(pos:neg = 1:{n_neg_test / n_pos_test:.2f})"
        )

################################################
# Confounds (optional)
################################################
# One-hot subject columns as confounds. With a linear confound model this
# subtracts each subject's training-fold mean from the features of all their
# rows (train and test), so subject fingerprints can't be used to predict.
if confounds == "subject":
    subjects = (
        df["subject"]
        if "subject" in df.columns
        else df.index.get_level_values("subject")
    )
    subject_dummies = pd.get_dummies(
        pd.Series(subjects, index=df.index),
        prefix="confound_subject",
        dtype=float,
    )
    df = pd.concat([df, subject_dummies], axis=1)
    X.append("confound_.*")
    X_types["confound"] = ["confound_.*"]
    logger.info(
        f"Confounds: {subject_dummies.shape[1]} one-hot subject columns"
    )

################################################
# Select a single fold if --fold was given
################################################
return_estimator = "all"
if IS_DEBUG_TEST:
    filename_suffix = f"DEBUG_{filename_suffix}"

################################################
# Run Model
################################################
logger.info(f"Running cross-validation | cv={cv} | model={model_name}")
n_pos = (df["response_prompt"] == pos_labels).sum()
n_neg = len(df) - n_pos
logger.info(
    f"Class balance going into CV: {df['response_prompt'].value_counts().to_dict()} "
    f"| pos ({pos_labels}):neg = {n_pos}:{n_neg} = 1:{n_neg / n_pos:.2f}"
)
with (
    parallel_config(backend=search_backend)
    if search_backend is not None
    else nullcontext()
):
    out = run_cross_validation(
        X=X,
        y="response_prompt",
        data=df,
        X_types=X_types,
        pos_labels=pos_labels,
        model=creator,
        cv=cv_splitter,
        scoring=scoring,
        groups=groups_col,
        return_train_score=True,
        # fold-specific features: no final model (it would be fitted on all
        # fold copies of every TR together)
        # (--permute: no final model either, only the fold scores matter)
        return_estimator="cv" if FOLD_FEATURES or PERMUTE is not None else "all",
        return_inspector=True,
        search_params=search_params,
        n_jobs=cv_n_jobs,
    )

################################################
# Export Model
################################################
if FOLD_FEATURES or PERMUTE is not None:
    scores, inspector = out
    model = None
else:
    scores, model, inspector = out
if search_params is not None:
    scores["best_params"] = [str(e.best_params_) for e in scores["estimator"]]
    for i_fold, e in enumerate(scores["estimator"]):
        res = pd.DataFrame(e.cv_results_)
        if "params" not in res.columns:
            # OptunaSearchCV's cv_results_ has no "params": take them from
            # its trials (one per row, same order)
            trials = e.trials_dataframe()
            res = pd.DataFrame(
                {
                    "params": [t.params for t in e.trials_],
                    "mean_test_score": trials["user_attrs_mean_test_score"],
                    "std_test_score": trials["user_attrs_std_test_score"],
                }
            )
        logger.info(
            f"Fold {i_fold} best {e.best_params_} | inner scores:\n"
            + res[["params", "mean_test_score", "std_test_score"]].to_string()
        )

# Decision threshold chosen by TunedThresholdClassifierCV in each outer fold
# (on predict_proba of the positive class if the model has it, else on
# decision_function). NaN for the dummy models, which are not wrapped.
scores["tune_threshold"] = TUNE_THRESHOLD
if TUNE_THRESHOLD:
    thresholds = []
    for e in scores["estimator"]:
        model_step = getattr(e, "best_estimator_", e)[-1]
        thresholds.append(getattr(model_step, "best_threshold_", np.nan))
    scores["best_threshold"] = thresholds
    logger.info(
        f"Tuned decision threshold ({THRESHOLD_SCORING}) per fold: "
        f"{np.round(thresholds, 3).tolist()}"
    )

scores["cv_kind"] = cv
scores["model"] = model_name
scores["target"] = target_args
scores["window"] = f"{window_start}-{window_end}"
scores["features"] = features_suffix
scores["dimred"] = dimred if dimred else "None"
scores["aggregate"] = aggregate if aggregate else "None"
scores["confounds"] = confounds if confounds else "None"
scores["mil"] = mil if mil else "None"


logger.info(f"Scores shape: {scores.shape}")
scores.to_csv(out_path / f"{filename_suffix}_scores.csv", sep=";")
if model is not None:
    joblib.dump(model, out_path / f"{filename_suffix}_model.joblib")

logger.info("Predicting fold probabilities")
# Collect every available output per sample: predicted label, class
# probabilities and decision scores. Columns are prefixed by kind
# (e.g. "predict_repeat0_p0", "proba_repeat0_p1", "decision_repeat0_p0").
fold_outputs = {
    "predict": "predict",
    "proba": "predict_proba",
    "decision": "decision_function",
}
fold_predictions = None
try:
    fold_predictions = []
    for prefix, func in fold_outputs.items():
        if not hasattr(inspector.folds, func):
            continue
        try:
            t_df = getattr(inspector.folds, func)()
        except AttributeError:
            # OptunaSearchCV (julearn 0.3.6) always has decision_function /
            # predict_proba, even when its model doesn't (e.g. xgb)
            continue
        target = t_df.pop("target")
        if FOLD_FEATURES:
            # an explicit split list gives one column per fold (fold{i}_p{j},
            # NaN outside fold i); each row is tested in exactly one fold, so
            # merge them into the usual repeat0_p{j} columns. Rows of the
            # other subjects in fold s are only training rows: never tested,
            # all NaN, dropped.
            p_names = sorted({
                c.split("_", 1)[1] for c in t_df.columns
                if re.match(r"^fold\d+_", c)
            })
            merged = pd.DataFrame({
                f"repeat0_{p}": t_df.filter(regex=rf"^fold\d+_{p}$")
                .bfill(axis=1).iloc[:, 0]
                for p in p_names
            })
            tested = merged.notna().any(axis=1)
            if "index" in t_df.columns:
                merged.insert(0, "index", t_df["index"])
            t_df = merged[tested]
            target = target[tested]
        t_df.columns = [f"{prefix}_{c}" for c in t_df.columns]
        fold_predictions.append(t_df)
    fold_predictions = pd.concat(fold_predictions, axis=1)
    fold_predictions["target"] = target

    # The inspector indexes samples by their row position in df (which has a
    # RangeIndex after reset_index), so metadata can be attached by position.
    meta_cols = [
        c
        for c in [
            "subject",
            "timepoint",
            "n_trial",
            "seconds_to_probe",
            groups_col,
        ]
        if c is not None and c in df.columns
    ]
    meta = df.iloc[fold_predictions.index][meta_cols]
    meta.index = fold_predictions.index
    # Recompute each sample's test fold per repeat (same seeded splitter and
    # binarized y as julearn). "fold" is the fold in repeat 0.
    n_repeats = getattr(cv_splitter, "n_repeats", 1)
    n_folds = cv_splitter.get_n_splits() // n_repeats
    for i_split, (_, test_idx) in enumerate(
        cv_splitter.split(df, y_bin, groups=df[groups_col])
    ):
        i_repeat, i_fold = divmod(i_split, n_folds)
        col = f"fold_repeat{i_repeat}"
        if col not in meta.columns:
            meta[col] = -1
        # by label (= row position in df): with fold-specific features meta
        # only has the tested rows
        meta.loc[test_idx[np.isin(test_idx, meta.index)], col] = i_fold
    meta["fold"] = meta["fold_repeat0"]
    fold_predictions = meta.join(fold_predictions)
    fold_predictions.to_csv(
        out_path / f"{filename_suffix}_fold_predictions.csv", sep=";"
    )
except Exception as e:
    logger.error(e)

################################################
# Full recording predictions (optional)
################################################
# Each LOSO fold's model predicts every TR of its left-out subject (never in
# its training fold). The folds are recomputed with the same seeded splitter
# and binarized y as julearn, so fold i is scores["estimator"][i].
# Columns (as in fold_predictions): predict_p0 = predicted label (1 = the
# positive class), proba_p1 = probability of the positive class (only models
# with predict_proba), decision_p0 = decision score (positive = positive
# class). in_analysis = the TR was in --window with a --target label, i.e. it
# was used for the scores. TRs with missing features get NaN predictions.
if FULL_RECORDING:
    logger.info("Predicting the full recording of each left-out subject")
    in_analysis_index = df.set_index(["subject", "timepoint"]).index
    full_predictions = []
    for i_fold, (_, test_idx) in enumerate(
        cv_splitter.split(df, y_bin, groups=df[groups_col])
    ):
        estimator = scores["estimator"][i_fold]
        test_subjects = df.iloc[test_idx]["subject"].unique()
        t_full = df_full[
            df_full.index.get_level_values("subject").isin(test_subjects)
        ]
        if FOLD_FEATURES:
            # only the copy of each TR computed for this fold (features fitted
            # without its held-out subject)
            t_full = t_full[t_full["fold_subject"].isin(test_subjects)]
        # Instance-space MIL (MISVM / miSVM): the model returns the bag score
        # (max over its TRs) for every TR of a bag. Each TR is its own bag
        # here, so it gets its own instance score (the bags are only needed
        # to fit). In the analysis TRs these differ from fold_predictions,
        # which have the score of the whole trial.
        if mil in MIL_INSTANCE_METHODS:
            t_full = t_full.assign(mil_bag=np.arange(len(t_full)))
        # same columns, in the same order, as the model was fitted on
        x_full = t_full[list(estimator.feature_names_in_)]
        is_complete = x_full.notna().all(axis=1).values
        if not is_complete.all():
            logger.info(
                f"Fold {i_fold}: {(~is_complete).sum()} TRs with missing "
                "features get NaN predictions"
            )
        t_out = t_full[
            [c for c in TASK_COLS if c in t_full.columns]
        ].copy()
        t_out["fold"] = i_fold
        t_out["in_analysis"] = t_full.index.isin(in_analysis_index)
        if TUNE_THRESHOLD:
            t_out["best_threshold"] = scores["best_threshold"][i_fold]
        for prefix, func in fold_outputs.items():
            if not hasattr(estimator, func):
                continue
            try:
                t_values = getattr(estimator, func)(x_full[is_complete])
            except AttributeError:
                # OptunaSearchCV (julearn 0.3.6) always has decision_function
                # / predict_proba, even when its model doesn't (e.g. xgb)
                continue
            t_values = np.asarray(t_values)
            if t_values.ndim == 1:
                t_values = t_values[:, None]
            for i_col in range(t_values.shape[1]):
                col = np.full(len(t_out), np.nan)
                col[is_complete] = t_values[:, i_col]
                t_out[f"{prefix}_p{i_col}"] = col
        full_predictions.append(t_out)
    full_predictions = pd.concat(full_predictions).reset_index()
    pred_cols = [
        c
        for c in full_predictions.columns
        if re.fullmatch(r"(predict|proba|decision)_p\d+", c)
    ]
    logger.info(
        f"Full recording predictions: {len(full_predictions)} TRs "
        f"({full_predictions['in_analysis'].sum()} in the analysis) | "
        f"columns: {pred_cols}"
    )

    # The TRs in the analysis must get the same predictions as in
    # fold_predictions (same model, same rows). Not for instance-space MIL:
    # full recording = TR score, fold_predictions = trial (bag) score.
    if (
        isinstance(fold_predictions, pd.DataFrame)
        and mil not in MIL_INSTANCE_METHODS
    ):
        # with loso, groups_col is "subject", so fold_predictions has the
        # subject column twice
        check = full_predictions.merge(
            fold_predictions.loc[:, ~fold_predictions.columns.duplicated()],
            on=["subject", "timepoint"],
            how="inner",
        )
        for col in pred_cols:
            prefix, p_col = col.split("_")
            fold_col = f"{prefix}_repeat0_{p_col}"
            if fold_col in check.columns and not np.allclose(
                check[col], check[fold_col], equal_nan=True
            ):
                logger.warning(
                    f"Full recording {col} differs from fold_predictions "
                    f"{fold_col} on the TRs in the analysis"
                )
        logger.info(
            f"Checked {len(check)} TRs in the analysis against "
            "fold_predictions"
        )

    full_predictions.to_csv(
        out_path / f"{filename_suffix}_fullrecording_predictions.csv", sep=";"
    )

elapsed_time = time.time() - start_time
logger.info(
    "Elapsed time {}".format(
        time.strftime("%H:%M:%S", time.gmtime(elapsed_time))
    )
)
logger.info("Done!")

# %%
