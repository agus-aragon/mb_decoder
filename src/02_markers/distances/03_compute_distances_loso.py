"""Leave-one-subject-out k-means distances, learned from mb_decoder only.

The centroids of 01_compute_distances.py come from the self-caught dataset.
Here they are learned from mb_decoder itself, without the held-out subject:

For each fold (= each held-out subject s):
  1. k-means (k clusters, cosine) on the IPC of the within-trial rest TRs
     (--fit-window, default -30..-20 s before the probe: every trial has ~7
     TRs there, all "rest", far from the previous probe) of all subjects
     except s. IPC is Fisher z-transformed and every TR is L2-normalized, so
     Euclidean k-means on the unit vectors is cosine k-means.
  2. Cosine distance (1 - cosine similarity) of every TR of every subject
     (train subjects and s) to the fold's centroids.
  3. The fold's clusters are ordered by their occupancy in the fold's own
     fitting TRs (d1 = most frequent pattern of the training subjects). Nothing
     of a fold, not even the column order, depends on its held-out subject.

For interpretation only (never used for the features): every fold's clusters
are matched to a reference (k-means on the same TRs of all subjects, sorted by
occupancy) by the highest total correlation (Hungarian assignment). The match
tells which reference pattern each fold's d1..dk is, and how similar it is
(fold-to-fold stability). Usually d_j of every fold is reference pattern j,
but two patterns with similar occupancy can swap order in some folds: use
ref_cluster to put the folds' weights / centroids on the same patterns.

The labels (response_prompt) are never used.

Outputs (in --data, the features folder):
  DISTANCESLOSO{variant}.jay  one row per (fold_subject, subject, timepoint):
      fold_subject (held-out subject of the fold), subject, timepoint, the
      task columns, d1..dk. Every TR appears once per fold.
      -> 01_train.py --feature DISTANCESLOSO{variant} --cv loso: fold s trains
         on the rows with fold_subject == s of the other subjects and tests on
         the rows of s.
  DISTANCESLOSO{variant}_centroids.npz  fold_centroids (folds x k x edges,
      in the fold's d1..dk order), fold_ref_cluster (folds x k: reference
      pattern of each fold cluster, 0-based), ref_centroids (k x edges),
      ref_occupancy, edges, fold_subjects (Fisher z, L2-normalized space).
  DISTANCESLOSO{variant}_matching.csv  per fold and cluster (d1..dk): its
      occupancy in the fold, the reference pattern it matches (ref_cluster,
      1-based: 1 = most frequent reference pattern) and their correlation
      (matched_r).
  DISTANCESALL{variant}.jay  the same table without folds: distances of every
      TR to the reference centroids (k-means on the fit-window TRs of ALL
      subjects, d1..dk sorted by occupancy). No fold_subject column.
      -> 01_train.py --feature DISTANCESALL{variant} --cv nosplit: the final
         model for external datasets. Not for LOSO / kfold (the centroids saw
         the test subjects).
  DISTANCESALL{variant}_centroids.npz  centroids (k x edges, d1..dk order),
      occupancy, edges and the k-means settings: apply these centroids to the
      external datasets (same edges, Fisher z, L2-normalized per TR).

{variant} is the IPC variant without "IPC" (IPC -> "", IPCnoLowOrdernoGSR ->
"noLowOrdernoGSR").

Run as (julearn_env), e.g.:
  python 03_compute_distances_loso.py \
      --data /data/project/mb_decoder/data/bids/mb_decoder/derivatives/features \
      --ipc IPC
  Only DISTANCESALL (skips the folds, fast): add --all-only
"""

from argparse import ArgumentParser
from pathlib import Path
import time

import datatable as dt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

TASK_COLS = [
    "n_trial",
    "event",
    "seconds_to_probe",
    "response_prompt",
    "rt_prompt",
    "response_arousal",
    "rt_arousal",
]

parser = ArgumentParser(description="LOSO k-means distances to IPC patterns.")
parser.add_argument("--data", type=Path, required=True,
                    help="Features folder (with the IPC .jay files).")
parser.add_argument("--ipc", default="IPC",
                    help="IPC feature file to cluster (default: IPC).")
parser.add_argument("--k", type=int, default=4, help="Number of clusters.")
parser.add_argument("--fit-window", type=float, nargs=2, default=[-30, -20],
                    help="Seconds to probe of the TRs used to fit k-means.")
parser.add_argument("--n-init", type=int, default=10,
                    help="k-means restarts (best inertia is kept).")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--all-only", action="store_true",
                    help="Only save DISTANCESALL (all-subject centroids), "
                    "skip the LOSO folds.")
args = parser.parse_args()

variant = args.ipc.removeprefix("IPC")
out_name = f"DISTANCESLOSO{variant}"
all_name = f"DISTANCESALL{variant}"
t_start = time.time()


def log(msg):
    print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)


# ---- 1. IPC: Fisher z, L2-normalized per TR ----------------------------------
log(f"Loading {args.ipc}.jay")
df = dt.fread(args.data / f"{args.ipc}.jay").to_pandas()
task_cols = [c for c in TASK_COLS if c in df.columns]
edges = [c for c in df.columns if c not in ["subject", "timepoint", *task_cols]]
# Self-connections (e.g. LH_Default_1~LH_Default_1) are always 1
edges = [
    c for c in edges
    if not (c.count("~") == 1 and (c.split("~")[0] == c.split("~")[1]
                                   or c.split("~")[0].endswith("_" + c.split("~")[1])))
]
X = df[edges].to_numpy(np.float32, copy=True)  # writable (pandas 3 may return a read-only view)
np.clip(X, -0.999999, 0.999999, out=X)
X = np.arctanh(X)
X /= np.linalg.norm(X, axis=1, keepdims=True)
meta = df[["subject", "timepoint", *task_cols]].reset_index(drop=True)
del df
subjects_all = meta["subject"].to_numpy()
subjects = np.unique(subjects_all)
fit_rows = (
    (meta["seconds_to_probe"] >= args.fit_window[0])
    & (meta["seconds_to_probe"] <= args.fit_window[1])
).to_numpy()
log(f"{X.shape[0]} TRs x {X.shape[1]} edges, {len(subjects)} subjects, "
    f"{fit_rows.sum()} TRs in the fit window {args.fit_window}")


def fit_centroids(rows):
    """k-means on the given rows; unit-length centroids and occupancy."""
    km = KMeans(n_clusters=args.k, n_init=args.n_init, random_state=args.seed)
    labels = km.fit_predict(X[rows])
    c = km.cluster_centers_
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    occupancy = np.bincount(labels, minlength=args.k) / len(labels)
    return c, occupancy


def to_jay(table, path):
    table = table.copy()
    # datatable cannot read pandas' string dtype (default for text in pandas 3)
    for c in table.columns:
        if pd.api.types.is_string_dtype(table[c]):
            table[c] = table[c].astype(object)
    dt.Frame(table).to_jay(str(path))


# ---- 2. reference (all subjects): final model / interpretation of the folds ---
# Same seed and settings as the folds, so it is identical to ref_centroids of
# DISTANCESLOSO{variant}_centroids.npz.
d_cols = [f"d{i + 1}" for i in range(args.k)]
ref, ref_occ = fit_centroids(fit_rows)
order = np.argsort(-ref_occ)
ref, ref_occ = ref[order], ref_occ[order]
log(f"Reference occupancy (patterns 1..{args.k}): {np.round(ref_occ, 3).tolist()}")
t = meta.copy()
t[d_cols] = (1.0 - X @ ref.T).astype(np.float32)
to_jay(t, args.data / f"{all_name}.jay")
np.savez_compressed(
    args.data / f"{all_name}_centroids.npz",
    centroids=ref,
    occupancy=ref_occ,
    edges=np.array(edges, dtype=str),
    subjects=subjects.astype(str),
    ipc=args.ipc,
    k=args.k,
    fit_window=np.array(args.fit_window),
    n_init=args.n_init,
    seed=args.seed,
)
log(f"Saved {all_name}.jay: {t.shape} and {all_name}_centroids.npz")
del t
if args.all_only:
    raise SystemExit(0)

# ---- 3. one fold per held-out subject -----------------------------------------
fold_tables, fold_centroids, fold_ref_cluster, matching = [], [], [], []
for i_fold, s in enumerate(subjects):
    c, occ = fit_centroids(fit_rows & (subjects_all != s))
    # column order from the fold's own training data only
    order = np.argsort(-occ)
    c, occ = c[order], occ[order]
    fold_centroids.append(c)
    # interpretation: which reference pattern each fold cluster is
    r = np.corrcoef(c, ref)[: args.k, args.k:]
    fold_idx, ref_idx = linear_sum_assignment(-r)
    ref_of = ref_idx[np.argsort(fold_idx)]
    fold_ref_cluster.append(ref_of)
    matched_r = r[np.arange(args.k), ref_of]
    matching += [
        {"fold_subject": s, "cluster": d_cols[j], "occupancy": occ[j],
         "ref_cluster": ref_of[j] + 1, "matched_r": matched_r[j]}
        for j in range(args.k)
    ]
    # cosine distance of every TR of every subject to the fold's centroids
    dist = 1.0 - X @ c.T
    t = meta.copy()
    t.insert(0, "fold_subject", s)
    t[d_cols] = dist.astype(np.float32)
    fold_tables.append(t)
    log(f"fold {i_fold + 1}/{len(subjects)} (held out {s}): d1..d{args.k} = "
        f"reference patterns {(ref_of + 1).tolist()}, matched r = "
        f"{np.round(matched_r, 3).tolist()}")

# ---- 4. save -------------------------------------------------------------------
out = pd.concat(fold_tables, ignore_index=True)
to_jay(out, args.data / f"{out_name}.jay")
np.savez_compressed(
    args.data / f"{out_name}_centroids.npz",
    fold_centroids=np.stack(fold_centroids),
    fold_ref_cluster=np.stack(fold_ref_cluster),
    ref_centroids=ref,
    ref_occupancy=ref_occ,
    edges=np.array(edges, dtype=str),
    fold_subjects=subjects.astype(str),
)
match_df = pd.DataFrame(matching)
match_df.to_csv(args.data / f"{out_name}_matching.csv", index=False)
n_swapped = (match_df["cluster"].str[1:].astype(int) != match_df["ref_cluster"]).groupby(match_df["fold_subject"]).any().sum()
log(f"Saved {out_name}.jay: {out.shape} | min matched r per reference "
    f"pattern: {match_df.groupby('ref_cluster').matched_r.min().round(3).to_dict()} "
    f"| folds whose d order differs from the reference order: {n_swapped}")
