"""Multiple instance learning (MIL) for the decoder.

A bag is one trial (subject + n_trial) and its instances are the TRs of
that trial.

- embed_bags (embedded space): collapses each bag into one row with the
  min/max of every feature over its TRs. It runs on the dataframe before the
  pipeline (like --aggregate), so there is one row per trial and no TR is
  duplicated. Any model can follow.
- MILInstanceClassifier (instance space): MI-SVM / mi-SVM from the misvm
  package, used as the pipeline model. The bag ID must be an X column with
  its own type (e.g. X_types={"bag": ["mil_bag"]}). It is fitted on the
  bags and its bag score is returned for every TR of the bag.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from julearn.base.column_types import make_type_selector
from julearn.utils.logging import raise_error

EMBEDDED_METHODS = ["min", "max"]
INSTANCE_METHODS = ["MISVM", "miSVM"]


def embed_bags(
    df: pd.DataFrame,
    method: str,
    bag_keys: list,
    feature_cols: list,
    first_cols: list,
) -> pd.DataFrame:
    """Collapse each bag (trial) into one row.

    Parameters
    ----------
    df : pd.DataFrame
        One row per instance (TR).
    method : {"min", "max"}
        Pooling of each feature over the instances of the bag.
    bag_keys : list of str
        Columns / index levels that identify a bag.
    feature_cols : list of str
        Columns pooled with `method`.
    first_cols : list of str
        Columns that are constant within a bag (labels, responses...); the
        first value of the bag is kept.

    Returns
    -------
    pd.DataFrame
        One row per bag, indexed by `bag_keys`.

    """
    if method not in EMBEDDED_METHODS:
        raise_error(
            f"embed_bags method must be one of {EMBEDDED_METHODS}, "
            f"got '{method}'"
        )
    grouped = df.groupby(bag_keys)
    return grouped[feature_cols].agg(method).join(grouped[first_cols].first())


def _bag_column(X: pd.DataFrame, bag_type: str) -> str:  # noqa: N803
    """Get the name of the (single) bag ID column of X."""
    cols = make_type_selector(f"__:type:__{bag_type}$")(X)
    if len(cols) != 1:
        raise_error(
            f"Expected exactly one column of type '{bag_type}' (bag ID), "
            f"found {len(cols)}: {cols}"
        )
    return cols[0]


class MILInstanceClassifier(ClassifierMixin, BaseEstimator):
    """MI-SVM / mi-SVM (misvm package) on instance-level rows.

    X must contain the bag ID column (type `bag_type`); every other column
    is used as a feature. All instances of a bag must have the same label.
    predict / decision_function return the bag prediction for every
    instance of the bag.

    Parameters
    ----------
    method : {"MISVM", "miSVM"}
        MI-SVM (Andrews et al., 2002, bag-level witness selection) or
        mi-SVM (instance-level label imputation).
    kernel, C, max_iters
        Passed to the misvm classifier.
    gamma_scale : float
        Only for kernel="rbf". The rbf width is
        gamma = gamma_scale / (n_features * variance of X), i.e. a multiple
        of scikit-learn's gamma="scale", computed on the training data in
        fit (so it adapts to the number of features, e.g. after a PCA).
    class_weight : None or "balanced"
        "balanced" scales C per class by n_bags / (2 * n_bags_of_class),
        computed on the training bags (needs the class_weight patch of
        misvm's mi_svm.py).
    bag_type : str
        Column type of the bag ID column (default "bag").
    """

    def __init__(
        self,
        method: str = "MISVM",
        kernel: str = "linear",
        C: float = 1.0,  # noqa: N803
        max_iters: int = 50,
        gamma_scale: float = 1.0,
        class_weight: str | None = None,
        bag_type: str = "bag",
    ):
        self.method = method
        self.kernel = kernel
        self.C = C
        self.max_iters = max_iters
        self.gamma_scale = gamma_scale
        self.class_weight = class_weight
        self.bag_type = bag_type

    def _to_bags(self, X: pd.DataFrame):  # noqa: N803
        """Split X into a list of (n_instances, n_features) arrays."""
        if not isinstance(X, pd.DataFrame):
            raise_error("MILInstanceClassifier needs X as a DataFrame.")
        bag_col = _bag_column(X, self.bag_type)
        feats = X.drop(columns=bag_col).to_numpy(dtype=float)
        bag_ids, inverse = np.unique(X[bag_col].values, return_inverse=True)
        bags = [feats[inverse == i] for i in range(len(bag_ids))]
        return bags, inverse

    def fit(self, X: pd.DataFrame, y):  # noqa: N803
        import misvm

        if self.method not in INSTANCE_METHODS:
            raise_error(
                f"MILInstanceClassifier method must be one of "
                f"{INSTANCE_METHODS}, got '{self.method}'"
            )
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise_error("MILInstanceClassifier only supports 2 classes.")

        bags, inverse = self._to_bags(X)
        y_bag = np.empty(len(bags), dtype=y.dtype)
        for i_bag in range(len(bags)):
            labels = np.unique(y[inverse == i_bag])
            if len(labels) != 1:
                raise_error(
                    f"Bag {i_bag} has instances with different labels."
                )
            y_bag[i_bag] = labels[0]
        # misvm expects -1 / +1 labels (+1 = positive bag)
        y_pm = np.where(y_bag == self.classes_[1], 1.0, -1.0)

        # rbf width from the training instances (sklearn's gamma="scale")
        feats = np.vstack(bags)
        self.gamma_ = self.gamma_scale / (feats.shape[1] * feats.var())

        klass = getattr(misvm, self.method)
        self.model_ = klass(
            kernel=self.kernel,
            C=self.C,
            gamma=self.gamma_,
            max_iters=self.max_iters,
            class_weight=self.class_weight,
            verbose=False,
        )
        self.model_.fit(bags, y_pm)
        # misvm catches errors in its optimization loop (when verbose=False)
        # and leaves an empty model that predicts 0 for every bag
        if getattr(self.model_, "_alphas", None) is None:
            raise_error(
                f"misvm {self.method} fit failed (no solution). Fit it with "
                "verbose=True to see the error."
            )
        return self

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        bags, inverse = self._to_bags(X)
        bag_scores = np.asarray(self.model_.predict(bags), dtype=float)
        return bag_scores[inverse]

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
