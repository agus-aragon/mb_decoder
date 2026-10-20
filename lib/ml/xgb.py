from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from julearn.utils.logging import logger


class XGBClassifierBalanced(XGBClassifier):
    """Inherit XGBClassifier but overwrite fit function to weight samples
    as class_weight="balanced" would. XGBoost has no class_weight, so the
    weights are computed from the y passed to fit (i.e. the training fold
    only) to avoid data leakage.

    Kept in its own module so the rest of lib does not require xgboost.
    """

    # Overwrite fit method to compute balanced sample weights per fold
    def fit(self, X, y, sample_weight=None, **kwargs):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
            logger.info(
                "Using balanced sample weights for XGBClassifier "
                f"(min {sample_weight.min():.4f}, "
                f"max {sample_weight.max():.4f})"
            )

        # call super fit method
        super().fit(X, y, sample_weight=sample_weight, **kwargs)
        return self  # convention in scikitlearn

