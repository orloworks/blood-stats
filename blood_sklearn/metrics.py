"""Unweighted single-output regression metrics with sklearn fallback."""

from sklearn import metrics as sk

from ._backend import Unsupported, dense, run
from ._namespace import expose as _expose


def _score(function, key, actual, predicted, sample_weight, multioutput, **options):
    def kernel(lib):
        if (
            sample_weight is not None
            or not isinstance(multioutput, str)
            or multioutput != "uniform_average"
            or options.get("force_finite", True) is not True
        ):
            raise Unsupported(
                "Only unweighted, finite single-output scores are supported"
            )
        dense(actual, 1)
        dense(predicted, 1)
        if actual.size < 2 or actual.shape != predicted.shape:
            raise Unsupported("Expected two or more paired observations")
        return lib.regression(actual, predicted)[key]

    def reference():
        return function(
            actual,
            predicted,
            sample_weight=sample_weight,
            multioutput=multioutput,
            **options,
        )

    return run(function.__name__, kernel, reference)


def mean_absolute_error(
    y_true, y_pred, *, sample_weight=None, multioutput="uniform_average"
):
    return _score(
        sk.mean_absolute_error, "mae", y_true, y_pred, sample_weight, multioutput
    )


def mean_squared_error(
    y_true, y_pred, *, sample_weight=None, multioutput="uniform_average"
):
    return _score(
        sk.mean_squared_error, "mse", y_true, y_pred, sample_weight, multioutput
    )


def root_mean_squared_error(
    y_true, y_pred, *, sample_weight=None, multioutput="uniform_average"
):
    return _score(
        sk.root_mean_squared_error, "rmse", y_true, y_pred, sample_weight, multioutput
    )


def r2_score(
    y_true,
    y_pred,
    *,
    sample_weight=None,
    multioutput="uniform_average",
    force_finite=True,
):
    return _score(
        sk.r2_score,
        "r2",
        y_true,
        y_pred,
        sample_weight,
        multioutput,
        force_finite=force_finite,
    )


# Permit the upstream metrics.pairwise and metrics.cluster submodules.
__path__ = []


_expose(globals())
