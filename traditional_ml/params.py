# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from hyperopt import hp
from hyperopt.pyll.base import scope

space_gbdt = {
    'n_estimators': scope.int(hp.choice('n_estimators', range(1, 20))),
    'max_depth': scope.int(hp.choice('max_depth', range(1, 20))),
    'min_samples_split': hp.uniform('min_samples_split', 0.0, 1.0),
}

space_adaboost = {
    'n_estimators': hp.choice('n_estimators', range(1, 20))
}

space_rf = {
    'max_depth': hp.choice('max_depth', range(1, 20)),
    'max_features': hp.choice('max_features', range(1, 5)),
    'n_estimators': hp.choice('n_estimators', range(1, 20)),
    # 'criterion': hp.choice('criterion', ["gini", "entropy"]),
}

space_nb = {
    'var_smoothing': hp.uniform('var_smoothing', 5e-10, 5e-9)
}