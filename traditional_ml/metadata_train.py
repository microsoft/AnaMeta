# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import argparse
import logging
import os
import pickle

import numpy as np
import hyperopt
from hyperopt import fmin, tpe, Trials
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

from params import space_rf, space_gbdt
from datasets import MetadataDataset


def get_argument():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_dir", help="data file dir", default="/storage1/")
    parser.add_argument("--model_name", help="model name", default="gbdt", choices=['gbdt', 'adaboost', 'rf', 'nb'])
    parser.add_argument("--task_name", help="task_name", default="gby",
                        choices=['msr', 'cm_bkd', 'cm_msr', 'key', 'pair', 'type', 'agg'])
    parser.add_argument("--model_types", help="model_types", default="pivotTable")
    parser.add_argument("--model_dir", help="model_dir", default="model_new")
    parser.add_argument("--log_dir", help="log file path", default=None)
    parser.add_argument("--seed", help="random seed", type=int, default=2022)
    args = parser.parse_args()

    return args


def get_data():
    file_dir = args.file_dir

    # preprocess dataset
    train_set = MetadataDataset(os.path.join(file_dir, 'feature_train_2301'), dataset_name='Train set')
    valid_set = MetadataDataset(os.path.join(file_dir, 'feature_valid_2301'), dataset_name='Valid set')
    test_set = MetadataDataset(os.path.join(file_dir, 'feature_test_2301'), dataset_name='Test set')

    return train_set, valid_set, test_set


def fn_gbdt(params, save=False, args=None, model_dir=None, logger=None):
    """The classification function based on Gradient Boosting Decision Tree.

    Returns -acc_on_validation_set as the loss function for parameter search.
    If save == True, we train the model with all available data (training set + validation set + test set),
    and save the trained model in .pkl format.
    """

    gbdt = GradientBoostingClassifier(**params)

    gbdt.fit(train_features, train_labels)

    valid_pred = gbdt.predict(valid_features)
    metric = accuracy_score(valid_labels, valid_pred)
    print(f"Acc on validation set = {metric}")

    if save:
        test_pred = gbdt.predict(test_features)
        test_metric = accuracy_score(test_labels, test_pred)
        logger.info(f"model: GBDT, task: {args.task_name}, acc on test set = {test_metric}")

        with open(model_dir + f"/model_{args.task_name}_gbdt.pkl", 'wb') as f:
            pickle.dump(gbdt, f)

    return -metric


def fn_adaboost(params, save=False, args=None, model_dir=None, logger=None):
    """The classification function based on Adaboost.

    Returns -acc_on_validation_set as the loss function for parameter search.
    If save == True, we train the model with all available data (training set + validation set + test set),
    and save the trained model in .pkl format.
    """

    adaboost = AdaBoostClassifier(**params)

    adaboost.fit(train_features, train_labels)

    valid_pred = adaboost.predict(valid_features)
    metric = accuracy_score(valid_labels, valid_pred)
    print(f"Acc on validation set = {metric}")

    if save:
        test_pred = adaboost.predict(test_features)
        test_metric = accuracy_score(test_labels, test_pred)
        logger.info(f"model: AdaBoost, task: {args.task_name}, acc on test set = {test_metric}")

        with open(model_dir + f"/model_{args.task_name}_adaboost.pkl", 'wb') as f:
            pickle.dump(adaboost, f)

    return -metric


def fn_rf(params, save=False, args=None, model_dir=None, logger=None):
    """The classification function based on Random Forest.

    Returns -acc_on_validation_set as the loss function for parameter search.
    If save == True, we train the model with all available data (training set + validation set + test set),
    and save the trained model in .pkl format.
    """

    rf = RandomForestClassifier(**params)

    rf.fit(train_features, train_labels)

    valid_pred = rf.predict(valid_features)
    metric = accuracy_score(valid_labels, valid_pred)
    print(f"Acc on validation set = {metric}")

    if save:
        test_pred = rf.predict(test_features)
        test_metric = accuracy_score(test_labels, test_pred)
        logger.info(f"model: RF, task: {args.task_name}, acc on test set = {test_metric}")

        with open(model_dir + f"/model_{args.task_name}_rf.pkl", 'wb') as f:
            pickle.dump(rf, f)

    return -metric


def fn_nb(params, save=False, args=None, model_dir=None, logger=None):
    """The classification function based on Naive Bayes.

    Returns -acc_on_validation_set as the loss function for parameter search.
    If save == True, we train the model with all available data (training set + validation set + test set),
    and save the trained model in .pkl format.
    """

    nb = GaussianNB(**params)

    nb.fit(train_features, train_labels)

    valid_pred = nb.predict(valid_features)
    metric = accuracy_score(valid_labels, valid_pred)
    print(f"Acc on validation set = {metric}")

    if save:
        test_pred = nb.predict(test_features)
        test_metric = accuracy_score(test_labels, test_pred)
        logger.info(f"model: NB, task: {args.task_name}, acc on test set = {test_metric}")

        with open(model_dir + f"/model_{args.task_name}_nb.pkl", 'wb') as f:
            pickle.dump(nb, f)

    return -metric


def main(args, logger, train_set, valid_set, test_set):
    np.random.seed(args.seed)
    logger.info("Train() started!")
    global train_features, train_labels, valid_features, valid_labels, test_features, test_labels

    model_dir = args.model_dir

    if not os.path.exists(model_dir):
        os.mkdir(model_dir)


    max_evals = 1

    # Measure / Dimension Dichotomy
    args.task_name = 'msr'
    train_features, train_labels = train_set.get_msr_dim_dichotomy_dataset()
    valid_features, valid_labels = valid_set.get_msr_dim_dichotomy_dataset()
    test_features, test_labels = test_set.get_msr_dim_dichotomy_dataset()

    trials = Trials()
    best = fmin(fn=fn_gbdt, space=space_gbdt, algo=hyperopt.random.suggest, max_evals=max_evals)

    print('best', trials.argmin())
    fn_gbdt(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_adaboost, space=space_adaboost, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_adaboost(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    best = fmin(fn=fn_rf, space=space_rf, algo=hyperopt.random.suggest, max_evals=max_evals)
    print('best', best)
    fn_rf(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_nb, space=space_nb, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_nb(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """

    # Common Breakdown
    args.task_name = 'cm_bkd'
    train_features, train_labels = train_set.get_common_gby_dataset()
    valid_features, valid_labels = valid_set.get_common_gby_dataset()
    test_features, test_labels = test_set.get_common_gby_dataset()

    best = fmin(fn=fn_gbdt, space=space_gbdt, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_gbdt(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_adaboost, space=space_adaboost, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_adaboost(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    best = fmin(fn=fn_rf, space=space_rf, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_rf(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_nb, space=space_nb, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_nb(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """

    # Common Measure
    args.task_name = 'cm_msr'
    train_features, train_labels = train_set.get_common_msr_dataset()
    valid_features, valid_labels = valid_set.get_common_msr_dataset()
    test_features, test_labels = test_set.get_common_msr_dataset()

    best = fmin(fn=fn_gbdt, space=space_gbdt, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_gbdt(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_adaboost, space=space_adaboost, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_adaboost(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    best = fmin(fn=fn_rf, space=space_rf, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_rf(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_nb, space=space_nb, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_nb(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """

    # Primary Key
    args.task_name = 'key'
    train_features, train_labels = train_set.get_primary_key_dataset()
    valid_features, valid_labels = valid_set.get_primary_key_dataset()
    test_features, test_labels = test_set.get_primary_key_dataset()

    best = fmin(fn=fn_gbdt, space=space_gbdt, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_gbdt(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_adaboost, space=space_adaboost, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_adaboost(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    best = fmin(fn=fn_rf, space=space_rf, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_rf(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_nb, space=space_nb, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_nb(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """

    # Measure Pair
    args.task_name = 'pair'
    train_features, train_labels = train_set.get_msr_pair_dataset()
    valid_features, valid_labels = valid_set.get_msr_pair_dataset()
    test_features, test_labels = test_set.get_msr_pair_dataset()

    best = fmin(fn=fn_gbdt, space=space_gbdt, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_gbdt(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_adaboost, space=space_adaboost, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_adaboost(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    best = fmin(fn=fn_rf, space=space_rf, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_rf(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_nb, space=space_nb, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_nb(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """

    # Measure Type
    args.task_name = 'type'
    train_features, train_labels = train_set.get_msr_type_dataset()
    valid_features, valid_labels = valid_set.get_msr_type_dataset()
    test_features, test_labels = test_set.get_msr_type_dataset()

    best = fmin(fn=fn_gbdt, space=space_gbdt, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_gbdt(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_adaboost, space=space_adaboost, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_adaboost(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    best = fmin(fn=fn_rf, space=space_rf, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_rf(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_nb, space=space_nb, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_nb(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """

    # Aggregation
    args.task_name = 'agg'
    train_features, train_labels = train_set.get_agg_dataset()
    valid_features, valid_labels = valid_set.get_agg_dataset()
    test_features, test_labels = test_set.get_agg_dataset()

    best = fmin(fn=fn_gbdt, space=space_gbdt, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_gbdt(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_adaboost, space=space_adaboost, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_adaboost(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    best = fmin(fn=fn_rf, space=space_rf, algo=tpe.suggest, max_evals=max_evals)
    print('best', best)
    fn_rf(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """
    trials = Trials()
    best = fmin(fn=fn_nb, space=space_nb, algo=tpe.suggest, max_evals=max_evals, trials=trials)
    fn_nb(best, save=True, model_dir=model_dir, args=args, logger=logger)
    """


if __name__ == '__main__':
    args = get_argument()

    logger = logging.getLogger("MetaData")
    logger.setLevel(logging.INFO)
    if args.log_dir is not None:
        handler = logging.FileHandler(args.log_dir)
        handler.setLevel(logging.INFO)
        logger.addHandler(handler)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logger.addHandler(console)

    logger.info(f"Args: {args}")

    train_set, valid_set, test_set = get_data()
    train_features, train_labels, valid_features, valid_labels, test_features, test_labels = \
        None, None, None, None, None, None

    main(args, logger, train_set, valid_set, test_set)
