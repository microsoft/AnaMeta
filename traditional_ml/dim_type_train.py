# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import argparse
import logging
import os
import pickle

import numpy as np
from hyperopt import fmin, tpe, Trials
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from datasets import MetadataDataset
from params import space_rf, space_gbdt


def get_argument():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_dir", help="data file dir", default="/storage/")
    parser.add_argument("--model_name", help="model name", default="gbdt", choices=['gbdt', 'adaboost', 'rf', 'nb'])
    parser.add_argument("--model_types", help="model_types", default="pivotTable")
    parser.add_argument("--model_dir", help="model_dir", default="model_new")
    parser.add_argument("--log_dir", help="log file path", default=None)
    parser.add_argument("--seed", help="random seed", type=int, default=2022)
    args = parser.parse_args()

    return args


def get_data():
    file_dir = args.file_dir

    # preprocess dataset
    train_set = MetadataDataset(os.path.join(file_dir, 'dim_type_feature_train'), dataset_name='Train set')
    valid_set = MetadataDataset(os.path.join(file_dir, 'dim_type_feature_valid'), dataset_name='Valid set')
    test_set = MetadataDataset(os.path.join(file_dir, 'dim_type_feature_test'), dataset_name='Test set')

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
        correct_cnt = 0.0
        for i in range(len(complete_test_labels)):
            if test_pred[i] in complete_test_labels[i]:
                correct_cnt += 1
        test_metric = correct_cnt / len(complete_test_labels)
        logger.info(f"model: GBDT, task: {args.task_name}, acc on test set = {test_metric}")

        with open(model_dir + f"/model_{args.task_name}_gbdt.pkl", 'wb') as f:
            pickle.dump(gbdt, f)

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
        correct_cnt = 0.0
        for i in range(len(complete_test_labels)):
            if test_pred[i] in complete_test_labels[i]:
                correct_cnt += 1
        test_metric = correct_cnt / len(complete_test_labels)
        logger.info(f"model: RF, task: {args.task_name}, acc on test set = {test_metric}")

        with open(model_dir + f"/model_{args.task_name}_rf.pkl", 'wb') as f:
            pickle.dump(rf, f)

    return -metric


def main(args, logger, train_set, valid_set, test_set):
    np.random.seed(args.seed)
    logger.info("Train() started!")
    global train_features, train_labels, valid_features, valid_labels, test_features, test_labels, complete_test_labels

    model_dir = args.model_dir

    if not os.path.exists(model_dir):
        os.mkdir(model_dir)

    # Measure / Dimension Dichotomy
    args.task_name = 'dim_type'
    train_features, train_labels, _ = train_set.get_dim_type_dataset()
    valid_features, valid_labels, _ = valid_set.get_dim_type_dataset()
    test_features, test_labels, complete_test_labels = test_set.get_dim_type_dataset()

    trials = Trials()
    best = fmin(fn=fn_gbdt, space=space_gbdt, algo=tpe.suggest, max_evals=5, trials=trials)
    fn_gbdt(best, save=True, model_dir=model_dir, args=args, logger=logger)

    trials = Trials()
    best = fmin(fn=fn_rf, space=space_rf, algo=tpe.suggest, max_evals=5, trials=trials)
    fn_rf(best, save=True, model_dir=model_dir, args=args, logger=logger)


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
    train_features, train_labels, valid_features, valid_labels, test_features, test_labels, complete_test_labels = \
        None, None, None, None, None, None, None

    main(args, logger, train_set, valid_set, test_set)
