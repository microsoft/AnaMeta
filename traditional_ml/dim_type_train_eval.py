# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import argparse
import logging
import os
import pickle

from tqdm import tqdm
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import ParameterSampler

from datasets import MetadataDataset


def get_argument():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_dir", help="data file dir", default="/storage/")
    parser.add_argument("--model_dir", help="model_dir", default="model_new")
    parser.add_argument("--log_dir", help="log file path", default=None)
    parser.add_argument("--max_trials", help="max trials", type=int, default=100)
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


def train_gbdt(params, train_X, train_y, valid_X, valid_y):
    """The classification function based on Gradient Boosting Decision Tree.

    Returns -acc_on_validation_set as the loss function for parameter search.
    If save == True, we train the model with all available data (training set + validation set + test set),
    and save the trained model in .pkl format.
    """

    gbdt = GradientBoostingClassifier(**params)
    gbdt.fit(train_X, train_y)

    valid_pred = gbdt.predict(valid_X)
    acc = accuracy_score(valid_y, valid_pred)

    return gbdt, acc


def train_rf(params, train_X, train_y, valid_X, valid_y):
    """The classification function based on Gradient Boosting Decision Tree.

    Returns -acc_on_validation_set as the loss function for parameter search.
    If save == True, we train the model with all available data (training set + validation set + test set),
    and save the trained model in .pkl format.
    """

    rf = RandomForestClassifier(**params)
    rf.fit(train_X, train_y)

    valid_pred = rf.predict(valid_X)
    acc = accuracy_score(valid_y, valid_pred)

    return rf, acc


def randomized_search(param_grid, max_trial, model_name, task_name, model_dir, logger, seed,
                      train_X, train_y, valid_X, valid_y, test_X, complete_test_labels):
    rng = np.random.RandomState(seed)
    param_list = list(ParameterSampler(param_grid, n_iter=max_trial, random_state=rng))

    train_fn = {
        'GBDT': train_gbdt,
        'RF': train_rf
    }

    models = []
    history = []
    for param in tqdm(param_list):
        model, acc = train_fn[model_name](param, train_X, train_y, valid_X, valid_y)
        models.append(model)
        history.append(acc)

    best_id = np.argmax(history)

    best_model = models[best_id]
    best_valid_acc = history[best_id]

    test_pred = best_model.predict(test_X)

    correct_cnt = 0.0
    for i in range(len(complete_test_labels)):
        if test_pred[i] in complete_test_labels[i]:
            correct_cnt += 1

    test_acc = correct_cnt / len(complete_test_labels)

    logger.info(
        f"model: {model_name}, task: {task_name}, acc on valid set = {best_valid_acc}, acc on test set = {test_acc}")

    with open(model_dir + f"/model_{task_name}_{model_name}.pkl", 'wb') as f:
        pickle.dump(best_model, f)

    del models


def main(args, logger, train_set, valid_set, test_set):
    np.random.seed(args.seed)
    logger.info("Train() started!")

    model_dir = args.model_dir

    if not os.path.exists(model_dir):
        os.mkdir(model_dir)

    gbdt_param_grid = {
        'n_estimators': list(range(1, 11)), # [1, 20]
        'max_depth': list(range(1, 11)), # [1, 20]
        'min_samples_split': np.linspace(0.1, 1, 10),
    }

    rf_param_grid = {
        'n_estimators': list(range(1, 11)), # [1, 20]
        'max_depth': list(range(1, 11)),
        'max_features': list(range(1, 6)), # [1, 5]
    }

    max_trials = args.max_trials

    task_name = 'dim_type'

    train_features, train_labels, _ = train_set.get_dim_type_dataset()
    valid_features, valid_labels, _ = valid_set.get_dim_type_dataset()
    test_features, _, complete_test_labels = test_set.get_dim_type_dataset()

    randomized_search(gbdt_param_grid, max_trials, 'GBDT', task_name, args.model_dir, logger, args.seed,
                        train_features, train_labels, valid_features, valid_labels, test_features, complete_test_labels)

    randomized_search(rf_param_grid, max_trials, 'RF', task_name, args.model_dir, logger, args.seed, 
                        train_features, train_labels, valid_features, valid_labels, test_features, complete_test_labels)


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
    main(args, logger, train_set, valid_set, test_set)
