# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import json
import os
import pickle

import numpy as np
from tqdm import tqdm

from datasets import MetadataLabel


def load_model(model_path: str):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    return model


def process_table(file_path: str):
    with open(file_path, 'r', encoding='utf-8-sig') as f:
        data = json.load(f)

    # Skip dim 5 (aggrBayesLikeSum) and dim 6 (dmBayesLikeDimension) in data_characters
    field_features = np.concatenate(
        (np.array(data['inputs']['data_characters'])[:, 0:5], np.array(data['inputs']['data_characters'])[:, 7:],
         np.array(data['inputs']['categories'])), axis=1)
    label = data['outputs']

    return field_features, label


def main():
    root_dir = 'feature_test_2301/'
    gby_model = {}
    msr_model = {}
    key_model = {}
    # model_list = ['gbdt', 'rf', 'adaboost', 'nb']
    model_list = ['GBDT', 'RF']

    # Loads model.
    for model in model_list:
        gby_model[model] = load_model(f'./models_6/model_com_breakdown_{model}.pkl')
        msr_model[model] = load_model(f'./models_6/model_com_msr_{model}.pkl')
        key_model[model] = load_model(f'./models_6/model_natural_key_{model}.pkl')

    gby_total = 0.0
    gby_correct_at_1 = {model: 0.0 for model in model_list}
    gby_correct_at_3 = {model: 0.0 for model in model_list}
    msr_total = 0.0
    msr_correct_at_1 = {model: 0 for model in model_list}
    msr_correct_at_3 = {model: 0 for model in model_list}
    key_total = 0.0
    key_correct_at_1 = {model: 0 for model in model_list}
    key_correct_at_3 = {model: 0 for model in model_list}

    g = os.walk(root_dir)
    for _, _, file_list in g:
        for file_name in tqdm(file_list):
            features, labels = process_table(os.path.join(root_dir, file_name))

            # Common Breakdown
            if labels[0][MetadataLabel.Gby_score] != -1:  # This table is labelled.
                gby_total += 1
                for model in model_list:
                    predict = gby_model[model].predict_proba(features)[:, 1].squeeze()
                    selected_gby = predict.argsort()[-3:][::-1]
                    for i in range(3):
                        if labels[selected_gby[i]][MetadataLabel.Gby_score] == 1:
                            gby_correct_at_3[model] += 1
                            if i == 0:
                                gby_correct_at_1[model] += 1
                            break

            # Common Measure
            if labels[0][MetadataLabel.Msr_score] != -1:  # This table is labelled.
                msr_total += 1
                for model in model_list:
                    predict = msr_model[model].predict_proba(features)[:, 1].squeeze()
                    selected_msr = predict.argsort()[-3:][::-1]
                    for i in range(3):
                        if labels[selected_msr[i]][MetadataLabel.Msr_score] == 1:
                            msr_correct_at_3[model] += 1
                            if i == 0:
                                msr_correct_at_1[model] += 1
                            break

            # Primary Key
            if labels[0][MetadataLabel.Key_score] != -1:  # This table is labelled.
                key_total += 1
                for model in model_list:
                    predict = key_model[model].predict_proba(features)[:, 1].squeeze()
                    selected_key = predict.argsort()[-3:][::-1]
                    for i in range(3):
                        if labels[selected_key[i]][MetadataLabel.Key_score] == 1:
                            key_correct_at_3[model] += 1
                            if i == 0:
                                key_correct_at_1[model] += 1
                            break

    gby_recall_at_1 = {key: value / gby_total for (key, value) in gby_correct_at_1.items()}
    gby_recall_at_3 = {key: value / gby_total for (key, value) in gby_correct_at_3.items()}
    msr_recall_at_1 = {key: value / msr_total for (key, value) in msr_correct_at_1.items()}
    msr_recall_at_3 = {key: value / msr_total for (key, value) in msr_correct_at_3.items()}
    key_recall_at_1 = {key: value / key_total for (key, value) in key_correct_at_1.items()}
    key_recall_at_3 = {key: value / key_total for (key, value) in key_correct_at_3.items()}

    print(f'common breakdown, recall@1: {gby_recall_at_1}, recall@3: {gby_recall_at_3}')
    print(f'common measure, recall@1: {msr_recall_at_1}, recall@3: {msr_recall_at_3}')
    print(f'primary key, recall@1: {key_recall_at_1}, recall@3: {key_recall_at_3}')


if __name__ == '__main__':
    main()
