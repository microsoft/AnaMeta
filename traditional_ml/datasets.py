# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import json
import os
from enum import IntEnum

import numpy as np
from tqdm import tqdm


class MetadataLabel(IntEnum):
    """Metadata label format for a field."""

    Dim_label = 0
    Msr_label = 1
    Gby_score = 2
    Key_score = 3
    Msr_score = 4
    Msr_type_subcategory = 5
    Msr_type_category = 6
    Agg_label_start = 7
    Agg_label_end = 15
    Dim_type_start = 16
    Dim_type_end = 35


class SubCategory(IntEnum):
    Others = 0
    Spatial_Length = 1
    Spatial_Area = 2
    Spatial_Volume = 3
    Time_TimeInterval = 4
    Time_Frequency = 5
    Matter_Mass = 6
    Thermodynamics_Pressure = 7
    Ele_Energy = 8
    Ele_Power = 9
    Money = 10
    Data = 11
    Unitless_Quantity = 12
    Unitless_Rank = 13
    Unitless_Score = 14
    Unitless_Ratio = 15
    Unitless_Factor = 16
    Unitless_Angle = 17
    Thermodynamics_Temperature = 18
    Mechanics_Speed = 19


class MetadataDataset:
    def __init__(self, data_dir: str, dataset_name: str):
        self.dataset_name = dataset_name

        self.field_features = []  # (data_characters, categories)
        self.outputs = []
        self.pair_features = []  # (data_characters0, categories0, data_characters1, categories1)
        self.pair_labels = []

        # Skip dim 5 (aggrBayesLikeSum) and dim 6 (dmBayesLikeDimension) in data_characters
        for _, _, file_list in os.walk(data_dir):
            for file_name in tqdm(file_list):
                with open(os.path.join(data_dir, file_name), 'r', encoding='utf-8-sig') as f:
                    data = json.load(f)
                self.field_features.append(np.concatenate(
                    (np.array(data['inputs']['data_characters'])[:, 0:5],
                     np.array(data['inputs']['data_characters'])[:, 7:], np.array(data['inputs']['categories'])),
                    axis=1))
                self.outputs.extend(data['outputs'])
                for idx, label in enumerate(data['pair_label']):
                    if label == -1:
                        continue
                    pair = data['pair_idx'][idx]
                    pair_feature = data['inputs']['data_characters'][pair[0]][0:5] + \
                                   data['inputs']['data_characters'][pair[0]][7:] + data['inputs']['categories'][
                                       pair[0]] + \
                                   data['inputs']['data_characters'][pair[1]][0:5] + \
                                   data['inputs']['data_characters'][pair[1]][7:] + data['inputs']['categories'][
                                       pair[1]]
                    self.pair_features.append(pair_feature)
                    self.pair_labels.append(label)

        self.field_features = np.concatenate(self.field_features)
        self.pair_features = np.array(self.pair_features)
        self.pair_labels = np.array(self.pair_labels)

    def get_msr_dim_dichotomy_dataset(self):
        sifted_idx = []
        labels = []
        positive_cnt = 0
        negative_cnt = 0
        invalid_cnt = 0

        for i in range(len(self.outputs)):
            if self.outputs[i][MetadataLabel.Msr_label] == 1:
                sifted_idx.append(i)
                labels.append(1)
                positive_cnt += 1
            elif self.outputs[i][MetadataLabel.Msr_label] == 0 and self.outputs[i][MetadataLabel.Dim_label] == 1:
                sifted_idx.append(i)
                labels.append(0)
                negative_cnt += 1
            elif self.outputs[i][MetadataLabel.Msr_label] == -1 or (
                    self.outputs[i][MetadataLabel.Dim_label] == 0 and self.outputs[i][MetadataLabel.Msr_label] == 0):
                invalid_cnt += 1
            else:
                raise ValueError('Invalid value in outputs!')

        print(
            f'{self.dataset_name} statistics for msr/dim dichotomy: #positive = {positive_cnt}, '
            f'#negative = {negative_cnt}, #invalid = {invalid_cnt}')

        return self.field_features[sifted_idx], np.array(labels)

    def get_common_gby_dataset(self):
        sifted_idx = []
        labels = []
        positive_cnt = 0
        negative_cnt = 0
        invalid_cnt = 0

        for i in range(len(self.outputs)):
            if self.outputs[i][MetadataLabel.Gby_score] == 0:
                sifted_idx.append(i)
                labels.append(0)
                negative_cnt += 1
            elif self.outputs[i][MetadataLabel.Gby_score] == 1:
                sifted_idx.append(i)
                labels.append(1)
                positive_cnt += 1
            elif self.outputs[i][MetadataLabel.Gby_score] == -1:
                invalid_cnt += 1
            else:
                raise ValueError('Invalid value in outputs!')

        print(
            f'{self.dataset_name} statistics for common breakdown: #positive = {positive_cnt}, '
            f'#negative = {negative_cnt}, #invalid = {invalid_cnt}')

        return self.field_features[sifted_idx], np.array(labels)

    def get_common_msr_dataset(self):
        sifted_idx = []
        labels = []
        positive_cnt = 0
        negative_cnt = 0
        invalid_cnt = 0

        for i in range(len(self.outputs)):
            if self.outputs[i][MetadataLabel.Msr_score] == 0:
                sifted_idx.append(i)
                labels.append(0)
                negative_cnt += 1
            elif self.outputs[i][MetadataLabel.Msr_score] == 1:
                sifted_idx.append(i)
                labels.append(1)
                positive_cnt += 1
            elif self.outputs[i][MetadataLabel.Msr_score] == -1:
                invalid_cnt += 1
            else:
                raise ValueError('Invalid value in outputs!')

        print(
            f'{self.dataset_name} statistics for common measure: #positive = {positive_cnt}, '
            f'#negative = {negative_cnt}, #invalid = {invalid_cnt}')

        return self.field_features[sifted_idx], np.array(labels)

    def get_primary_key_dataset(self):
        sifted_idx = []
        labels = []
        positive_cnt = 0
        negative_cnt = 0
        invalid_cnt = 0

        for i in range(len(self.outputs)):
            if self.outputs[i][MetadataLabel.Key_score] == 0:
                sifted_idx.append(i)
                labels.append(0)
                negative_cnt += 1
            elif self.outputs[i][MetadataLabel.Key_score] == 1:
                sifted_idx.append(i)
                labels.append(1)
                positive_cnt += 1
            elif self.outputs[i][MetadataLabel.Key_score] == -1:
                invalid_cnt += 1
            else:
                raise ValueError('Invalid value in outputs!')

        print(
            f'{self.dataset_name} statistics for primary key: #positive = {positive_cnt}, '
            f'#negative = {negative_cnt}, #invalid = {invalid_cnt}')

        return self.field_features[sifted_idx], np.array(labels)

    def get_msr_type_dataset(self):
        sifted_idx = []
        labels = []
        valid_cnt = {i: 0 for i in range(20)}
        invalid_cnt = 0
        valid_types = set(item.value for item in MetadataLabel)

        for i in range(len(self.outputs)):
            if self.outputs[i][MetadataLabel.Msr_type_subcategory] not in valid_types:
                invalid_cnt += 1
            else:
                sifted_idx.append(i)
                labels.append(self.outputs[i][MetadataLabel.Msr_type_subcategory])
                valid_cnt[self.outputs[i][MetadataLabel.Msr_type_subcategory]] += 1

        print(f'{self.dataset_name} statistics for measure type: #valid = {valid_cnt}, #invalid = {invalid_cnt}')

        return self.field_features[sifted_idx], np.array(labels)

    def get_agg_dataset(self):
        sifted_idx = []
        labels = []
        valid_cnt = {i: 0 for i in range(9)}
        invalid_cnt = 0

        for i in range(len(self.outputs)):
            flag = False
            for idx, value in enumerate(
                    self.outputs[i][MetadataLabel.Agg_label_start:(MetadataLabel.Agg_label_end + 1)]):
                if value == 1:
                    sifted_idx.append(i)
                    labels.append(idx)
                    valid_cnt[idx] += 1
                    flag = True
                    break
            if not flag:
                invalid_cnt += 1

        print(f'{self.dataset_name} statistics for aggregation ranking: #valid = {valid_cnt}, #invalid = {invalid_cnt}')

        return self.field_features[sifted_idx], np.array(labels)

    def get_msr_pair_dataset(self):
        print(f'{self.dataset_name} statistics for measure pair: #positive = {(self.pair_labels == 1).sum()}, '
              f'#negative = {(self.pair_labels == 0).sum()}')
        return self.pair_features, self.pair_labels

    def get_dim_type_dataset(self):
        sifted_idx = []
        labels = []
        labels_for_training = []
        valid_cnt = 0
        invalid_cnt = 0

        for i in range(len(self.outputs)):
            label = []
            for j in range(MetadataLabel.Dim_type_start, MetadataLabel.Dim_type_end + 1):
                if self.outputs[i][j] != -1:
                    label.append(self.outputs[i][j])
            if len(label) == 0:
                invalid_cnt += 1
            else:
                valid_cnt += 1
                sifted_idx.append(i)
                labels.append(label)
                labels_for_training.append(label[0])

        print(
            f'{self.dataset_name} statistics for dimension type: #valid = {valid_cnt}, #invalid = {invalid_cnt}')

        return self.field_features[sifted_idx], np.array(labels_for_training), labels


    def get_dataset(self, type:str):
        
        mapping = {
            'msr': self.get_msr_dim_dichotomy_dataset, 
            'natural_key':self.get_primary_key_dataset,
            'com_breakdown':self.get_common_gby_dataset,
            'com_msr': self.get_common_msr_dataset,
            'msr_type':self.get_msr_type_dataset,
            'msr_pair':self.get_msr_pair_dataset,
            'agg':self.get_agg_dataset
            }

        return mapping[type]()