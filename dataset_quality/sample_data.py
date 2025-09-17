# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
import pandas as pd
from tqdm import tqdm
import json
from enum import IntEnum

corpus = "0"
if corpus == "0":
    chart_path = '/storage/chart-mj-202211'
else:
    chart_path = '/storage/pivot-mj-202211'
feature_path = '/storage/feature_train_2301'
quality_inspection = '/storage/quality_inspection'
os.makedirs(quality_inspection, exist_ok=True)


class Metadata_Label(IntEnum):
    Dim_label = 0
    Msr_label = 1
    Gby_score = 2
    Key_score = 3
    Msr_score = 4
    Msr_type_subcategory = 5
    Msr_type_category = 6
    Agg_label_start = 7
    Agg_label_end = 15


AGG = [
    "Sum",
    "Average",
    "Max",
    "Min",
    "Product",
    "StdDev",
    "StdDevP",
    "Var",
    "VarP",
]

with open(os.path.join(chart_path, 'index', 'train_suid.json'), 'r', encoding='utf-8-sig') as f:
    schema_list = json.load(f)
batch = 0
chart_num = 0
id = 0
os.makedirs(os.path.join(quality_inspection, str(batch)), exist_ok=True)
while chart_num < 50:
    print(f"id: {id}, chart_num: {chart_num}")
    schema = schema_list[id]
    if not os.path.exists(os.path.join(feature_path, f'{corpus}-{schema}.t0.json')):
        id += 1
        continue
    csv_data = pd.read_csv(os.path.join(chart_path, 'csv', f'{schema}.t0.csv'))
    with open(os.path.join(feature_path, f'{corpus}-{schema}.t0.json'), 'r', encoding='utf-8-sig') as f:
        label = json.load(f)
    field_label = pd.DataFrame(
        {
            "field_id": [],
            "task": [],
            "label": [],
            "score": []
        }
    )
    pair_label = pd.DataFrame(
        {
            "field_id0": [],
            "field_id1": [],
            "Is pair?": [],
            "score": []
        }
    )
    for i in range(len(label["outputs"])):
        if label["outputs"][i][Metadata_Label.Msr_label] == 1:
            field_label.loc[len(field_label.index)] = [i, "Msr/Dim", "Msr", '']
        elif label["outputs"][i][Metadata_Label.Dim_label] == 1:
            field_label.loc[len(field_label.index)] = [i, "Msr/Dim", "Dim", '']

        if label['outputs'][i][Metadata_Label.Msr_score] == 1:
            field_label.loc[len(field_label.index)] = [i, "Common field", "Common msr", '']
        elif label["outputs"][i][Metadata_Label.Gby_score] == 1:
            field_label.loc[len(field_label.index)] = [i, "Common field", "Common group by", '']
        elif label["outputs"][i][Metadata_Label.Key_score] == 1:
            field_label.loc[len(field_label.index)] = [i, "Common field", "Natural key", '']

        if sum(label["outputs"][i][Metadata_Label.Agg_label_start:Metadata_Label.Agg_label_end]) > 0:
            field_label.loc[len(field_label.index)] = [i, "Agg", AGG[
                label["outputs"][i][Metadata_Label.Agg_label_start:Metadata_Label.Agg_label_end].index(1)], '']

    for i in range(len(label["pair_label"])):
        if label["pair_label"][i] == 1:
            pair_label.loc[len(pair_label.index)] = [label["pair_idx"][i][0], label["pair_idx"][i][1], "Yes", '']

    with pd.ExcelWriter(os.path.join(quality_inspection, str(batch), f'{corpus}-{schema}.t0.xlsx')) as writer:
        csv_data.to_excel(writer, sheet_name="table", index=False)
        field_label.to_excel(writer, sheet_name="field label", index=False)
        pair_label.to_excel(writer, sheet_name="pair label", index=False)

    if chart_num % 5 == 4:
        batch += 1
        os.makedirs(os.path.join(quality_inspection, str(batch)), exist_ok=True)
    id += 1
    chart_num += 1
