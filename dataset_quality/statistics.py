# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
import pandas as pd
from tqdm import tqdm
from collections import Counter

quality_inspection = '/Users/xinyihe/Library/CloudStorage/OneDrive-Microsoft/Metadata/Metadata_202301_ACL/quality_inspection/'
empty = []
msr_dim = [0, 0]
common = [0, 0]
agg = [0, 0]
pair = [0, 0]
for batch in tqdm(range(10)):
    files = os.listdir(os.path.join(quality_inspection, str(batch)))
    for file in files:
        field_label = pd.read_excel(os.path.join(quality_inspection, str(batch), file), "field label", header=0)
        # print(field_label)
        pair_label = pd.read_excel(os.path.join(quality_inspection, str(batch), file), "pair label", header=0)
        field_label = field_label.to_dict()
        if pd.isna(field_label["score"][0]):
            empty.append(batch)
            continue
        for i in range(len(field_label["task"])):
            if field_label["task"][i] == "Msr/Dim":
                msr_dim[0] += field_label["score"][i]
                msr_dim[1] += 1
            elif field_label["task"][i] == "Common field":
                common[0] += field_label["score"][i]
                common[1] += 1
            elif field_label["task"][i] == "Agg":
                agg[0] += field_label["score"][i]
                agg[1] += 1
        pair_label = pair_label.to_dict()
        for i in range(len(pair_label["score"])):
            if pd.isna(pair_label["score"][i]):
                continue
            pair[0] += pair_label["score"][i]
            pair[1] += 1

print(f"Batch doesn't finish: {Counter(empty)} ")
print(f"msr/dim: {msr_dim[0] / msr_dim[1]}({msr_dim[0]}/{msr_dim[1]})")
print(f"common: {common[0] / common[1]}({common[0]}/{common[1]})")
print(f"agg: {agg[0] / agg[1]}({agg[0]}/{agg[1]})")
print(f"pair: {pair[0] / pair[1]}({pair[0]}/{pair[1]})")
print(f"all: {sum([msr_dim[0], common[0], agg[0], pair[0]]) / sum([msr_dim[1], common[1], agg[1], pair[1]])}")
