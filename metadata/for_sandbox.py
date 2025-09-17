# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import json

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from data.dataset import Field
from data.sequence import Sequence
from data.token import Token, Segment, FieldType
from helper import construct_data_config
from model import get_tf_config, FieldRecognizer


class pretend_args:
    def __init__(self):
        self.model_name = "tf"
        self.model_size = "customize"
        self.model_save_path = "/storage/models/"
        self.features = "metadata-fast-single"
        self.search_type = "pivotTable"
        self.previous_type = "pivotTable"
        self.unified_ana_token = False
        self.field_permutation = False
        self.num_workers = 2
        self.valid_batch_size = 1
        self.corpus_path = "/storage/mixed-metadata0809"
        self.model_load_path = '/storage/models/best_bert_0816.pt'
        self.mode = "train-test"
        self.eval_dataset = 'simple'
        self.lang = 't1'


class for_sandbox:
    def __init__(self, model_path, is_bert=False):
        args = pretend_args()
        if is_bert:
            args.data_constraint = "metadata-mul_bert"
        self.data_config = construct_data_config(args, False)
        model_config = get_tf_config(self.data_config, "customize", 3, 128, 8)
        self.model = FieldRecognizer(model_config)
        self.device = 'cpu'
        checkpoint = torch.load(model_path, map_location=torch.device(self.device))
        self.model.load_state_dict(checkpoint['module_state'])

    def predict(self, table_dicts, embedding):

        fields = [Field(fd['index']) for fd in table_dicts]
        # Get the header title embedding of each field
        if self.data_config.use_semantic_embeds:
            idx = 0
            for fd, embed in zip(table_dicts, embedding):
                fields[idx].embedding = embed[self.data_config.embed_layer][self.data_config.embed_reduce_type]
                idx += 1

        # Get the data characteristics of each field
        if self.data_config.use_data_features:
            for idx, fd in enumerate(table_dicts):
                fields[idx].features = np.array(self.data_config.data_cleanup_fn(fd["dataFeatures"]))

        # Get categorical features of each field
        for idx, fd in enumerate(table_dicts):
            if self.data_config.use_field_type:
                fields[idx].type = FieldType.from_raw_int(fd["type"])
            # if self.data_config.use_field_role:
            #     fields[idx].role = FieldRole.from_raw_bool(fd["inHeaderRegion"])

        tokens = [Token(field_index=field.idx, field_type=field.type,
                        semantic_embedding=field.embedding, data_characteristics=field.features)
                  for field in fields]
        action_space = Sequence(tokens, [Segment.FIELD] * len(tokens))
        pseudo_batch = [action_space.to_dict(len(action_space), None, True, False, self.data_config)]
        input_data = default_collate(pseudo_batch)
        predict = self.model(input_data)
        msr_pred = predict[0].argmax(dim=-1).squeeze(0).tolist()
        sum_pred = predict[2].argmax(dim=-1).squeeze(0).tolist()
        dim_scoring = predict[5][:, :, 1].squeeze(0).tolist()
        msr_scoring = predict[6][:, :, 1].squeeze(0).tolist()
        return {'isMeasure': msr_pred, 'isSum': sum_pred, 'dimScore': dim_scoring, 'msrScore': msr_scoring}


if __name__ == "__main__":
    with open('/storage/mixed-metadata0809/data/vdr10000.t0.DF.json', 'r', encoding='utf-8-sig') as f:
        table_dicts = json.load(f)["fields"]
    with open('/storage/mixed-metadata0809/embeddings/fasttext-1/vdr10000.EMB.json', "rb") as f:
        embedding = json.load(f)
    is_bert = False
    if is_bert:
        for_sandbox = for_sandbox('/storage/models/best_bert_0816.pt', True)
    else:
        for_sandbox = for_sandbox('/storage/models/best_EMB1_0925.pt')
    predict = for_sandbox.predict(table_dicts, embedding)
    print(predict)
    pred_json = json.dumps(predict)
    # print(predict)
