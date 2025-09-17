# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import argparse
import csv
import json
import logging
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import TapasModel

import data.config as d_config
from data import Index, DEFAULT_LANGUAGES, DEFAULT_FEATURE_CHOICES, TYPE_MAP, FEATURE_MAP, INDEX_FEATURE, TRAIN_MODE, \
    ENTITY_TYPE, ENTITY_RECOGNITION
from data.util import load_json
from helper import construct_data_config
from metadata.metadata_data import MetadataTableFields, DEFAULT_CORPUS, get_corpus
from metadata.predict import predict
from model import get_metadata2_config, Metadata2, MetadataTapas
from model import get_tf_config, FieldRecognizer, DEFAULT_MODEL_SIZES, DEFAULT_MODEL_NAMES

tqdm.pandas(desc="progress")
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)


def get_arguments():
    parser = argparse.ArgumentParser()

    # Model choose configurations
    parser.add_argument("--model_name", choices=DEFAULT_MODEL_NAMES, default="tf", type=str)

    # Data and BERT configurations
    parser.add_argument("--model_size", choices=DEFAULT_MODEL_SIZES, required=True, type=str)
    parser.add_argument('-m', "--model_save_path", default="/storage/models/", type=str)
    parser.add_argument('--features', choices=DEFAULT_FEATURE_CHOICES, default="metadata-mul_bert", type=str,
                        help="Limit the data loading and control the feature ablation.")
    parser.add_argument("--num_workers", default=2, type=int, help="Number of workers (per GPU) for data loading.")
    parser.add_argument("--valid_batch_size", default=64, type=int, help="Batch size (per GPU) for validating.")

    # MetaData parameters: model loading path
    parser.add_argument("--model_load_path", type=str, required=True, help="The path to load metadata model")
    parser.add_argument("--mode", type=str, default="train-test", choices=TRAIN_MODE, help="The mode of training.")
    # Choose evaluation dataset
    parser.add_argument("--eval_dataset", type=str, required=True, choices=['test', 'valid', 'all', 'simple','train'],
                        default='test', help="The dataset to be evaluate.")

    parser.add_argument("--exp_name", type=str, default="", help="Experiment name for wandb")

    # Whether required prediction records
    parser.add_argument("--require_records", type=int, default=0, help="Whether need prediction records, "
                                                                       "0 for no, 1 for yes")
    parser.add_argument("--records4downstream_task", default=False, action='store_true', help="Whether need records for downstream tasks ")
    parser.add_argument("--require_df", default=False, action='store_true',
                        help="Whether keep data features of records")
    parser.add_argument("--eval_res_file", type=str, default="/data/statistics/")
    parser.add_argument("--tsne", default=False, action='store_true',
                        help="Whether to tsne. ")

    # Predict language
    parser.add_argument("--lang", "--specify_lang", choices=DEFAULT_LANGUAGES, default='en', type=str,
                        help="Specify the header language(s) to load tables.")

    parser.add_argument("--num_layers", type=int, default=2, help="Size of layers.")
    parser.add_argument("--num_hidden", type=int, default=96, help="Size of hidden layers.")
    parser.add_argument("--num_attention", type=int, default=8, help="Size of attention heads.")

    # Whether to use data features and number features in the model
    parser.add_argument("--use_df", default=False, action='store_true',
                        help="Whether to use data features in the model. ")
    parser.add_argument("--use_emb", default=False, action='store_true',
                        help="Whether to use embedding features in the model. ")
    parser.add_argument("--df_subset", type=int, nargs='*',
                        help="specify the subset of Data Features to use. ")
    parser.add_argument("--use_entity", default=False, action='store_true',
                        help="Whether to use entity in the model. ")
    parser.add_argument("--entity_type", choices=list(ENTITY_TYPE.keys()), default='transe100', type=str,
                        help="Specify the entity type.")
    parser.add_argument("--entity_emb_path", default='/storage1/Wikidata', type=str,
                        help="Entity embedding path.")
    parser.add_argument("--entity_recognition", choices=list(ENTITY_RECOGNITION.keys()), default='semtab', type=str,
                        help="Specify the entity recognition.")
    # Corpus
    parser.add_argument("--corpus", type=str, required=True, choices=DEFAULT_CORPUS,
                        help="The corpus for metadata task.")
    parser.add_argument("--chart_path", type=str, default="/storage/chart-202011/chart-202011",
                        help="The chart corpus path for metadata task, only take effect when --corpus == all")
    parser.add_argument("--pivot_path", type=str, default="/storage/pivot-20201029",
                        help="The pivot corpus path for metadata task, only take effect when --corpus == all")
    parser.add_argument("--vendor_path", type=str, default="/storage/vendor-202108",
                        help="The chart corpus path for metadata task, only take effect when --corpus == all")
    parser.add_argument("--t2d_path", type=str, default="/storage/t2d-202108",
                        help="The T2D corpus path for metadata task, only take effect when --corpus == all")
    parser.add_argument("--semtab_path", type=str, default="/storage/semtab_2110",
                        help="The semtab corpus path for metadata task, only take effect when --corpus == all")
    parser.add_argument("--corpus_path", type=str, default="/storage/chart-202011/chart-202011",
                        help="The corpus path for metadata task, only take effect when --corpus != all")

    # hyper-parameter for metadata2
    parser.add_argument("--tf1_layers", type=int, default=2, help="Layers for the first transformer")
    parser.add_argument("--tf2_layers", type=int, default=2, help="Layers for the second transformer")

    return parser.parse_args()


def draw_time_distribution(time, args, table_len):
    time.sort()
    time_distribution = [time[int(len(time) * i / 100)] for i in range(0, 100, 5)]
    time_distribution.append(time[-1])
    plt.figure()
    plt.plot(time_distribution, np.linspace(0, 1, 21))
    for x, y in zip(time_distribution, np.linspace(0, 1, 21)):
        plt.text(x, y, "%.2f" % x)

    plt.ylabel('Cumulative Distribution Probability')
    plt.xlabel('Cost time(s)')
    plt.savefig(args.eval_res_file + "time_distribution.jpg")

    plt.figure()

    plt.xlabel('time')
    plt.ylabel('table headers')
    plt.scatter(time, table_len)
    plt.savefig(args.eval_res_file + "time_headers.jpg")
    print(time_distribution)


# @profile
def run_predict(test_dataset, data_config, args, logger, wandb_log=False, dataset_name="all"):
    test_dataloader = DataLoader(test_dataset, batch_size=args.valid_batch_size, shuffle=False,
                                 num_workers=args.num_workers, collate_fn=test_dataset.collate)
    logger.info(f"Test set contains {len(test_dataset)} tables.")

    logger.info("Constructing transformer model...")
    if args.model_name == "tf":
        model_config = get_tf_config(data_config, args.model_size, args.num_layers, args.num_hidden, args.num_attention)
        model = FieldRecognizer(model_config)
    elif args.model_name == "metadata2":
        model_config = get_metadata2_config(data_config, args.tf1_layers, args.tf2_layers,
                                            args.use_df, args.use_emb, args.df_subset, args.model_size)
        if data_config.embed_model == "tapas-fine-tune":
            tapas_model = TapasModel.from_pretrained('google/tapas-base')
            model = Metadata2(model_config, tapas_model)
        else:
            model = Metadata2(model_config)
    elif args.model_name == "metadata_tapas":
        model_config = get_metadata2_config(data_config, args.tf1_layers, args.tf2_layers,
                                            args.use_df, args.use_emb, args.df_subset, args.model_size)
        if data_config.embed_model == "tapas-fine-tune":
            tapas_model = TapasModel.from_pretrained('google/tapas-base')
            model = MetadataTapas(model_config, tapas_model)
        else:
            raise NotImplementedError("Must fine tune tapas when use MetadataTapas model")
    logger.info("Transformer #parameters = {}".format(sum([param.nelement() for param in model.parameters()])))
    logger.info("TFConfig: {}".format(vars(model_config)))
    if wandb_log:
        wandb.config["model_config"] = vars(model_config)
        wandb.config["model_path"] = args.model_load_path

    df_pred, pair_pred, accuracy, predict_time = predict(test_dataloader, model, args.model_load_path,
                                                         simple=(True if args.eval_dataset == 'simple' else False),
                                                         use_df=args.use_df, tsne=args.tsne,
                                                         embed_model=data_config.embed_model, dataset_name=dataset_name)

    if args.require_records == 1:
        if args.records4downstream_task:
            records = {
                'TUID': [],
            }
            if args.require_df:
                for df in FEATURE_MAP:
                    records[df] = []
            for idx, table in tqdm(enumerate(test_dataset.table_list)):
                tUid = table.tUID
                for field_index in range(table.n_cols):
                    records["TUID"].append(tUid)

            df_field_info = pd.DataFrame(records)

            df = pd.concat([df_field_info, df_pred], axis=1)
            df.to_excel(args.eval_res_file + 'metadata_pred_all.xlsx', index=False)

        else:
            records = {
                'TUID': [],
                # 'oriUID': [],
                'Header': [],
                'FieldType': [],
                'FieldIndex': [],
                'record': [],
                'label_source': []
            }
            pair_record = {
                'TUID': [],
                # 'oriUID': [],
                'Header0': [],
                'Header1': [],
                'FieldType0': [],
                'FieldType1': [],
                'FieldIndex0': [],
                'FieldIndex1': [],
                'record0': [],
                'record1': []
            }
            if args.require_df:
                for df in FEATURE_MAP:
                    records[df] = []
            pair_idx = 0
            table_idx = None
            for idx, table in tqdm(enumerate(test_dataset.table_list)):
                corpus = test_dataset.corpus[idx]
                tUid = table.tUID
                # with open(test_dataset.configs[corpus].table_path(tUid), 'r',
                #           encoding=data_config.encoding) as f:
                #     tb = json.load(f)

                # Get table info
                with open(test_dataset.configs[corpus].vdr_table_path(tUid), 'r',
                          encoding=data_config.encoding) as f:
                    tb_info = json.load(f)
                fields = tb_info['fields']
                record_val = []
                shared_cells = []
                headers = []
                for field in fields:
                    if 'items' in field:
                        shared_cells.append(field['items']['sharedCells'])
                    else:
                        shared_cells.append([])
                    headers.append(field["name"].replace(',', ' ').replace('\n', ' '))
                for row in tb_info['records']:
                    record = []
                    for i, row_record in enumerate(row):
                        if row_record[0] == "x":
                            act_val = shared_cells[i][int(row_record[1])][1]
                        else:
                            act_val = row_record[1]
                        record.append(act_val)
                    record_val.append(record)
                field_data = table.field_space
                table_records = []
                for field_index in range(table.n_cols):
                    try:
                        table_record = ','.join([i[field_index] for i in record_val][:5])
                    except:
                        table_record = "None"
                    table_records.append(table_record)

                # Field record
                for field_index, field in enumerate(field_data.tokens):
                    # records['oriUID'].append(tb["tUid"])
                    f_cat = TYPE_MAP[field.field_type]
                    records['FieldType'].append(f_cat)
                    records['TUID'].append(f"{corpus}-{tUid}")
                    records['Header'].append(headers[field_index])
                    records['FieldIndex'].append(field_index)
                    records['record'].append(table_records[field_index])
                    records['label_source'].append(table.label_source[field_index])
                    if args.require_df:
                        for i, df in enumerate(field.data_features):
                            records[INDEX_FEATURE[i + 1]].append(df)

                # Pair record
                table_idx = pair_pred["table_idx"][pair_idx]
                while pair_idx < len(pair_pred["table_idx"]) and table_idx == pair_pred["table_idx"][pair_idx]:
                    pair_record['TUID'].append(f"{corpus}-{tUid}")
                    # pair_redord['oriUID'].append(tb["tUid"])
                    field_idx0 = pair_pred["pair_field0_idx"][pair_idx]
                    field_idx1 = pair_pred["pair_field1_idx"][pair_idx]
                    pair_record['Header0'].append(headers[field_idx0])
                    pair_record['Header1'].append(headers[field_idx1])
                    pair_record['FieldType0'].append(field_data.tokens[field_idx0].field_type)
                    pair_record['FieldType1'].append(field_data.tokens[field_idx1].field_type)
                    pair_record['FieldIndex0'].append(field_idx0)
                    pair_record['FieldIndex1'].append(field_idx1)
                    pair_record['record0'].append(table_records[field_idx0])
                    pair_record['record1'].append(table_records[field_idx1])

                    pair_idx += 1
            df_field_info = pd.DataFrame(records)
            df_pair_info = pd.DataFrame(pair_record)

            df = pd.concat([df_field_info, df_pred], axis=1)
            df.to_excel(args.eval_res_file + 'metadata_pred_all.xlsx', index=False)

            df_pair = pd.concat([df_pair_info, pair_pred], axis=1)
            df_pair.to_excel(args.eval_res_file + 'metadata_pred_pair.xlsx', index=False)

    if args.eval_dataset == 'simple':
        df = pd.DataFrame(
            [[predict_time[i], test_dataset.tUIDs[i], len(test_dataset.field_labels[i])] for i in
             range(len(predict_time))])
        df.to_excel(args.eval_res_file + 'metadata_predict_time.xlsx', index=False)
        draw_time_distribution(predict_time, args,
                               [len(test_dataset.field_labels[i]) for i in range(len(test_dataset.field_labels))])

    if args.tsne:
        labels = df_pred
        embedding = accuracy
        records = {
            'TUID': [],
            'Header': [],
            'FieldType': [],
        }
        if args.require_df:
            for df in FEATURE_MAP:
                records[df] = []
        for idx, table in enumerate(test_dataset.table_list):
            tUid = table.tUID
            with open(test_dataset.configs[test_dataset.corpus[idx]].table_path(tUid), 'r',
                      encoding=data_config.encoding) as f:
                tb = json.load(f)
            field_data = table.field_space
            field_index = 0
            for ori_field, field in zip(tb['fields'], field_data.tokens):
                f_cat = TYPE_MAP[field.field_type]
                records['FieldType'].append(f_cat)
                records['TUID'].append(tUid)
                header = ori_field['name'].replace(',', ' ')
                header = header.replace('\n', ' ')
                records['Header'].append(header)
                field_index += 1

        logger.info("Begin to save embedding for T-sne")
        with open('embedding.tsv', 'w', newline='') as csvfile:
            spamwriter = csv.writer(csvfile, delimiter='\t')
            for i in embedding[labels != -1]:
                spamwriter.writerow(list(i))
        with open('label.tsv', 'w', newline='') as csvfile:
            spamwriter = csv.writer(csvfile, delimiter='\t')
            spamwriter.writerow(['TUID', 'Header', 'FieldType', "label"])
            for i, j, k, l in zip(records['TUID'][labels != -1], records['TUID'][labels != -1],
                                  records['TUID'][labels != -1], labels[labels != -1]):
                spamwriter.writerow([i, j, k, l])
        return accuracy


if __name__ == "__main__":
    args = get_arguments()
    logger = logging.getLogger("MetaDataTraining")
    logger.info(f"MetaDataTraining Args: {args}")
    data_config = construct_data_config(args, False)
    if data_config.use_entity:
        d_config.ENTITY_EMBEDDING = data_config.get_entity_embedding(data_config.entity_path)
        d_config.ENTITY_MAP = data_config.get_entity_map(data_config.entity_map)
        d_config.RELATION_EMBEDDING = data_config.get_entity_embedding(data_config.relation_path)
        d_config.RELATION_MAP = data_config.get_entity_map(data_config.relation_map)
    logger.info("DataConfig: {}".format(vars(data_config)))
    # wandb init
    project = 'Metadata_paper'
    entity = ''
    group = ''
    # display_name = f'{args.model_name}-{args.features.split("-")[-1]}-entity{1 if data_config.use_entity else 0}-df{1 if data_config.use_data_features else 0}-{args.exp_name}'
    display_name = f"corpus[{args.corpus}]-model_size[{args.model_size}]"
    wandb.init(reinit=True, project=project, entity=entity,
               name=display_name, group=group, tags=["predict"])
    wandb.config["dlvm"] = None
    wandb.config["data_config"] = vars(data_config)
    wandb.config["args"] = vars(args)

    corpus = get_corpus(args)
    test_dataset = None
    for dataset, _ in corpus.values():
        data_config = deepcopy(data_config)
        data_config.corpus_path = dataset

        logger.info("Loading index...")
        index = Index(data_config)
        if args.eval_dataset == 'test':
            eval_suids = load_json(data_config.test_path(), encoding=data_config.encoding)
        elif args.eval_dataset == 'valid':
            eval_suids = load_json(data_config.valid_path(), encoding=data_config.encoding)
        elif args.eval_dataset == 'train':
            eval_suids = load_json(data_config.train_path(), encoding=data_config.encoding)
        elif args.eval_dataset == 'simple':
            if args.table_name is None:
                eval_suids = load_json(data_config.test_path(), encoding=data_config.encoding)
                eval_suids = [eval_suids[0]]
            else:
                eval_suids = [args.table_name]
            args.valid_batch_size = 1
        else:
            eval_suids = load_json(data_config.index_path(), encoding=data_config.encoding)

        if type(eval_suids[0]) == int:
            eval_suids = [str(e) for e in eval_suids]
        logger.info("Loading test data...")
        print(f"!!!!!!!!!{len(index.sUIDs2tUIDs(eval_suids))}")
        if test_dataset == None:
            test_dataset = MetadataTableFields(index.sUIDs2tUIDs(eval_suids), data_config, False)
        else:
            test_dataset.add(MetadataTableFields(index.sUIDs2tUIDs(eval_suids), data_config, False))

    run_predict(test_dataset, data_config, args, logger, True)
    wandb.log({"finish": True})
    wandb.finish()
