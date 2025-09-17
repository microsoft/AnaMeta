# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import argparse
import logging
import os
from copy import deepcopy
from os import getpid

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import wandb
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import data.config as d_config
from data import Index, DEFAULT_LANGUAGES, DEFAULT_FEATURE_CHOICES, TRAIN_MODE, ENTITY_TYPE, \
    ENTITY_RECOGNITION
from data.dataset import COPY_TIMES, T1_LANGUAGES
from data.util import load_json, dump_json
from helper import construct_data_config
from metadata.column_type.column_type_dataset import split_train_valid_test_schema
from metadata.metadata_data import MetadataTableFields, get_corpus
from metadata.run_predict import run_predict
from metadata.train import train
from metadata.utils import build_model
from model import DEFAULT_MODEL_SIZES, DEFAULT_MODEL_NAMES

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)


def get_arguments():
    parser = argparse.ArgumentParser()

    # Model choose configurations
    parser.add_argument("--model_name", choices=DEFAULT_MODEL_NAMES, default="tf", type=str)

    # Data and BERT configurations
    parser.add_argument("--model_size", choices=DEFAULT_MODEL_SIZES, required=True, type=str)
    parser.add_argument('-m', "--model_save_path", default="/storage1/models/", type=str)
    parser.add_argument('--features', choices=DEFAULT_FEATURE_CHOICES, default="all-mul_bert", type=str,
                        help="Limit the data loading and control the feature ablation.")
    parser.add_argument('--copy', default=False, action='store_true',
                        help="Whether to copy different languages.")

    # Training configurations
    parser.add_argument("--epochs", default=30, type=int, help="Number of epoch for pretrain.")
    parser.add_argument('--restart_epoch', default=-1, type=int, metavar='N',
                        help='if the pretrain model is from an interrupted model saved by this script, '
                             'reload and restart from next epoch')
    parser.add_argument('--nprocs', default=torch.cuda.device_count(), type=int, metavar='N',
                        help='number of processes, one for each GPU.')
    parser.add_argument('--apex', default=False, dest='apex', action='store_true',
                        help="Use NVIDIA Apex DistributedDataParallel instead of the PyTorch one.")
    parser.add_argument("--num_workers", default=2, type=int, help="Number of workers (per GPU) for data loading.")
    # parser.add_argument("--negative_weight", default=0.2, type=float, help="Negative class weight for NLLLoss.")
    parser.add_argument("--train_batch_size", default=64, type=int, help="Batch size (per GPU) for training.")
    parser.add_argument("--valid_batch_size", default=64, type=int, help="Batch size (per GPU) for validating.")
    parser.add_argument("--eval_dataset", type=str, required=False, choices=['test', 'valid', 'all', 'simple'],
                        default='test', help="The dataset to be evaluate.")

    # Other configurations
    parser.add_argument("--log_freq", type=int, default=2000, help="frequency of logging")
    parser.add_argument("--summary_path", default="/storage/summaries/", type=str, help='tensorboard summary path')
    parser.add_argument("--exp_name", type=str, default="", help="Experiment name for wandb")

    parser.add_argument("--model_load_path", type=str, help="Model loading path, if fine-tuning")
    parser.add_argument("--mode", type=str, default="general", choices=TRAIN_MODE, help="The mode of training.")
    # MetaData parameters: different weights for training.
    parser.add_argument("--msr_pos_weight", type=float, required=True, help="Positive weight for measure task.")
    parser.add_argument("--sum_pos_weight", type=float, required=True, help="Positive weight for sum task.")
    parser.add_argument("--avg_neg_weight", type=float, required=True, help="Negative weight for average task.")
    parser.add_argument("--both_neg_weight", type=float, required=True, help="Weight for both fields")
    parser.add_argument("--no_label_weight", type=float, required=True, help="Weight for no labeled fields"
                                                                             "in dimension and measure scoring task")
    parser.add_argument("--train_epochs", type=int, default=30, help="Training epochs.")
    parser.add_argument("--save_model_freq", type=int, default=1, help="Frequency to save model.")
    parser.add_argument("--lang", "--specify_lang", choices=DEFAULT_LANGUAGES, default='en', type=str,
                        help="Specify the header language(s) to load tables.")

    parser.add_argument("--num_layers", type=int, default=2, help="Size of layers.")
    parser.add_argument("--num_hidden", type=int, default=96, help="Size of hidden layers.")
    parser.add_argument("--num_attention", type=int, default=8, help="Size of attention heads.")

    # Whether required prediction records
    parser.add_argument("--require_records", type=int, default=0, help="Whether need prediction records, "
                                                                       "0 for no, 1 for yes")
    parser.add_argument("--require_df", default=False, action='store_true',
                        help="Whether keep data features of records")
    parser.add_argument("--tsne", default=False, action='store_true',
                        help="Whether to tsne. ")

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
    parser.add_argument("--corpus", type=str, required=True,  # choices=DEFAULT_CORPUS,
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


def prepare_data(tUIDs: list, is_train: bool, args):
    data_config = construct_data_config(args, is_train)

    dataset = MetadataTableFields(tUIDs, data_config, is_train=is_train)
    dist_sampler = DistributedSampler(dataset)  # We assume dist is available here, otherwise set num_replica and rank!
    batch_size = args.train_batch_size if is_train else args.valid_batch_size
    data_loader = DataLoader(dataset, batch_size=batch_size, sampler=dist_sampler, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True, collate_fn=dataset.collate)

    return dataset, data_loader, dist_sampler


def get_kfold_tUIDs(k_folds_data, fold_num, dataset, times, languages=T1_LANGUAGES):
    '''
    To prepare tUIDs for training and validation of k-folds and find testing k-folds with specific languages and dataset.
    :param k_folds_data: To store the tUIDs after k-fold.
    :param fold_num: The number of folds.
    :param dataset: The type of dataset that the extracted tUIDs should come from.
    :param times: Times of repetition.
    :param languages: Language that the extracted tUIDs should be.
    '''
    k_folds = KFold(n_splits=fold_num, shuffle=False)
    for lang in languages:
        k_folds_count = 0
        tUIDs = index.get_tUIDs(lang=lang, dataset=dataset)
        for i in range(times):
            for train_index, valid_index in k_folds.split(tUIDs):
                k_folds_data['train'][k_folds_count].extend([tUIDs[i] for i in train_index] * COPY_TIMES[dataset][lang])
                k_folds_data['valid'][k_folds_count][lang].extend([tUIDs[i] for i in valid_index])
                k_folds_data[f'test_{dataset}'][k_folds_count][lang].extend([tUIDs[i] for i in valid_index])
                k_folds_count += 1


def main(rank, args):
    logger = logging.getLogger(f"MetaDataTraining({rank}@{getpid()})")
    logger.info("Train() started!")
    device = torch.device("cuda:{}".format(rank) if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    torch.cuda.set_device(device)
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group(backend=dist.Backend.NCCL, world_size=args.nprocs, rank=rank)

    data_config = construct_data_config(args)

    if data_config.use_entity:
        d_config.ENTITY_EMBEDDING = data_config.get_entity_embedding(data_config.entity_path)
        d_config.ENTITY_MAP = data_config.get_entity_map(data_config.entity_map)
        d_config.RELATION_EMBEDDING = data_config.get_entity_embedding(data_config.relation_path)
        d_config.RELATION_MAP = data_config.get_entity_map(data_config.relation_map)
    if not args.use_emb:
        data_config.use_semantic_embeds = False
    logger.info("DataConfig: {}".format(vars(data_config)))

    # wandb init
    if rank == 0:
        wandb.login()
        project = ''
        entity = ''
        group = ''
        # display_name = f'{args.model_name}-{args.features.split("-")[-1]}-entity{1 if data_config.use_entity else 0}-df{1 if data_config.use_data_features else 0}-{args.exp_name}'
        display_name = f"corpus[{args.corpus}]-mode[{args.mode}]"
        wandb.init(reinit=True, project=project, entity=entity,
                   name=display_name, group=group, tags=["train"])
        wandb.config["dlvm"] = None
        wandb.config["data_config"] = vars(data_config)
        wandb.config["args"] = vars(args)

    if args.mode == "dump_split_index":
        logger.info("Prepare chart data...")
        chart_config = deepcopy(data_config)
        chart_config.corpus_path = args.chart_path
        index_chart = Index(chart_config, rank)
        dump_json(chart_config.train_path(), list(set([i.split('.')[0] for i in index_chart.train_tUIDs()])),
                  encoding=data_config.encoding)
        dump_json(chart_config.valid_path(), list(set([i.split('.')[0] for i in index_chart.valid_tUIDs()])),
                  encoding=data_config.encoding)
        dump_json(chart_config.test_path(), list(set([i.split('.')[0] for i in index_chart.test_tUIDs()])),
                  encoding=data_config.encoding)
        logger.info(
            f"Chart: There are {len(list(set([i.split('.')[0] for i in index_chart.train_tUIDs()])))} schema in train,"
            f"{len(list(set([i.split('.')[0] for i in index_chart.valid_tUIDs()])))} schema in valid,"
            f"{len(list(set([i.split('.')[0] for i in index_chart.test_tUIDs()])))} schema in test")

        logger.info("Prepare pivot data...")
        pivot_config = deepcopy(data_config)
        pivot_config.corpus_path = args.pivot_path
        index_pivot = Index(pivot_config, rank)
        dump_json(pivot_config.train_path(), list(set([i.split('.')[0] for i in index_pivot.train_tUIDs()])),
                  encoding=data_config.encoding)
        dump_json(pivot_config.valid_path(), list(set([i.split('.')[0] for i in index_pivot.valid_tUIDs()])),
                  encoding=data_config.encoding)
        dump_json(pivot_config.test_path(), list(set([i.split('.')[0] for i in index_pivot.test_tUIDs()])),
                  encoding=data_config.encoding)
        logger.info(
            f"Pivot: There are {len(list(set([i.split('.')[0] for i in index_pivot.train_tUIDs()])))} schema in train,"
            f"{len(list(set([i.split('.')[0] for i in index_pivot.valid_tUIDs()])))} schema in valid,"
            f"{len(list(set([i.split('.')[0] for i in index_pivot.test_tUIDs()])))} schema in test")

        logger.info("Prepare vendor data...")
        vendor_config = deepcopy(data_config)
        vendor_config.corpus_path = args.vendor_path
        index_vendor = Index(vendor_config, rank)
        vendor_dataset = MetadataTableFields(index_vendor.get_tUIDs(), vendor_config, is_train=True)

        logger.info("Prepare T2D data...")
        t2d_config = deepcopy(data_config)
        t2d_config.corpus_path = args.t2d_path
        index_t2d = Index(t2d_config, rank)
        t2d_dataset = MetadataTableFields(index_t2d.get_tUIDs(), t2d_config, is_train=True)

        vendor_dataset.add(t2d_dataset)
        train_tuids, valid_tuids, test_tuids, _ = split_train_valid_test_schema(vendor_dataset,
                                                                                [data_config.train_ratio,
                                                                                 data_config.valid_ratio,
                                                                                 data_config.test_ratio])
        dump_json(t2d_config.train_path(), [x.split('-')[1] for x in train_tuids if x[0] == '1'],
                  encoding=data_config.encoding)
        dump_json(t2d_config.valid_path(), [x.split('-')[1] for x in valid_tuids if x[0] == '1'],
                  encoding=data_config.encoding)
        dump_json(t2d_config.test_path(), [x.split('-')[1] for x in test_tuids if x[0] == '1'],
                  encoding=data_config.encoding)
        logger.info(f"T2D: There are {len([x.split('-')[1] for x in train_tuids if x[0] == '1'])} schema in train,"
                    f"{len([x.split('-')[1] for x in valid_tuids if x[0] == '1'])} schema in valid,"
                    f"{len([x.split('-')[1] for x in test_tuids if x[0] == '1'])} schema in test")

        dump_json(vendor_config.train_path(), [x.split('-')[1] for x in train_tuids if x[0] == '0'],
                  encoding=data_config.encoding)
        dump_json(vendor_config.valid_path(), [x.split('-')[1] for x in valid_tuids if x[0] == '0'],
                  encoding=data_config.encoding)
        dump_json(vendor_config.test_path(), [x.split('-')[1] for x in test_tuids if x[0] == '0'],
                  encoding=data_config.encoding)
        logger.info(
            f"Vendor: There are {len([x.split('-')[1] for x in train_tuids if x[0] == '0'])} schema in train,"
            f"{len([x.split('-')[1] for x in valid_tuids if x[0] == '0'])} schema in valid,"
            f"{len([x.split('-')[1] for x in test_tuids if x[0] == '0'])} schema in test")

        logger.info("Prepare semtab data...")
        semtab_config = deepcopy(data_config)
        semtab_config.corpus_path = args.semtab_path
        index_semtab = Index(semtab_config, rank)
        semtab_dataset = MetadataTableFields(index_semtab.get_tUIDs(), semtab_config, is_train=True)

        train_tuids, valid_tuids, test_tuids, _ = split_train_valid_test_schema(semtab_dataset,
                                                                                [data_config.train_ratio,
                                                                                 data_config.valid_ratio,
                                                                                 data_config.test_ratio])
        dump_json(semtab_config.train_path(), [x.split('-')[1] for x in train_tuids],
                  encoding=data_config.encoding)
        dump_json(semtab_config.valid_path(), [x.split('-')[1] for x in valid_tuids],
                  encoding=data_config.encoding)
        dump_json(semtab_config.test_path(), [x.split('-')[1] for x in test_tuids],
                  encoding=data_config.encoding)
        logger.info(
            f"Semtab: There are {len([x.split('-')[1] for x in train_tuids])} schema in train,"
            f"{len([x.split('-')[1] for x in valid_tuids])} schema in valid,"
            f"{len([x.split('-')[1] for x in test_tuids])} schema in test")

    else:
        corpus = get_corpus(args)
        logger.info(f"Corpus: {list(corpus.keys())}")
        train_dataset_all = None
        valid_dataset_all = None
        for dataset, copy_times in corpus.values():
            data_config = deepcopy(data_config)
            data_config.corpus_path = dataset
            logger.info("Loading index...")
            index = Index(data_config, rank)
            # Training, validation and testing in turn
            logger.info("Loading training data...")
            train_index = load_json(data_config.train_path(), encoding=data_config.encoding)
            train_dataset = MetadataTableFields(index.sUIDs2tUIDs(train_index), data_config, is_train=True)
            train_dataset.copy(copy_times)
            logger.info("Loading validation data...")
            valid_index = load_json(data_config.valid_path(), encoding=data_config.encoding)
            valid_dataset = MetadataTableFields(index.sUIDs2tUIDs(valid_index), data_config, is_train=False)
            if train_dataset_all == None:
                train_dataset_all = train_dataset
                valid_dataset_all = valid_dataset
            else:
                train_dataset_all.add(train_dataset)
                valid_dataset_all.add(valid_dataset)

        logger.info("DataLoader...")
        train_sampler = DistributedSampler(
            train_dataset_all)  # We assume dist is available here, otherwise set num_replica and rank!
        batch_size = args.train_batch_size
        train_dataloader = DataLoader(train_dataset_all, batch_size=batch_size, sampler=train_sampler,
                                      shuffle=False,
                                      num_workers=args.num_workers, pin_memory=True,
                                      collate_fn=train_dataset_all.collate)
        valid_sampler = DistributedSampler(
            valid_dataset_all)  # We assume dist is available here, otherwise set num_replica and rank!
        batch_size = args.valid_batch_size
        valid_dataloader = DataLoader(valid_dataset_all, batch_size=batch_size, sampler=valid_sampler,
                                      shuffle=False,
                                      num_workers=args.num_workers, pin_memory=True,
                                      collate_fn=valid_dataset_all.collate)
        logger.info(f"Training set contains {len(train_dataset_all)} caches.")
        logger.info(f"Validation set contains {len(valid_dataset_all)} caches.")

        logger.info("Constructing transformer model...")
        model, model_path = build_model(args, data_config, device, rank)
        class_weight = ((1, args.msr_pos_weight), (3, 3 * args.sum_pos_weight), (args.avg_neg_weight, 1))
        _, _, output_path = train(train_dataloader, valid_dataloader, model, model_path, args.both_neg_weight,
                                  args.no_label_weight, class_weight, args.mode, epochs=args.train_epochs,
                                  model_save_freq=args.save_model_freq, device=device,
                                  epoch_init_fn=train_sampler.set_epoch, rank=rank,
                                  use_df=args.use_df, embed_model=data_config.embed_model)
        args.model_load_path = output_path

        del model, train_dataset, train_dataloader, valid_dataloader, valid_dataset

        if rank == 0:
            test_dataset_list = []
            test_dataset_all = None
            for dataset, copy_times in corpus.values():
                data_config = deepcopy(data_config)
                data_config.corpus_path = dataset
                logger.info("Loading index...")
                index = Index(data_config, rank)
                logger.info("Loading test data...")
                test_index = load_json(data_config.test_path(), encoding=data_config.encoding)
                test_dataset = MetadataTableFields(index.sUIDs2tUIDs(test_index), data_config, is_train=False)
                if test_dataset_all == None:
                    test_dataset_all = test_dataset
                else:
                    test_dataset_all.add(test_dataset)
                test_dataset_list.append(deepcopy(test_dataset))
            if len(test_dataset_list) == 1:
                run_predict(test_dataset_all, data_config, args, logger, dataset_name=list(corpus.keys())[0])
            else:
                for dataset_name, test_dataset in zip(corpus.keys(), test_dataset_list):
                    logger.info(f"Begin to predict {dataset_name} dataset...")
                    run_predict(test_dataset, data_config, args, logger, dataset_name=dataset_name)
                logger.info(f"Begin to predict all dataset...")
                run_predict(test_dataset_all, data_config, args, logger, dataset_name="all")

    if rank == 0:
        wandb.log({"finish": True})
        wandb.finish()


if __name__ == '__main__':
    args = get_arguments()
    logger = logging.getLogger("MetaData")
    logger.info(f"Args: {args}")
    # main(0, args)
    mp.spawn(main, args=(args,), nprocs=args.nprocs)
