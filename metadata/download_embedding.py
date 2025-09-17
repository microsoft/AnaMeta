# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import logging
import os
from copy import deepcopy

import numpy as np
import torch
import wandb
from torch.utils.data import DataLoader
from torch_scatter import scatter_mean
from tqdm import tqdm
from transformers import TapasModel

import data.config as d_config
from data import Index
from helper import construct_data_config
from metadata.metadata_data import MetadataTableFields, get_corpus
from metadata.run_predict import get_arguments
from metadata.train.trainer import input_data_preprocess
from model import get_metadata2_config, Metadata2, MetadataTapas
from model import get_tf_config, FieldRecognizer
from util import to_device

tqdm.pandas(desc="progress")
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)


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

    output_path_metadata = os.path.join(data_config.corpus_path, 'embeddings', 'metadata_tapas')
    output_path_tapas = os.path.join(data_config.corpus_path, 'embeddings', 'tapas_col')
    os.makedirs(output_path_metadata, exist_ok=True)
    os.makedirs(output_path_tapas, exist_ok=True)

    device = torch.device("cuda:0")
    model = model.to(device)
    checkpoint = torch.load(args.model_load_path)
    model.load_state_dict(checkpoint['module_state'])
    model.eval()
    with torch.set_grad_enabled(False):
        table_idx = 0
        for i, data in tqdm(enumerate(test_dataloader)):
            # batch_data will be sent into the device(GPU or cpu)
            data = to_device(data, device, non_blocking=True)

            # forward passing
            input_data_preprocess(data, data_config.embed_model, device)

            torch.cuda.empty_cache()
            prediction = model(data['inputs'], True)
            tapas_emb_all = data["inputs"]["table_model"]["embedding"]
            index1 = data["inputs"]["table_model"]["col_ids"]
            tapas_emb_all = scatter_mean(tapas_emb_all, index1.unsqueeze(-1).expand(tapas_emb_all.size()), dim=-2,
                                         dim_size=data['inputs']["mask"].size()[1] + 1)[:, 1:,
                            :].detach().cpu().numpy()  # index == 0 means query or pad
            metadata_emb_all = prediction[0].detach().cpu().numpy()
            for table_batch_idx in range(len(prediction[0])):
                tUid = test_dataset.table_list[table_idx].tUID
                metadata_emb = metadata_emb_all[table_batch_idx][:sum(data['inputs']['mask'][table_batch_idx])]
                np.save(os.path.join(output_path_metadata, f"{tUid}.npy"), metadata_emb)
                tapas_emb = tapas_emb_all[table_batch_idx][:sum(data['inputs']['mask'][table_batch_idx])]
                np.save(os.path.join(output_path_tapas, f"{tUid}.npy"), tapas_emb)
                table_idx += 1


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
    project = 'Metadata'
    entity = 'dki'
    group = 'debug'
    display_name = f'{args.model_name}-{args.features.split("-")[-1]}-entity{1 if data_config.use_entity else 0}-df{1 if data_config.use_data_features else 0}-{args.exp_name}'
    wandb.init(reinit=True, project=project, entity=entity,
               name=display_name, group=group, tags=["predict"])
    wandb.config["dlvm"] = 16
    wandb.config["data_config"] = vars(data_config)
    wandb.config["args"] = vars(args)

    corpus = get_corpus(args)
    test_dataset = None
    for dataset, _ in corpus.values():
        data_config = deepcopy(data_config)
        data_config.corpus_path = dataset

        logger.info("Loading index...")
        index = Index(data_config)

        logger.info("Loading test data...")
        if test_dataset == None:
            test_dataset = MetadataTableFields(index.get_tUIDs(), data_config, False)
        else:
            test_dataset.add(MetadataTableFields(index.get_tUIDs(), data_config, False))

    run_predict(test_dataset, data_config, args, logger, True)
    wandb.log({"finish": True})
    wandb.finish()
