# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import logging
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from metadata.column_type import SubCategory, Category
from metadata.evaluations import MetaDataEval, EvalReporter, RECALL_TOP_K_LIST
from metadata.metadata_data.table_fields import Metadata_Label
from metadata.train.trainer import input_data_preprocess
from metadata.utils import Metadata_Output
from metadata.utils import generate_field_records
from util import to_device

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)


class MetaDataPredictor:
    def __init__(self, model: nn.Module, loader: DataLoader, model_load_path: str, require_eval=True, simple=False,
                 use_df=True, use_num=True, embed_model=None, dataset_name="all"):
        """
        :param model: metadata model
        :param loader: test dataset loader
        :param model_load_path: load model parameter
        """
        self.embed_model = embed_model
        self.require_eval = require_eval  # whether need evaluation after prediction.
        self.use_df = use_df
        self.use_num = use_num
        self.dataset_name = dataset_name
        logger = logging.getLogger("MetadataPrediction")
        # Setup cuda device for training
        if simple is False:
            cuda_condition = torch.cuda.is_available()
            self.device = torch.device("cuda:0" if cuda_condition else "cpu")
            model = model.to(self.device)

            # Distributed GPU training if CUDA can detect more than 1 GPU
            if cuda_condition:
                logger.info("Using %d GPUs for training..." % torch.cuda.device_count())
                model = nn.DataParallel(model)

            logger.info('Loading model parameters...')
            checkpoint = torch.load(model_load_path)
            model.module.load_state_dict(checkpoint['module_state'])
            logger.info('Load successfully!')
        else:
            logger.info('Loading model parameters...')
            cuda_condition = torch.cuda.is_available()
            self.device = torch.device("cuda:0" if cuda_condition else "cpu")
            model = model.to(self.device)

            checkpoint = torch.load(model_load_path, map_location=torch.device(self.device))
            model.load_state_dict(checkpoint['module_state'])
            logger.info('Load successfully!')

        self.model = model
        self.data = loader

    def predict(self, simple=False, tsne=False, return_prediction=False):
        return self.iteration(self.data, simple, tsne, return_prediction)

    # @profile
    def iteration(self, data_loader: DataLoader, simple=False, tsne=False, return_prediction=False):
        # TODO: work items 53, plot training curve with TensorBoard.
        """
        Loop over the data set to give the prediction of each field
        :param data_loader: data loader
        """
        # logger = logging.getLogger("iteration")
        self.model.eval()

        # total_batch = len(data_loader)
        with torch.set_grad_enabled(False):
            total_record = None
            if self.require_eval:
                # The total confusion matrix of each task
                total_conf_matrices = {
                    "msr_conf_matrix": np.zeros((2, 2), dtype=int),
                    "msr_pair_matrix": np.zeros((2, 2), dtype=int),
                    "msr_type_conf_matrix": np.zeros((len(SubCategory), len(SubCategory)), dtype=int),  # SubCategory
                    "msr_type0_conf_matrix": np.zeros((len(Category), len(Category)), dtype=int),  # Category
                }
                msr_type_pred = torch.tensor([])
                msr_type_tgt = torch.tensor([])
                total_recall_top_k = {}
                total_ndcg_top_k = {}
                total_gby_res = {}
                for k in RECALL_TOP_K_LIST:
                    total_recall_top_k[f'numerator_dim_R@{k}'] = 0
                    total_recall_top_k[f'numerator_msr_R@{k}'] = 0
                    total_recall_top_k[f'numerator_key_R@{k}'] = 0
                    total_recall_top_k[f'numerator_agg_R@{k}'] = 0
                    total_recall_top_k[f'numerator_msr_pair_R@{k}'] = 0
                    total_recall_top_k[f'numerator_msr_type_R@{k}'] = 0
                    total_recall_top_k[f'denominator_dim_R@{k}'] = 0
                    total_recall_top_k[f'denominator_msr_R@{k}'] = 0
                    total_recall_top_k[f'denominator_key_R@{k}'] = 0
                    total_recall_top_k[f'denominator_agg_R@{k}'] = 0
                    total_recall_top_k[f'denominator_msr_pair_R@{k}'] = 0
                    total_recall_top_k[f'denominator_msr_type_R@{k}'] = 0
                    total_ndcg_top_k[f'dim_total_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'msr_total_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'key_total_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'agg_total_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'msr_pair_total_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'msr_type_total_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'denominator_dim_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'denominator_msr_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'denominator_key_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'denominator_agg_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'denominator_msr_pair_ndcg@{k}'] = 0
                    total_ndcg_top_k[f'denominator_msr_type_ndcg@{k}'] = 0
                    total_gby_res[f'numerator_dim_R@{k}'] = []
                    total_gby_res[f'denominator_dim_R@{k}'] = []
                    total_gby_res[f'numerator_msr_R@{k}'] = []
                    total_gby_res[f'denominator_msr_R@{k}'] = []
                total_recall_top_k[f'mmr_numerator_dim'] = 0
                total_recall_top_k[f'mmr_numerator_msr'] = 0
                total_recall_top_k[f'mmr_numerator_key'] = 0
                total_recall_top_k[f'mmr_numerator_agg'] = 0
                total_recall_top_k[f'mmr_numerator_msr_pair'] = 0
                total_recall_top_k[f'mmr_numerator_msr_type'] = 0

            predict_time = []

            if tsne:
                column_labels = np.array([])
                embedding = np.array([])
            if return_prediction:
                predictions = []
                masks = None
            for i, data in tqdm(enumerate(data_loader)):
                # batch_data will be sent into the device(GPU or cpu)
                data = to_device(data, self.device, non_blocking=True)

                # forward passing
                input_data_preprocess(data, self.embed_model, self.device)

                torch.cuda.empty_cache()
                start = time.perf_counter()
                # cpu_start = psutil.Process(os.getpid()).memory_info().rss
                # pynvml.nvmlInit()
                # handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                # gpu_start = pynvml.nvmlDeviceGetMemoryInfo(handle).used

                prediction = self.model(data['inputs'], tsne)
                # cpu_end = psutil.Process(os.getpid()).memory_info().rss
                # pynvml.nvmlInit()
                # handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                # gpu_end = pynvml.nvmlDeviceGetMemoryInfo(handle).used
                end = time.perf_counter()
                predict_time.append(end - start)

                mask = data['inputs']['mask'] == 1
                mask_pair = data['inputs']['msr_pair_mask'] == 1
                target_field = data['outputs']['fields']
                target_pair = data['outputs']['msr_pairs']

                if simple is True:
                    continue
                if tsne:
                    column_labels = np.append(column_labels,
                                              data['outputs']["fields"][
                                                  Metadata_Label.Msr_type_subcategory].detach().view(-1).cpu().numpy())
                    embedding = np.append(embedding, prediction[0].detach().cpu().numpy())
                    continue
                if return_prediction:
                    if predictions == []:
                        predictions = prediction
                        masks = mask
                    else:
                        predictions = [
                            torch.cat((predictions[output], prediction[output]), dim=0) for
                            output
                            in range(len(Metadata_Output) - 2)]
                        masks = torch.cat((masks, mask), dim=0)
                    continue

                eval_res = MetaDataEval.all_eval_wrapped(data['outputs'], prediction)
                # table_eval_res = MetaDataEval.whole_table_eval(target_field, prediction, mask)
                dim_msr_key_recall_k, gby_result = MetaDataEval.dim_msr_key_recall_k_wrapped(target_field, prediction,
                                                                                             mask)
                dim_msr_key_ndcg_k = MetaDataEval.dim_msr_key_ndcg_wrapped(target_field, prediction, mask)
                agg_recall_k = MetaDataEval.agg_recall_k_wrapped(target_field, prediction)
                agg_ndcg_k = MetaDataEval.agg_ndcg_wrapped(target_field, prediction)
                msr_pair_recall_k, pred_count, target_count \
                    = MetaDataEval.msr_pair_recall_k_wrapped(target_pair, prediction, mask_pair)
                msr_pair_ndcg_k = MetaDataEval.msr_pair_ndcg_wrapped(target_pair, prediction, mask_pair)
                msr_type_recall_k, type_pred, type_target = MetaDataEval.msr_type_recall_k_wrapped(target_field,
                                                                                                   prediction)
                msr_type_ndcg_k = MetaDataEval.msr_type_ndcg_wrapped(target_field, prediction)
                if self.require_eval:
                    # Accumulate each confusion matrix
                    for conf_mat_name in total_conf_matrices:
                        total_conf_matrices[conf_mat_name] += eval_res[conf_mat_name]
                    msr_type_pred = torch.cat((msr_type_pred, type_pred), dim=0)
                    msr_type_tgt = torch.cat((msr_type_tgt, type_target), dim=0)
                    # Accumulate recall @ top k items
                    for key in dim_msr_key_recall_k:
                        total_recall_top_k[key] += dim_msr_key_recall_k[key]
                    for key in agg_recall_k:
                        total_recall_top_k[key] += agg_recall_k[key]
                    for key in msr_pair_recall_k:
                        total_recall_top_k[key] += msr_pair_recall_k[key]
                    for key in msr_type_recall_k:
                        total_recall_top_k[key] += msr_type_recall_k[key]
                    for key in dim_msr_key_ndcg_k:
                        total_ndcg_top_k[key] += dim_msr_key_ndcg_k[key]
                    for key in agg_ndcg_k:
                        total_ndcg_top_k[key] += agg_ndcg_k[key]
                    for key in msr_pair_ndcg_k:
                        total_ndcg_top_k[key] += msr_pair_ndcg_k[key]
                    for key in msr_type_ndcg_k:
                        total_ndcg_top_k[key] += msr_type_ndcg_k[key]
                    for key in gby_result:
                        total_gby_res[key] += list(gby_result[key] > 0)

                cur_field_records, cur_pair_records = generate_field_records(target_field, prediction, mask,
                                                                             data["inputs"]["msr_pair_idx"],
                                                                             target_pair, mask_pair)
                if total_record is None:
                    total_record = cur_field_records
                    total_pair_record = cur_pair_records
                else:
                    total_record = pd.concat([total_record, cur_field_records], axis=0)
                    total_pair_record = pd.concat([total_pair_record, cur_pair_records], axis=0)
            if simple is True:
                return None, None, None, predict_time
            if tsne:
                return column_labels, embedding, None, None
            if return_prediction:
                return predictions, masks, None, None

            # balanced_acc = 0
            if self.require_eval:
                acc_records, prf1_records = EvalReporter.report_eval(total_conf_matrices, wandb_log=True,
                                                                     dataset_name=self.dataset_name)
                EvalReporter.report_weighted_prf(msr_type_pred, msr_type_tgt, dataset_name=self.dataset_name)
                recall_acc = EvalReporter.report_recall_top_k(total_recall_top_k, dataset_name=self.dataset_name)
                EvalReporter.report_ndcg(total_ndcg_top_k)

        total_record.reset_index(drop=True, inplace=True)
        total_pair_record.reset_index(drop=True, inplace=True)

        accuracy = {"measure_acc": acc_records['msr_conf_matrix'], "recall_acc": recall_acc,
                    "total_gby_res": total_gby_res}

        return total_record, total_pair_record, accuracy, predict_time


def predict(data_loader, model, model_path, simple=False, use_df=True, use_num=True, tsne=False, embed_model=None,
            dataset_name="all", return_prediction=False):
    """
    params: model_path: the path to load model from.
    """
    logger = logging.getLogger("%s test()" % model.__class__.__name__)

    logger.info(
        "%s #parameters = %d" % (model.__class__.__name__, sum([param.nelement() for param in model.parameters()])))

    logger.info("Creating %s tester" % model.__class__.__name__)
    tester = MetaDataPredictor(model, loader=data_loader, model_load_path=model_path, simple=simple, use_df=use_df,
                               use_num=use_num, embed_model=embed_model, dataset_name=dataset_name)

    logger.info("Testing start! \n")
    logger.info("Testing end!")
    return tester.predict(simple, tsne=tsne, return_prediction=return_prediction)
