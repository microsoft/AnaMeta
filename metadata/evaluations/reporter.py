# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import logging
from collections import defaultdict
from typing import Dict

import numpy as np
import wandb
from sklearn.metrics import precision_recall_fscore_support

from util import scores_from_confusion
from .eval_metrics import RECALL_TOP_K_LIST


class EvalReporter:
    @staticmethod
    def report_eval(total_conf_matrices: Dict, logger=None, rank=0, wandb_log=False, dataset_name="all"):
        if logger is None:
            logger = logging.getLogger("Evaluation")

        # Calculate precision, recall and f1 score for four 2*2 confusion matrices.
        prf1_records = {}
        for conf_mat_name in ["msr_conf_matrix", "msr_pair_matrix"]:
            # The value is an 3-element tuple which represents: precision, recall and f1 score.
            prf1_records[conf_mat_name] = scores_from_confusion(total_conf_matrices[conf_mat_name])

        # Calculate accuracy for all confusion matrices.
        acc_records = {}
        for conf_mat_name in total_conf_matrices.keys():
            acc_records[conf_mat_name] = np.trace(total_conf_matrices[conf_mat_name]) \
                                         / np.sum(total_conf_matrices[conf_mat_name])

        if rank == 0:
            logger.info(f"Measure: (tn, fp; fn, tp)={total_conf_matrices['msr_conf_matrix'].ravel()} | "
                        f"Precision={prf1_records['msr_conf_matrix'][0]},Recall={prf1_records['msr_conf_matrix'][1]},"
                        f"f1={prf1_records['msr_conf_matrix'][2]}, Acc={acc_records['msr_conf_matrix']}")

            # Measure pair
            logger.info(f"Measure pair: (tn, fp; fn, tp)={total_conf_matrices['msr_pair_matrix'].ravel()} | "
                        f"Precision={prf1_records['msr_pair_matrix'][0]},Recall={prf1_records['msr_pair_matrix'][1]},"
                        f"f1={prf1_records['msr_pair_matrix'][2]}, Acc={acc_records['msr_pair_matrix']}")

            # Measure type
            logger.info(f"Measure type(SubCategory): matrices: {total_conf_matrices['msr_type_conf_matrix']} | "
                        f"Acc={acc_records['msr_type_conf_matrix']}")
            logger.info(
                f"Measure type(SubCategory): number: {[sum(i) for i in total_conf_matrices['msr_type_conf_matrix']]}")
            logger.info(f"Measure type(Category): matrices: {total_conf_matrices['msr_type0_conf_matrix']} | "
                        f"Acc={acc_records['msr_type0_conf_matrix']}")
            logger.info(
                f"Measure type(SubCategory): number: {[sum(i) for i in total_conf_matrices['msr_type0_conf_matrix']]}")
            if wandb_log:
                wandb.log({
                    f"test/measure/{dataset_name}/precision": prf1_records['msr_conf_matrix'][0],
                    f"test/measure/{dataset_name}/recall": prf1_records['msr_conf_matrix'][1],
                    f"test/measure/{dataset_name}/f1": prf1_records['msr_conf_matrix'][2],
                    f"test/measure/{dataset_name}/accuracy": acc_records['msr_conf_matrix'],

                    f"test/measure_pair/{dataset_name}/precision": prf1_records['msr_pair_matrix'][0],
                    f"test/measure_pair/{dataset_name}/recall": prf1_records['msr_pair_matrix'][1],
                    f"test/measure_pair/{dataset_name}/f1": prf1_records['msr_pair_matrix'][2],
                    f"test/measure_pair/{dataset_name}/accuracy": acc_records['msr_pair_matrix'],

                    f"test/measure_type/{dataset_name}/accuracy": acc_records['msr_type_conf_matrix'],
                })
        return acc_records, prf1_records

    @staticmethod
    def report_table_eval(total_table_eval):
        logger = logging.getLogger("TableLevelEval")
        logger.info(f"Measure task acc = {total_table_eval['msr_correct']} / {total_table_eval['table_count']} "
                    f"({(np.float64(total_table_eval['msr_correct']) / total_table_eval['table_count']):.1%})")
        logger.info(f"Sum task acc = {total_table_eval['sum_correct']} / {total_table_eval['sum_valid']} "
                    f"({(np.float64(total_table_eval['sum_correct']) / total_table_eval['sum_valid']):.1%})")

    @staticmethod
    def report_recall_top_k(total_dim_msr_recall, dataset_name="all"):
        logger = logging.getLogger("DimMsrRecall")
        recall_acc = {"dim": defaultdict(list), "msr": defaultdict(list), "key": defaultdict(list),
                      "agg": defaultdict(list), "msr_pair": defaultdict(list), "msr_type": defaultdict(list)}
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_recall[f'numerator_dim_R@{k}']
            denominator = total_dim_msr_recall[f'denominator_dim_R@{k}']
            recall_acc["dim"][str(k)].append(numerator / denominator if denominator != 0 else 0)
            logger.info(f"GroupBy Scorer R@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
            wandb.log({
                f"test/group_by/{dataset_name}/R@{k}": numerator / denominator if denominator != 0 else 0,
            })
        numerator = total_dim_msr_recall[f'mmr_numerator_dim']
        denominator = total_dim_msr_recall[f'denominator_dim_R@{RECALL_TOP_K_LIST[0]}']
        recall_acc["dim"]["mmr"].append(numerator / denominator if denominator != 0 else 0)
        logger.info(f"GroupBy Scorer MMR = {numerator} / {denominator} "
                    f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_recall[f'numerator_msr_R@{k}']
            denominator = total_dim_msr_recall[f'denominator_msr_R@{k}']
            recall_acc["msr"][str(k)].append(numerator / denominator if denominator != 0 else 0)
            logger.info(f"Measure Scorer R@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
            wandb.log({
                f"test/common_msr/{dataset_name}/R@{k}": numerator / denominator if denominator != 0 else 0,
            })
        numerator = total_dim_msr_recall[f'mmr_numerator_msr']
        denominator = total_dim_msr_recall[f'denominator_msr_R@{RECALL_TOP_K_LIST[0]}']
        recall_acc["msr"]["mmr"].append(numerator / denominator if denominator != 0 else 0)
        logger.info(f"Measure Scorer MMR = {numerator} / {denominator} "
                    f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_recall[f'numerator_key_R@{k}']
            denominator = total_dim_msr_recall[f'denominator_key_R@{k}']
            recall_acc["key"][str(k)].append(numerator / denominator if denominator != 0 else 0)
            logger.info(f"Primary Key Scorer R@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
            wandb.log({
                f"test/key/{dataset_name}/R@{k}": numerator / denominator if denominator != 0 else 0,
            })
        numerator = total_dim_msr_recall[f'mmr_numerator_key']
        denominator = total_dim_msr_recall[f'denominator_key_R@{RECALL_TOP_K_LIST[0]}']
        recall_acc["key"]["mmr"].append(numerator / denominator if denominator != 0 else 0)
        logger.info(f"Primary key Scorer MMR = {numerator} / {denominator} "
                    f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_recall[f'numerator_agg_R@{k}']
            denominator = total_dim_msr_recall[f'denominator_agg_R@{k}']
            recall_acc["agg"][str(k)].append(numerator / denominator if denominator != 0 else 0)
            logger.info(f"Agg Scorer R@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
            wandb.log({
                f"test/agg/{dataset_name}/R@{k}": numerator / denominator if denominator != 0 else 0,
            })
        numerator = total_dim_msr_recall[f'mmr_numerator_agg']
        denominator = total_dim_msr_recall[f'denominator_agg_R@{RECALL_TOP_K_LIST[0]}']
        recall_acc["agg"]["mmr"].append(numerator / denominator if denominator != 0 else 0)
        logger.info(f"GroupBy Scorer MMR = {numerator} / {denominator} "
                    f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_recall[f'numerator_msr_pair_R@{k}']
            denominator = total_dim_msr_recall[f'denominator_msr_pair_R@{k}']
            recall_acc["msr_pair"][str(k)].append(numerator / denominator if denominator != 0 else 0)
            logger.info(f"Measure Pair Scorer R@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        numerator = total_dim_msr_recall[f'mmr_numerator_msr_pair']
        denominator = total_dim_msr_recall[f'denominator_msr_pair_R@{RECALL_TOP_K_LIST[0]}']
        recall_acc["msr_pair"]["mmr"].append(numerator / denominator if denominator != 0 else 0)
        logger.info(f"GroupBy Scorer MMR = {numerator} / {denominator} "
                    f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_recall[f'numerator_msr_type_R@{k}']
            denominator = total_dim_msr_recall[f'denominator_msr_type_R@{k}']
            recall_acc["msr_pair"][str(k)].append(numerator / denominator if denominator != 0 else 0)
            logger.info(f"Measure Type Scorer R@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        numerator = total_dim_msr_recall[f'mmr_numerator_msr_type']
        denominator = total_dim_msr_recall[f'denominator_msr_type_R@{RECALL_TOP_K_LIST[0]}']
        recall_acc["msr_type"]["mmr"].append(numerator / denominator if denominator != 0 else 0)
        logger.info(f"GroupBy Scorer MMR = {numerator} / {denominator} "
                    f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        return recall_acc

    @staticmethod
    def report_ndcg(total_dim_msr_ndcg):
        logger = logging.getLogger("DimMsrNDCG")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_ndcg[f'dim_total_ndcg@{k}']
            denominator = total_dim_msr_ndcg[f'denominator_dim_ndcg@{k}']
            logger.info(f"GroupBy Scorer AverageNDCG@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_ndcg[f'msr_total_ndcg@{k}']
            denominator = total_dim_msr_ndcg[f'denominator_msr_ndcg@{k}']
            logger.info(f"Measure Scorer AverageNDCG@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_ndcg[f'key_total_ndcg@{k}']
            denominator = total_dim_msr_ndcg[f'denominator_key_ndcg@{k}']
            logger.info(f"Key Scorer AverageNDCG@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_ndcg[f'agg_total_ndcg@{k}']
            denominator = total_dim_msr_ndcg[f'denominator_agg_ndcg@{k}']
            logger.info(f"Aggregation Scorer AverageNDCG@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_ndcg[f'msr_pair_total_ndcg@{k}']
            denominator = total_dim_msr_ndcg[f'denominator_msr_pair_ndcg@{k}']
            logger.info(f"Measure pair Scorer AverageNDCG@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")
        for k in RECALL_TOP_K_LIST:
            numerator = total_dim_msr_ndcg[f'msr_type_total_ndcg@{k}']
            denominator = total_dim_msr_ndcg[f'denominator_msr_type_ndcg@{k}']
            logger.info(f"Measure type Scorer AverageNDCG@{k} = {numerator} / {denominator} "
                        f"({(numerator / denominator if denominator != 0 else 0):.2%})")

    @staticmethod
    def report_tricky_acc(tricky_acc_stat):
        logger = logging.getLogger("TrickyEval")
        logger.info(f"Totally {tricky_acc_stat['valid_sample_num']} samples are considered in the tricky evaluation")
        logger.info(f"Totally {tricky_acc_stat['sum_avg_sample_num']} samples are both sum and average")
        logger.info(f"{tricky_acc_stat['only_sum_num']} only sum "
                    f"and {tricky_acc_stat['only_avg_num']} only avg ")
        logger.info(f"Exclude both sample, true rightly predicted: {tricky_acc_stat['no_both_right_num']}")
        logger.info(f"Tricky accuracy: {tricky_acc_stat['tricky_acc']}")

    @staticmethod
    def report_weighted_prf(prediction, target, dataset_name="all"):
        logger = logging.getLogger("Measure type prf")
        prf = precision_recall_fscore_support(target.tolist(), prediction.tolist(), average='weighted')
        logger.info(f"Weighted measure type: (precision, recall, f1): {prf[:3]}")
        wandb.log({
            f"test/measure_type/{dataset_name}/weighted_precision": prf[0],
            f"test/measure_type/{dataset_name}/weighted_recall": prf[1],
            f"test/measure_type/{dataset_name}/weighted_f1": prf[2],
        })
        prf = precision_recall_fscore_support(target.tolist(), prediction.tolist(), average='macro')
        logger.info(f"Macro measure type: (precision, recall, f1): {prf[:3]}")
        wandb.log({
            f"test/measure_type/{dataset_name}/macro_precision": prf[0],
            f"test/measure_type/{dataset_name}/macro_recall": prf[1],
            f"test/measure_type/{dataset_name}/macro_f1": prf[2],
        })
        prf = precision_recall_fscore_support(target.tolist(), prediction.tolist(), average='micro')
        logger.info(f"Micro measure type: (precision, recall, f1): {prf[:3]}")
        wandb.log({
            f"test/measure_type/{dataset_name}/micro_precision": prf[0],
            f"test/measure_type/{dataset_name}/micro_recall": prf[1],
            f"test/measure_type/{dataset_name}/micro_f1": prf[2],
        })
