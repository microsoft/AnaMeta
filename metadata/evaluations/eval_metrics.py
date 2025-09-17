# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import logging
from typing import Tuple, Dict

import numpy as np
import pandas as pd
import torch

from metadata.column_type import SubCategory, Category, SubCategory2Category
from metadata.metadata_data import AGG_NUM
from metadata.metadata_data.table_fields import Metadata_Label
from metadata.utils import Metadata_Output
from metadata.utils import conf_matrix_cal
from .ndcg import ndcg

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
                    datefmt="%m/%d/%Y %H:%M:%S",
                    level=logging.INFO)

# k list for recall at top k
# usually we calculate recall at 1, 3, 5.
RECALL_TOP_K_LIST = [1, 3, 5]


class MetaDataEval:
    """
    Overview: This class wrap the evaluation of different tasks.
    - all_eval_wrapped include the most basic evaluation metrics for each task (~msr/msr, ~sum/sum...)
    - eval_dim_msr_both treat ~msr/msr and only-measure/both task together as 3-classification
    (only-dimenison/only-measure/both) and evaluate this task.
    - whole_table_eval is a wrapped up evaluation at the whole table level. It include msr_whole_table_eval and
    sum_whole_table_eval, which calculate whether whole table is predicted correctly w.r.t msr and sum task.
    - tricky_acc_calculate is for calculating tricky accuracy for ~sum/sum task
    - dim_msr_recall_k_wrapped is used for evaluating dimension and measure scoring tasks.
    - agg_recall_k_wrapped is used for evaluating aggregation scoring task.
    - Other to be deprecated methods are not used in this whole pipeline.
    """

    @staticmethod
    def eval_dim_msr_both(msr_pred, both_pred, msr_label, dim_label) -> Dict:
        """
        Evaluate the only-dimension/only-measure/both task.
        This function do the following 3 things:
        (1) integrate the label of measure and dimension, and give the overall label i.e.,
        only-dimension[0]/only-measure[1]/both[2];
        (2) integrate the result given by measure and both task,
        and give the prediction of the sample w.r.t the 3 classes;
        (3) With the 3 class target and prediction, calculate the 3 * 3 confusion matrix
        :param msr_pred: the prediction of measure task, numpy array with dimension (batch_valid_len, )
        :param both_pred: the prediction of both task, numpy array with dimension (batch_valid_len, )
        :param msr_label: label of whether a sample field is measure
        :param dim_label: label of whether a sample field is dimension
        return a dictionary which contains the whole dimension/measure/both task label, prediction and confusion matrix.
        """
        # Check the inputs
        if (len(msr_label) != len(dim_label)) or (len(msr_pred) != len(both_pred)):
            raise ValueError("Number of samples of different task must equal!")
        if (len(msr_pred) != len(msr_label)) or (len(both_pred) != len(dim_label)):
            raise ValueError("Number of samples of prediction and target must equal!")

        # Combine the measure label and dimension label, generate whole dim-msr label
        valid_len = len(msr_label)
        # Shape: (valid_len, )
        # fill no-label field with -1
        whole_dim_msr_label = -1 * np.ones(valid_len, dtype=np.int)
        whole_dim_msr_label[(msr_label == 0) & (dim_label == 1)] = 0  # only-Dim
        whole_dim_msr_label[(msr_label == 1) & (dim_label == 0)] = 1  # only-Msr
        whole_dim_msr_label[(msr_label == 1) & (dim_label == 1)] = 2  # both

        # Generate the prediction of whole dim-msr label
        # only-dim, in metadata pipeline, the potential rule is no-label = only-dim
        # Shape: (valid_len, )
        whole_dim_msr_pred = np.zeros(valid_len, dtype=np.int)
        whole_dim_msr_pred[(msr_pred == 0)] = 0  # only-Dim
        whole_dim_msr_pred[(msr_pred == 1) & (both_pred == 0)] = 1  # only-msr
        whole_dim_msr_pred[(msr_pred == 1) & (both_pred == 1)] = 2  # both

        # Exclude no-labeled data when calculating the confusion matrix
        valid_indicator = (whole_dim_msr_label != -1)
        whole_dim_msr_valid_label = whole_dim_msr_label[valid_indicator]
        whole_dim_msr_valid_pred = whole_dim_msr_pred[valid_indicator]
        confusion_matrix = conf_matrix_cal(whole_dim_msr_valid_label, whole_dim_msr_valid_pred, [0, 1, 2])

        return {"whole_dim_msr_label": whole_dim_msr_label,
                "whole_dim_msr_pred": whole_dim_msr_pred,
                "whole_dim_msr_conf_matrix": confusion_matrix}

    @staticmethod
    def msr_whole_table_eval(target: torch.Tensor, prediction: torch.Tensor, pad_mask: torch.Tensor):
        """
        Evaluate the how many table are totally predicted rightly as for measure task.
        :param target: The label of each field w.r.t measure, shape: (batch_size, src_len);
        :param prediction: The prediction of measure task, shape: (batch_size, src_len, 2);
        :param pad_mask: The mask of padding token, shape: (batch_size, src_len);
        """
        # Find the predicted label of each field
        # Shape: batch_size, src_len
        pred_label = prediction.detach().argmax(dim=-1)

        # Get the field number of each table:
        # Shape: batch_size,
        field_num = torch.sum(pad_mask, dim=-1)

        # Check the prediction label and the target label
        # Shape: batch_size, src_len
        check_label = (pred_label == target)
        # Also apply mask to the check result
        check_label = (check_label & (pad_mask == 1))

        # Get the correctly predicted field number of each table
        # Shape: batch_size,
        correct_pred_num = torch.sum(check_label, dim=-1)

        # Obtain the number of tables that are fully right
        correct_table_num = torch.sum((correct_pred_num == field_num), dim=-1).cpu().item()
        return correct_table_num

    @staticmethod
    def sum_whole_table_eval(target: torch.Tensor, prediction: torch.Tensor):
        """
        Evaluate the how many table are totally predicted rightly as for sum task.
        :param target: The label of each field w.r.t sum, shape: (batch_size, src_len);
        :param prediction: The prediction of measure task, shape: (batch_size, src_len, 2);
        """
        # Generate mask field for all measure field
        # Shape: batch_size, src_len
        no_msr_mask = (~(target == -1))

        # Find the predicted label of each field
        # Shape: batch_size, src_len
        pred_label = prediction.detach().argmax(dim=-1)

        # Get the field number of each table:
        # Shape: batch_size,
        field_num = torch.sum(no_msr_mask, dim=-1)

        # Check the prediction label and the target label
        # Shape: batch_size, src_len
        check_label = (pred_label == target)
        # Also apply mask to the check result
        check_label = (check_label & no_msr_mask)

        # Get the correctly predicted field number of each table
        # Shape: batch_size,
        correct_pred_num = torch.sum(check_label, dim=-1)

        # Exclude those table that do not have a measure field
        correct_pred_num = correct_pred_num[field_num > 0]
        field_num = field_num[field_num > 0]

        # Obtain the number of tables that are fully right
        correct_table_num = torch.sum((correct_pred_num == field_num), dim=-1).cpu().item()
        return correct_table_num, len(field_num)

    @staticmethod
    def whole_table_eval(target: torch.Tensor, prediction: Tuple[torch.Tensor], pad_mask: [torch.Tensor]):
        """
        Evaluate the performance of the model in the whole table level, i.e., If all fields in a table are predicted
        rightly, then this table is considered to be positive; else it is negative.
        :param target: the target (label) tensor of each field.
        :param prediction: a tuple of 5 tensors, which are the predictions of each field w.r.t each task.
        :param pad_mask: a tensor, where valid field = 1 and pad token = 0
        """
        # used for record the evalulation results
        sum_correct, sum_valid = MetaDataEval.sum_whole_table_eval(target[:, :, 2], prediction[2])
        eval_res = {
            'msr_correct': MetaDataEval.msr_whole_table_eval(target[:, :, 1], prediction[0], pad_mask),
            'sum_correct': sum_correct,
            'sum_valid': sum_valid
        }
        return eval_res

    @staticmethod
    def all_eval_wrapped(target: Dict[str, torch.Tensor], prediction: Tuple[torch.Tensor]):
        """
        Wrapped all evaluations at training stage of metadata model in this function.
        :param target: the target (label) tensor of each field and measure pair in one batch. The shape is (batch_size, src_len, LABEL_LENGTH),(barch_size,pair_len)
        :param prediction: a tuple of 5 tensors, which are the predictions of each field w.r.t each task.
        The 1st, 2nd, 3rd, 4th tensor are with shape batch_size, src_len, 2; while the 5th one is batch_size, src_len, 2
        """
        eval_records = {}  # used to record the evalutions results and label tranformations to return
        target_field = target["fields"]
        target_pair = target["msr_pairs"]

        # Transform the prediction with exp (so that the prediction are in [0, 1] range)
        # Shape: batch_size, src_len, 2
        msr_task_pred = torch.exp(prediction[Metadata_Output.Msr_res])

        # Build mask for padding token
        # Shape: batch_size, src_len, 2
        mask2 = (~((target_field[:, :, Metadata_Label.Dim_label] == -1) & (
                target_field[:, :, Metadata_Label.Msr_label] == -1))).unsqueeze(-1).repeat(1, 1, 2)
        # Shape: batch_size, src_len, 13
        mask13 = (~((target_field[:, :, Metadata_Label.Dim_label] == -1) & (
                target_field[:, :, Metadata_Label.Msr_label] == -1))).unsqueeze(-1) \
            .repeat(1, 1, max(list(Metadata_Label)) + 1)

        # Only keep the prediction and target (label) of valid field for evaluations
        # Thus the first 2 dimension of prediction and target tensor (size: batch_size, src_len)
        # will be squeezed into 1 dimension (size: batch_valid_len = valid fields in batch).
        # Shape: batch_valid_len, LABEL_LENGTH
        valid_field_target = target_field[mask13].view(-1, max(list(Metadata_Label)) + 1).contiguous()
        # Shape: batch_valid_len, 2
        msr_task_pred = msr_task_pred[mask2].view(-1, 2).contiguous()

        if len(msr_task_pred) != 0:
            # Make predictions. Arg max for each field w.r.t each task.
            # Shape: (batch_valid_len, )
            msr_task_pred = msr_task_pred.detach().argmax(dim=-1).cpu().numpy().ravel()

            # Transform the label of each valid field
            # Shape: (batch_valid_len, )
            msr_label = valid_field_target[:, Metadata_Label.Msr_label].detach().cpu().numpy().ravel()
            dim_label = valid_field_target[:, Metadata_Label.Dim_label].detach().cpu().numpy().ravel()

            # Evaluate the measure and dimension task
            # Build valid_field_mask to exclude all padding field
            valid_field_mask = (~((msr_label == 0) & (dim_label == 0)))
            msr_conf_matrix = conf_matrix_cal(msr_label, msr_task_pred, [0, 1], valid_field_mask)
        else:
            msr_conf_matrix = [[0, 0], [0, 0]]
        eval_records.update({"msr_conf_matrix": msr_conf_matrix})

        # Calculate measure pair
        target_pair = target_pair.view(-1).contiguous().detach().cpu().numpy().ravel()
        mask_pair = target_pair != -1
        msr_pair_matrix = conf_matrix_cal(target_pair,
                                          torch.exp(prediction[Metadata_Output.Msr_pair_res]).view(-1,
                                                                                                   2).contiguous().detach().argmax(
                                              dim=-1).cpu().numpy().ravel(), [0, 1], mask_pair)
        eval_records.update({"msr_pair_matrix": msr_pair_matrix})

        # Calculate msr type
        mask_msr_type = target_field[:, :, Metadata_Label.Msr_type_subcategory] != -1
        if mask_msr_type.any():
            msr_type_pred = torch.exp(prediction[Metadata_Output.Msr_type_res])
            msr_type_pred = msr_type_pred[mask_msr_type.unsqueeze(-1).repeat(1, 1, len(SubCategory))] \
                .view(-1, len(SubCategory)).contiguous()
            msr_type_pred = msr_type_pred.detach().argmax(dim=-1).cpu().numpy().ravel()
            msr_type_label = target_field[:, :, Metadata_Label.Msr_type_subcategory][
                mask_msr_type].detach().cpu().numpy().ravel()
            msr_type_conf_matrix = conf_matrix_cal(msr_type_label, msr_type_pred, [i for i in range(len(SubCategory))])
            eval_records.update({"msr_type_conf_matrix": msr_type_conf_matrix})

            msr_type_pred = torch.Tensor(msr_type_pred)
            msr_type0_pred = -1 * torch.ones(msr_type_pred.size())
            for subcategory in SubCategory2Category.keys():
                msr_type0_pred = torch.where(msr_type_pred == subcategory,
                                             SubCategory2Category[subcategory] * torch.ones(msr_type_pred.size()),
                                             msr_type0_pred)
            msr_type0_label = target_field[:, :, Metadata_Label.Msr_type_category][
                mask_msr_type].detach().cpu().numpy().ravel()
            msr_type0_conf_matrix = conf_matrix_cal(msr_type0_label, msr_type0_pred.numpy().ravel(),
                                                    [i for i in range(len(Category))])
            eval_records.update({"msr_type0_conf_matrix": msr_type0_conf_matrix})
            del msr_type0_conf_matrix, msr_type0_label, msr_type0_pred, msr_type_pred, msr_type_conf_matrix, msr_type_label
        else:  # Doesn't have any msr type
            eval_records.update({"msr_type_conf_matrix": np.zeros((len(SubCategory), len(SubCategory)), dtype=int)})
            eval_records.update({"msr_type0_conf_matrix": np.zeros((len(Category), len(Category)), dtype=int)})

        return eval_records

    @staticmethod
    def recall_topk_mrr_normal(k: int, target: torch.Tensor, prediction: torch.Tensor, valid_mask):
        """
        Normally calculation recall at top-k and MRR.
        :param k: the number of recommended fields of each table, or recommended aggregation of each field.
        :param target: Then label tensor of each field / each aggregation function.
        :param prediction: The prediction score of each field as positive / each aggregation.
        :param valid_mask: The mask indicates which fields / aggregation to be included in the evaluation.
        """
        # Clone prediction and Transform the prediction with exp (so that the prediction are in [0, 1] range)
        # Shape: batch_size, src_len (for dim/msr) / B*L, AGG_NUM (for agg)
        pred_score = torch.exp(prediction.clone().detach())
        # Fill the invalid field with negative value, so that when sorting they are at the last.
        # Shape: batch_size, src_len (for dim/msr) / B*L, AGG_NUM (for agg)
        pred_score.masked_fill_(~valid_mask, -1e9)

        # Find field index of the top-k positive score.
        # Shape: batch_size, k (for dim/msr) / B*L, k (for agg)
        k = pred_score.size()[-1] if pred_score.size()[-1] < k else k
        _, top_k_reco = torch.topk(pred_score, k)
        _, top_reco = torch.topk(pred_score, pred_score.size()[-1])

        # Change the label of padding token from -1 to 0. (This is helpful when checking the top-k results)
        # Shape: batch_size, k (for dim/msr) / B*L, k (for agg)
        target_cln = target.clone().detach().masked_fill_(~valid_mask, 0)
        # Get the label of recommend field.
        reco_label_top_k = torch.gather(target_cln, -1, top_k_reco)
        reco_label = torch.gather(target_cln, -1, top_reco)

        # The definition of correct recommendation: at least one positive sample exist in a top-k recommendation
        # Shape: batch_size, (for dim/msr) / B*L, (for agg)
        correct_pred_count = torch.sum((reco_label_top_k == 1), dim=-1)
        inc_numerator = torch.sum(correct_pred_count > 0).item()
        # Get the groud truth positive sample number of table
        # Shape: batch_size, (for dim/msr) / B*L, (for agg)
        num_pos = torch.sum(target_cln, dim=-1)
        inc_denominator = torch.sum(num_pos > 0).item()

        # The rank of the first hit
        _, rank = torch.topk(reco_label, 1)
        mmr_numerator = torch.sum(1 / (rank.unsqueeze(-1) + 1)[num_pos > 0]).item()

        return inc_numerator, inc_denominator, correct_pred_count, num_pos, mmr_numerator

    @staticmethod
    def dim_msr_key_recall_k_wrapped(target, prediction, valid_mask):
        """
        The calculation of recall at top-k of dimension score and measure score.
        We calculate recall at 1, 3, 5 respectively.
        """
        # mask tables without true samples
        src_len = target.size()[1]
        recall_res = {}
        gby_res = {}
        for k in RECALL_TOP_K_LIST:
            recall_res[f'numerator_dim_R@{k}'], recall_res[f'denominator_dim_R@{k}'], gby_res[f'numerator_dim_R@{k}'], \
            gby_res[f'denominator_dim_R@{k}'], recall_res[f'mmr_numerator_dim'] = \
                MetaDataEval.recall_topk_mrr_normal(k,
                                                    target[:, :, Metadata_Label.Gby_score],
                                                    prediction[Metadata_Output.Gby_score_res][:, :, 1],
                                                    valid_mask)
            recall_res[f'numerator_msr_R@{k}'], recall_res[f'denominator_msr_R@{k}'], gby_res[f'numerator_msr_R@{k}'], \
            gby_res[f'denominator_msr_R@{k}'], recall_res[
                f'mmr_numerator_msr'] = \
                MetaDataEval.recall_topk_mrr_normal(k,
                                                    target[:, :, Metadata_Label.Msr_score],
                                                    prediction[Metadata_Output.Msr_score_res][:, :, 1],
                                                    valid_mask)
            recall_res[f'numerator_key_R@{k}'], recall_res[f'denominator_key_R@{k}'], _, _, recall_res[
                f'mmr_numerator_key'] = \
                MetaDataEval.recall_topk_mrr_normal(k,
                                                    target[:, :, Metadata_Label.Key_score],
                                                    prediction[Metadata_Output.Key_score_res][:, :, 1],
                                                    valid_mask)

        return recall_res, gby_res

    @staticmethod
    def agg_recall_k_wrapped(target, prediction):
        """
        Calculate the recall at top-k of aggregation scorer.
        """
        recall_res = {}
        mask_agg = torch.max(target[:, :, Metadata_Label.Agg_label_start:Metadata_Label.Agg_label_end + 1],
                             dim=-1).values.unsqueeze(-1).expand(
            target[:, :, Metadata_Label.Agg_label_start:Metadata_Label.Agg_label_end + 1].shape) > 0
        # Since the recall is calculated at field level in agg score task,
        # The target and prediction need to be transformed into shape = batch_size * src_len, AGG_NUM
        # Shape: batch_size * src_len, AGG_NUM
        agg_pred = prediction[Metadata_Output.Agg_score_res][mask_agg].clone().detach().view(-1, AGG_NUM)
        # Shape: batch_size * src_len, AGG_NUM
        agg_tgt = target[:, :, Metadata_Label.Agg_label_start:Metadata_Label.Agg_label_end + 1][
            mask_agg].clone().detach().view(-1, AGG_NUM)
        # Generate mask, Shape = batch_size * src_len, AGG_NUM
        valid_mask = (agg_tgt != -1)
        for k in RECALL_TOP_K_LIST:
            recall_res[f'numerator_agg_R@{k}'], recall_res[f'denominator_agg_R@{k}'], _, _, recall_res[
                f'mmr_numerator_agg'] = \
                MetaDataEval.recall_topk_mrr_normal(k, agg_tgt, agg_pred, valid_mask)

        return recall_res

    @staticmethod
    def msr_pair_recall_k_wrapped(target, prediction, valid_mask):
        """
        The calculation of recall at top-k of measure pair score.
        We calculate recall at 1, 3, 5 respectively.
        """
        recall_res = {}
        pred_count = {}
        target_count = {}
        src_length = target.size()[1]
        mask_pair = torch.max(target, dim=-1).values.unsqueeze(-1).expand(
            target.shape) > 0
        for k in RECALL_TOP_K_LIST:
            recall_res[f'numerator_msr_pair_R@{k}'], recall_res[
                f'denominator_msr_pair_R@{k}'], correct_pred_count, num_pos, recall_res[f'mmr_numerator_msr_pair'] = \
                MetaDataEval.recall_topk_mrr_normal(k, target[mask_pair].view(-1, src_length),
                                                    prediction[Metadata_Output.Msr_pair_res][:, :, 1][mask_pair].view(
                                                        -1,
                                                        src_length),
                                                    valid_mask[mask_pair].view(-1, src_length))
            pred_count[f'R@{k}'] = correct_pred_count
            target_count[f'R@{k}'] = num_pos

        return recall_res, pred_count, target_count

    @staticmethod
    def msr_type_recall_k_wrapped(target, prediction):
        recall_res = {}
        target_subcategory = target[:, :, Metadata_Label.Msr_type_subcategory]
        # Since the recall is calculated at field level in agg score task,
        # The target and prediction need to be transformed into shape = batch_size * src_len, AGG_NUM
        mask_field = target_subcategory != -1
        # Shape: batch_size * src_len, TYPE_NUM
        type_pred = prediction[Metadata_Output.Msr_type_res][
            mask_field.unsqueeze(-1).expand(-1, -1, len(SubCategory))].clone().detach().view(-1,
                                                                                             len(SubCategory))
        # Shape: batch_size * src_len
        type_tgt0 = target_subcategory[target_subcategory != -1]
        # Shape: batch_size * src_len, TYPE_NUM
        type_tgt = \
            torch.scatter(torch.zeros(type_pred.size(), device=target_subcategory.device), -1,
                          type_tgt0.unsqueeze(-1),
                          torch.ones(type_pred.size(), device=target_subcategory.device)).clone().detach()
        # Generate mask, Shape = batch_size * src_len, AGG_NUM
        valid_mask = (type_tgt != -1)
        for k in RECALL_TOP_K_LIST:
            recall_res[f'numerator_msr_type_R@{k}'], recall_res[f'denominator_msr_type_R@{k}'], _, _, recall_res[
                f'mmr_numerator_msr_type'] = \
                MetaDataEval.recall_topk_mrr_normal(k, type_tgt, type_pred, valid_mask)
        if len(type_pred) != 0:
            return recall_res, type_pred.argmax(-1).cpu(), type_tgt0.cpu()
        else:
            return recall_res, torch.tensor([]), torch.tensor([])

    @staticmethod
    def tricky_acc_calculate(total_record: pd.DataFrame):
        """
        This method calculate some statistics of tricky accuracy for sum task.
        The input total_record is a DataFrame, which contain the sum label, sum prediction etc.
        """
        tricky_acc_stat = {}  # The statistics that will be reported for tricky accuracy will be recorded into it.
        # Find all samples that either sum or average
        df_measure = total_record[(total_record['SumLabel'] != -1) & (total_record['AvgLabel'] != -1)]
        df_valid = df_measure[~((df_measure['SumLabel'] == 0) & (df_measure['AvgLabel'] == 0))]
        tricky_acc_stat['valid_sample_num'] = len(df_valid)
        df_no_both = df_valid[~((df_valid['SumLabel'] == 1) & (df_valid['AvgLabel'] == 1))]
        both_sum_avg_samples = len(df_valid) - len(df_no_both)
        true_correct_sample = np.sum(df_no_both['SumLabel'].values == df_no_both['SumPred'].values)
        tricky_acc_stat['sum_avg_sample_num'] = both_sum_avg_samples
        tricky_acc_stat['only_sum_num'] = len(df_no_both[df_no_both['SumLabel'] == 1])
        tricky_acc_stat['only_avg_num'] = len(df_no_both[df_no_both['AvgLabel'] == 1])
        tricky_acc_stat['no_both_right_num'] = true_correct_sample

        tricky_acc = (both_sum_avg_samples + true_correct_sample) / len(df_valid)
        tricky_acc_stat['tricky_acc'] = tricky_acc

        return tricky_acc_stat

    # The following three method are designed ndcg evaluation, and may be deprecated in the future.
    @staticmethod
    def ndcg(k: int, target: torch.Tensor, prediction: torch.Tensor, valid_mask):
        """
        Calculate the sum of ndcg score of each sample.
        """
        target_cln = target.clone().detach()
        target_cln[(~valid_mask)] = -1
        # Shape: batch_size,
        ndcg_score = ndcg(prediction, target_cln, k)

        # Exclude invalid ndcg_score: those table do not have positive sample at all
        target_cln[(~valid_mask)] = 0
        positive_sample_num = torch.sum(target_cln, dim=-1)
        valid_ndcg_score = ndcg_score[positive_sample_num > 0]
        # print(valid_ndcg_score)

        return len(valid_ndcg_score), torch.sum(valid_ndcg_score).item()

    @staticmethod
    def dim_msr_key_ndcg_wrapped(target: torch.Tensor, prediction: torch.Tensor, valid_mask):
        # mask tables without true samples
        src_len = target.size()[1]
        mask_dim = torch.max(target[:, :, Metadata_Label.Gby_score], dim=-1).values.unsqueeze(-1).expand(
            target[:, :, Metadata_Label.Gby_score].shape) > 0
        mask_msr = torch.max(target[:, :, Metadata_Label.Msr_score], dim=-1).values.unsqueeze(-1).expand(
            target[:, :, Metadata_Label.Msr_score].shape) > 0
        mask_key = torch.max(target[:, :, Metadata_Label.Key_score], dim=-1).values.unsqueeze(-1).expand(
            target[:, :, Metadata_Label.Key_score].shape) > 0
        ndcg_res = {}
        for k in RECALL_TOP_K_LIST:
            ndcg_res[f'denominator_dim_ndcg@{k}'], ndcg_res[f'dim_total_ndcg@{k}'] = \
                MetaDataEval.ndcg(k, target[:, :, Metadata_Label.Gby_score][mask_dim].view(-1, src_len),
                                  prediction[Metadata_Output.Gby_score_res][:, :, 1][mask_dim].view(
                                      -1, src_len),
                                  valid_mask[mask_dim].view(-1, src_len))
            ndcg_res[f'denominator_msr_ndcg@{k}'], ndcg_res[f'msr_total_ndcg@{k}'] = \
                MetaDataEval.ndcg(k, target[:, :, Metadata_Label.Msr_score][mask_msr].view(-1, src_len),
                                  prediction[Metadata_Output.Msr_score_res][:, :, 1][mask_msr].view(
                                      -1, src_len),
                                  valid_mask[mask_msr].view(-1, src_len))
            ndcg_res[f'denominator_key_ndcg@{k}'], ndcg_res[f'key_total_ndcg@{k}'] = \
                MetaDataEval.ndcg(k, target[:, :, Metadata_Label.Key_score][mask_key].view(-1, src_len),
                                  prediction[Metadata_Output.Key_score_res][:, :, 1][mask_key].view(
                                      -1, src_len),
                                  valid_mask[mask_key].view(-1, src_len))

        return ndcg_res

    @staticmethod
    def agg_ndcg_wrapped(target: torch.Tensor, prediction: torch.Tensor):
        ndcg_res = {}
        mask_agg = torch.max(target[:, :, Metadata_Label.Agg_label_start:Metadata_Label.Agg_label_end + 1],
                             dim=-1).values.unsqueeze(-1).expand(
            target[:, :, Metadata_Label.Agg_label_start:Metadata_Label.Agg_label_end + 1].shape) > 0
        # Since the recall is calculated at field level in agg score task,
        # The target and prediction need to be transformed into shape = batch_size * src_len, AGG_NUM
        # Shape: batch_size * src_len, AGG_NUM
        agg_pred = prediction[Metadata_Output.Agg_score_res][mask_agg].clone().detach().view(-1, AGG_NUM)
        # Shape: batch_size * src_len, AGG_NUM
        agg_tgt = target[:, :, Metadata_Label.Agg_label_start:Metadata_Label.Agg_label_end + 1][
            mask_agg].clone().detach().view(-1, AGG_NUM)
        # Generate mask, Shape = batch_size * src_len, AGG_NUM
        valid_mask = (agg_tgt != -1)
        for k in RECALL_TOP_K_LIST:
            ndcg_res[f'denominator_agg_ndcg@{k}'], ndcg_res[f'agg_total_ndcg@{k}'] = \
                MetaDataEval.ndcg(k, agg_tgt, agg_pred, valid_mask)

        return ndcg_res

    @staticmethod
    def msr_pair_ndcg_wrapped(target: torch.Tensor, prediction: torch.Tensor, valid_mask):
        ndcg_res = {}
        src_length = target.size()[1]
        mask_pair = torch.max(target, dim=-1).values.unsqueeze(-1).expand(
            target.shape) > 0
        for k in RECALL_TOP_K_LIST:
            ndcg_res[f'denominator_msr_pair_ndcg@{k}'], ndcg_res[f'msr_pair_total_ndcg@{k}'] = \
                MetaDataEval.ndcg(k, target[mask_pair].view(-1, src_length),
                                  prediction[Metadata_Output.Msr_pair_res][:, :, 1][mask_pair].view(-1,
                                                                                                    src_length),
                                  valid_mask[mask_pair].view(-1, src_length))

        return ndcg_res

    @staticmethod
    def msr_type_ndcg_wrapped(target, prediction):
        recall_res = {}
        target_subcategory = target[:, :, Metadata_Label.Msr_type_subcategory].clone().detach()
        # Since the recall is calculated at field level in agg score task,
        # The target and prediction need to be transformed into shape = batch_size * src_len, AGG_NUM
        mask_field = target_subcategory != -1
        # Shape: batch_size * src_len, TYPE_NUM
        type_pred = prediction[Metadata_Output.Msr_type_res][
            mask_field.unsqueeze(-1).expand(-1, -1, len(SubCategory))].clone().detach().view(-1,
                                                                                             len(SubCategory))
        # Shape: batch_size * src_len
        type_tgt = target_subcategory[target_subcategory != -1]
        # Shape: batch_size * src_len, TYPE_NUM
        type_tgt = \
            torch.scatter(torch.zeros(type_pred.size(), device=target_subcategory.device), -1,
                          type_tgt.unsqueeze(-1),
                          torch.ones(type_pred.size(), device=target_subcategory.device)).clone().detach()
        # Generate mask, Shape = batch_size * src_len, AGG_NUM
        valid_mask = (type_tgt != -1)
        for k in RECALL_TOP_K_LIST:
            recall_res[f'denominator_msr_type_ndcg@{k}'], recall_res[f'msr_type_total_ndcg@{k}'] = \
                MetaDataEval.ndcg(k, type_tgt, type_pred, valid_mask)
        return recall_res

    # This evaluation metric may be deprecated in the future, since we do not consider neither sum nor average
    @staticmethod
    def eval_sum_avg_4_class(sum_pred, avg_pred, sum_label, avg_label):
        """
        Evaluate the only-sum/only-average/sum&average/neither task.
        This function do the following 3 things:
        (1) integrate the label of sum and average, and give the overall label i.e.,
        only-sum[0]/only-average[1]/sum&average[2]/neither[3];
        (2) integrate the prediction result given by sum and average task,
        and give the prediction of the sample w.r.t the 4 classes;
        (3) With the calculated 4-class target and prediction, calculate the 4 * 4 confusion matrix
        :param sum_pred: sum head prediction, numpy array with dimension (valid_len, )
        :param avg_pred: average head prediction, numpy array with dimension (valid_len, )
        :param sum_label: label of whether a sample field is sum, numpy array with dimension (valid_len, )
        :param avg_label: label of whether a sample field is average, numpy array with dimension (valid_len, )
        return a dictionary which contains the whole sum/avg/s&a/neither task label, prediction and confusion matrix.
        """
        # Check the input data.
        if (len(sum_pred) != len(sum_label)) or (len(avg_pred) != len(avg_label)):
            raise Exception("Prediction and target must have same length!")
        if len(sum_label) != len(avg_label):
            raise Exception("Two task must have same length!")

        # Transform the overall label
        valid_len = len(sum_label)
        whole_sum_avg_label = -1 * np.ones(valid_len, dtype=np.int)
        whole_sum_avg_label[(sum_label == 1) & (avg_label == 0)] = 0  # only-sum
        whole_sum_avg_label[(sum_label == 0) & (avg_label == 1)] = 1  # only-avg
        whole_sum_avg_label[(sum_label == 1) & (avg_label == 1)] = 2  # sum & average
        whole_sum_avg_label[(sum_label == 0) & (avg_label == 0)] = 3  # Neither

        # Transform the overall prediction
        whole_sum_avg_pred = np.zeros(valid_len, dtype=np.int)
        whole_sum_avg_pred[(sum_pred == 1) & (avg_pred == 0)] = 0  # only-sum
        whole_sum_avg_pred[(sum_pred == 0) & (avg_pred == 1)] = 1  # only-avg
        whole_sum_avg_pred[(sum_pred == 1) & (avg_pred == 1)] = 2  # sum and avg
        whole_sum_avg_pred[(sum_pred == 0) & (avg_pred == 0)] = 3  # neither

        # Exclude invalid field (only dimension) in evaluation
        valid_mask = (whole_sum_avg_label != -1)
        whole_sum_avg_label_valid = whole_sum_avg_label[valid_mask]
        whole_sum_avg_pred_valid = whole_sum_avg_pred[valid_mask]
        conf_matrix = conf_matrix_cal(whole_sum_avg_label_valid, whole_sum_avg_pred_valid, [0, 1, 2, 3])

        return {"whole_sum_avg_label": whole_sum_avg_label,
                "whole_sum_avg_pred": whole_sum_avg_pred,
                "whole_sum_avg_conf_matrix": conf_matrix}

    # This recall_topk is designed by self, maybe deprecated in the future
    @staticmethod
    def recall_topk(k: int, target: torch.Tensor, prediction: torch.Tensor, valid_mask):
        """
        Calculate the recall at top k for dimension, measure, aggregation scoring task.
        :param k: the number of recommended fields of each table.
        :param target: Then label tensor of each field / each aggregation function.
        :param prediction: The prediction score of each field as positive / each aggregation.
        :param valid_mask: The mask indicates which fields / aggregation to be included in the evaluation.
        """
        # Clone prediction and Transform the prediction with exp (so that the prediction are in [0, 1] range)
        # Shape: batch_size, src_len (for dim/msr) / B*L, AGG_NUM (for agg)
        pred_score = torch.exp(prediction.clone().detach())
        # Fill the invalid field with negative value, so that when sorting they are at the last.
        # Shape: batch_size, src_len
        pred_score.masked_fill_(~valid_mask, -1e9)

        # Find field index of the top-k positive score.
        # Shape: batch_size, k
        _, top_k_reco = torch.topk(pred_score, k)

        # Change the label of padding token from -1 to 0. (This is helpful when checking the top-k results)
        # Shape: batch_size, k
        target_cln = target.clone().detach().masked_fill_(~valid_mask, 0)
        # Get the label of recommend field.
        reco_label = torch.gather(target_cln, -1, top_k_reco)

        # Get the increment of numerator and denominator of "R@k"
        inc_numerator = torch.sum(reco_label).item()
        # Get the groud truth positive sample number of table
        # Shape: batch_size,
        num_pos = torch.sum(target_cln, dim=-1)
        num_pos[(num_pos > k)] = k  # Maximum to be k)
        inc_denominator = torch.sum(num_pos).item()

        return inc_numerator, inc_denominator


def additional_sum_eval(conf_mat):
    """
    For a confusion matrix, the balanced accuracy is
    1 / 2 * (TN / (TN + FN) + TP / (TP + FP))
    """
    tn, fp, fn, tp = conf_mat.ravel()
    recall_0 = tn / float(tn + fp)
    precision_0 = tn / float(tn + fn)
    recall_1 = tp / float(tp + fn)
    precision_1 = tp / float(tp + fp)
    f1_0 = 2 * precision_0 * recall_0 / (precision_0 + recall_0)
    f1_1 = 2 * precision_1 * recall_1 / (precision_1 + recall_1)
    balanced_acc = 0.5 * (recall_0 + recall_1)
    macro_f1 = 0.5 * (f1_0 + f1_1)

    return balanced_acc, macro_f1

# if __name__ == "__main__":
#     # # Test whole table evaluation
#     # prediction = torch.tensor([
#     #     [[0.4, 0.6], [0.3, 0.7], [0.1, 0.2]],
#     #     [[0.8, 0.2], [0.1, 0.9], [0.4, 0.6]]
#     # ])
#     #
#     # target = torch.tensor([[-1, 1, -1], [0, 1, 1]], dtype=torch.int64)
#     # pad_mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.uint8)
#     # # num = MetaDataEval.msr_whole_table_eval(target, prediction, pad_mask)
#     # num = MetaDataEval.sum_whole_table_eval(target, prediction)
#     # print(num)
#
#     # Test recall at top k
#     torch.manual_seed(1324)
#     target = torch.tensor([[1, 0, -1, -1], [1, 1, 0, -1], [-1, -1, -1, -1]], dtype=torch.int64)
#     mask = (~(target == -1))
#     pred = torch.rand(3, 4, 2)
#     print(pred[:, :, 1])
#     # print(MetaDataEval.table_recall_topk(2, target, pred, mask))
#     print(MetaDataEval.table_ndcg(2, target, pred, mask))
