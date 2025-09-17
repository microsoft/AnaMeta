# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import logging
import os
from copy import deepcopy
from timeit import default_timer as timer
from typing import List

import numpy as np
import torch
import torch.nn as nn
import wandb
from optimizer import AdamW
from torch.cuda.streams import Stream
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.config import MODE2LOSS
from metadata.column_type import SubCategory, Category
from metadata.evaluations import MetaDataEval, EvalReporter
from metadata.metadata_data.table_fields import Metadata_Label
from metadata.utils import Metadata_Output
from util import to_device, save_checkpoint

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
writer = SummaryWriter('tensorboard_logs')


def input_data_preprocess(data, embed_model, device):
    if embed_model == "tabbie":  # Tabbie
        emb_len = data["inputs"]["table_model"]["embedding"].size()[-1]
        embedding = data["inputs"]["table_model"]["embedding"]
        data["inputs"]["table_model"]["embedding"] = embedding[:, :, :int(emb_len / 2)] + embedding[:, :,
                                                                                          int(
                                                                                              emb_len / 2):]  # TODO: average
        del embedding
    if "table_model" in data["inputs"] and "entity" in data["inputs"][
        "table_model"]:  # Make sure fields with msr type don't have entity
        msr_type_label = data["outputs"]["fields"][:, :, Metadata_Output.Msr_type_res]
        col_ids_ori = data["inputs"]["table_model"]["col_ids"]
        col_ids = deepcopy(col_ids_ori) - 1  # index == 0 means query or pad
        col_ids[col_ids_ori == 0] = 0  # Avoid index = -1
        msr_type_label_table_model = msr_type_label.gather(-1, col_ids)
        msr_type_label_table_model[col_ids_ori == 0] = -1  # Make sure original index == 0 -> msr type = -1
        msr_type_label_table_model = msr_type_label_table_model.unsqueeze(-1).expand(-1, -1,
                                                                                     data["inputs"]["table_model"][
                                                                                         "entity"].shape[-1])
        data["inputs"]["table_model"]["entity"][msr_type_label_table_model != -1] = 0

        msr_type_label = msr_type_label.unsqueeze(-1).expand(-1, -1,
                                                             data["inputs"]["table_model"]["col_type"].shape[-1])
        data["inputs"]["table_model"]["col_type"][msr_type_label != -1] = 0
        data["inputs"]["table_model"]["property"][msr_type_label != -1] = 0
    if embed_model == "tapas-fine-tune":
        # The original tokenizer generate rank before truncation, but this will cause max rank > record length.
        # If the rank > the record length, we change it to the record length for the moment
        data["inputs"]["table_model"]["token_type_ids"][:, :, 2] = \
            torch.where(data["inputs"]["table_model"]["token_type_ids"][:, :, 2] < 256,
                        data["inputs"]["table_model"]["token_type_ids"][:, :, 2],
                        255 * torch.ones(data["inputs"]["table_model"]["token_type_ids"][:, :, 2].size(),
                                         device=device,
                                         dtype=data["inputs"]["table_model"]["token_type_ids"].dtype))
        record_len = torch.max(data["inputs"]["table_model"]["token_type_ids"][:, :, 2], dim=-1,
                               keepdim=True).values.expand(-1, data[
            "inputs"]["table_model"]["token_type_ids"].size(1))
        data["inputs"]["table_model"]["token_type_ids"][:, :, 5] = \
            torch.where(data["inputs"]["table_model"]["token_type_ids"][:, :, 5] <= record_len,
                        data["inputs"]["table_model"]["token_type_ids"][:, :, 5],
                        record_len * torch.ones(data["inputs"]["table_model"]["token_type_ids"][:, :, 5].size(),
                                                device=device,
                                                dtype=data["inputs"]["table_model"]["token_type_ids"].dtype))
        data["inputs"]["table_model"]["token_type_ids"][:, :, 4] = \
            torch.where(data["inputs"]["table_model"]["token_type_ids"][:, :, 4] <= record_len,
                        data["inputs"]["table_model"]["token_type_ids"][:, :, 4],
                        record_len * torch.ones(data["inputs"]["table_model"]["token_type_ids"][:, :, 4].size(),
                                                device=device,
                                                dtype=data["inputs"]["table_model"]["token_type_ids"].dtype))


class MetaDataTrainer:
    def __init__(self, model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
                 class_weight, device, epoch_init_fn, mode: str = "general", lr: float = 1e-4, betas=(0.9, 0.999),
                 weight_decay: float = 0.01,
                 log_freq: int = 10, both_neg_weight=1.0, no_label_weight=1.0, rank=0,
                 use_df=True, embed_model=None):
        """
        :param model: model which you want to train
        :param train_loader: train dataset loader
        :param test_loader: test dataset loader
        :param class_weight: List of three tuples, indicating the weight assignment for measure task, sum task and average task
        :param log_freq: logging frequency of the batch iteration
        :param both_neg_weight: loss weight on both field
        """
        self.mode = mode
        self.embed_model = embed_model
        # Setup cuda device for training
        self.device = torch.device(device)
        self.model = model
        self.epoch_fn = epoch_init_fn

        self.train_data = train_loader
        self.test_data = test_loader
        if self.embed_model == "tapas-fine-tune":  # tapas will be trained after epoch 1
            for para in self.model.module.tapas.parameters():
                para.requires_grad = False
        self.optim = AdamW(filter(lambda p: p.requires_grad, self.model.module.parameters()), lr=lr, betas=betas,
                           weight_decay=weight_decay)
        logger = logging.getLogger("Trainer")
        logger.info(class_weight)
        # NLLLoss for msr & dim task
        self.msr_dim_criterion = nn.NLLLoss(ignore_index=-1, reduction="none",
                                            weight=torch.Tensor(class_weight[0]).to(self.device))
        # NLLLoss for msr & dim & primary score task
        self.score_criterion = nn.NLLLoss(ignore_index=-1, reduction="none")
        # NLLLoss for msr pair task
        self.msr_pair_criterion = nn.NLLLoss(ignore_index=-1, reduction="none")

        # NLLLoss for msr type cls
        self.msr_type_criterion = nn.NLLLoss(ignore_index=-1, reduction="none")
        # weight=Msr_Type_Weight.to(self.device)) TODO: Add weight
        self.log_freq = log_freq
        self.both_neg_weight = both_neg_weight
        self.no_label_weight = no_label_weight

        self.rank = rank

        self.use_df = use_df

    def train(self, epoch: int):
        return self.iteration(epoch, self.train_data)

    def test(self, epoch: int):
        return self.iteration(epoch, self.test_data, is_train=False)

    def iteration(self, epoch: int, data_loader: DataLoader, is_train=True):
        """
        redefine the task as
        1. recognize Msr field (according to Msr Label)
        2. recall both field from all Msr field (Msr Label = 1, and according to Dim Label)
        3. Sum aggregation classification
        4. average aggregation classification
        5. aggregation function scoring. (multi-classification)
        6. Dimension scoring (binary-classification).
        7. Measure scoring (binary-classification).

        :param epoch: current epoch index;
        :param data_loader: torch.utils.data.DataLoader for iteration
        :param is_train: boolean value of is train or test
        """
        str_code = "train@{}".format(os.getpid()) if is_train else "test@{}".format(os.getpid())
        logger = logging.getLogger("EP%d_%s" % (epoch, str_code))

        # Fine tune
        if self.embed_model == "tapas-fine-tune" and epoch == 1 and is_train:
            for para in self.model.module.tapas.parameters():
                para.requires_grad = True
            self.optim.add_param_group({'params': self.model.module.tapas.parameters()})

        self.model.train(is_train)
        self.epoch_fn(epoch)
        loss_sum = 0.0
        losses_sum = torch.zeros(len(Metadata_Output))
        # The total confusion matrix of each task
        total_conf_matrices = {
            "msr_conf_matrix": np.zeros((2, 2), dtype=int),
            "msr_pair_matrix": np.zeros((2, 2), dtype=int),
            "msr_type_conf_matrix": np.zeros((len(SubCategory), len(SubCategory)), dtype=int),  # SubCategory
            "msr_type0_conf_matrix": np.zeros((len(Category), len(Category)), dtype=int),  # Category
        }

        start = timer()
        total_batch = len(data_loader)
        batch_num = 0
        with torch.set_grad_enabled(is_train):
            for data in self.pipeline(data_loader):
                loss, eval_res, losses = self.calculate(data, is_train)
                loss_sum += loss
                losses_sum += losses
                # Accumulate each confusion matrix
                for conf_mat_name in total_conf_matrices:
                    total_conf_matrices[conf_mat_name] += eval_res[conf_mat_name]
                if batch_num % 10 == 0:
                    logger.info(f"batch {batch_num} / {total_batch}")
                batch_num += 1
                del data, loss, eval_res

        avg_loss = loss_sum / total_batch
        avg_losses = losses_sum / total_batch

        # Calculate and report performance of different tasks.
        acc_records, prf1_records = EvalReporter.report_eval(total_conf_matrices, logger, rank=self.rank)

        return avg_loss, total_batch, total_conf_matrices, acc_records, prf1_records, avg_losses

    def loss_dim_msr_score(self, prediction: List[torch.Tensor],
                           target: torch.Tensor, no_label_weight=1.0, vendor_weight=0):
        """
        Loss calculation for dimension scoring and measure scoring task.
        :param prediction: the prediction of each field w.r.t dimension and measure scoring task,
        which is a tuple that container two tensors both with shape batch_size * src_len * 2.
        :param target: the label of each field (B, L, 2) w.r.t dimension and measure.
        :param no_label_weight: weight assigned for no labeled data (Neither used as dimension nor measure).
        :param vendor_weight: weight assigned for vendor data.
        """
        # Shape: batch_size, src_len, 2
        measure_pred, dimension_pred = prediction[0].clone(), prediction[1].clone()
        # Shape: batch_size, src_len
        dimension_tgt, measure_tgt = target[:, :, 0].clone(), target[:, :, 1].clone()

        # The field that are neither used as dimension nor measure are no labeled field
        # Create a mask that indicate which are no labeled field
        # Shape: batch_size, src_len
        no_label_mask = ((target[:, :, 0] == 0) & (target[:, :, 1] == 0))  # (B, L)
        # Create a mask that indicate the data from vendor
        # vendor_mask = (is_vendor[:, :] == 1)

        # Calculate loss of dimension scoring head.
        # Element-wise NLLLoss of dimension scoring
        # Shape: batch_size, src_len
        element_dim_score_loss = self.score_criterion(dimension_pred.permute(0, 2, 1), dimension_tgt)
        # For loss of no labeled field, times the original one with no_label_weight
        element_dim_score_loss[no_label_mask] *= no_label_weight
        # element_dim_score_loss[vendor_mask] *= vendor_weight
        # Sum Loss together
        dim_score_loss = torch.sum(element_dim_score_loss)

        # Calculate loss of measure scoring Head.
        # Element-wise NLLLoss of measure scoring
        # Shape: batch_size, src_len
        element_msr_score_loss = self.score_criterion(measure_pred.permute(0, 2, 1), measure_tgt)
        element_msr_score_loss[no_label_mask] *= no_label_weight
        # element_dim_score_loss[vendor_mask] *= vendor_weight
        msr_score_loss = torch.sum(element_msr_score_loss)

        del element_dim_score_loss, element_msr_score_loss, no_label_mask, dimension_pred, measure_pred, dimension_tgt, measure_tgt
        return dim_score_loss + msr_score_loss

    def loss_main_task(self, prediction, target):
        """
        Loss calculation for (1) Measure field classification; (2) Dim field classification;
        # (3) Sum field classification; (4) Sum and Average field classification.
        :param prediction: model prediction, a tuple consist of 4 tensors. Each with shape (batch_size, src_len, 2)
        :param target: label of each field w.r.t dimension, measure, sum, average. The shape is (batch_size, src_len, 4)
        # :param prod_label: the label for "Product" aggregation. Shape = batch_size, src_len
        # :param is_vendor: whether the data from vendor
        # :param dim_neg_weight: weight assigned for both fields
        """
        # 1. Basic preparation
        # Get the target, Shape: batch_size, src_len
        msr_tgt = target[1]
        dim_tgt = target[0]
        # Generate invalid_mask for no-labeled data
        # Shape: batch_size, src_len, 4
        mask_t1 = ((dim_tgt == 0) & (msr_tgt == 0))
        # Clone the original target tensor and use invalid mask
        # Shape: batch_size, src_len, 4
        msr_tgt_cln = msr_tgt.clone()
        msr_tgt_cln[mask_t1] = -1

        # 2. Measure task loss:
        # Reshape measure prediction
        # Shape: batch_size, 2, src_len
        msr_pred = prediction.clone().permute(0, 2, 1)
        # Shape: batch_size, src_len
        loss_msr_task = self.msr_dim_criterion(msr_pred, msr_tgt_cln)
        tot_loss_msr = torch.sum(loss_msr_task)  # sum the measure-task loss of each sample

        tot_loss = tot_loss_msr

        del tot_loss_msr, loss_msr_task, msr_tgt, msr_pred, mask_t1
        return tot_loss

    def loss_agg_score(self, prediction: torch.Tensor, target: torch.Tensor):
        """
        Loss calculation of aggregation scoring.
        :param prediction: the prediction tensor of aggregation scoring. shape: batch_size, src_len, 9;
        :param target: the target tensor of aggregation scoring. shape: batch_size, src_len, 9;

        """
        # Clone the target tensor and reshape the target and prediction
        # Shape: batch_size * src_len, 9
        agg_tgt = target.clone().view(-1, 9)
        # Shape: batch_size * src_len, 9
        prediction = prediction.clone()

        agg_pred = prediction.view(-1, 9)

        # Ignore the field that are not used as measure
        # (use the fact that the sum of target of no-measure field, no-label field and padding field should <= 0)
        # Shape: batch_size * src_len, 9
        sum_tgt = torch.sum(agg_tgt, dim=-1).unsqueeze(-1).repeat(1, 9)
        msr_indicator = (sum_tgt > 0)
        # Get the prediction, target, the sum of target after excluding dimension field
        # Shape: valid_len, 9; where valid_len = batch_size * src_len - #(pad field) - #(no-measure) - #(no-label)
        agg_pred = agg_pred[msr_indicator].view(-1, 9)
        agg_tgt = agg_tgt[msr_indicator].view(-1, 9)
        sum_tgt = sum_tgt[msr_indicator].view(-1, 9)

        # Average the label. E.g., if a sample is both used as sum and average, then the label is (0.5, 0.5, ...)
        # Shape: valid_len, 9
        agg_tgt = agg_tgt.true_divide(sum_tgt)
        # manual negative log likelihood loss
        # loss = -torch.sum(agg_pred * agg_tgt * AGG_Weight.to(self.device).unsqueeze(0).expand(agg_tgt.size()))
        loss = -torch.sum(agg_pred * agg_tgt)

        del agg_tgt, sum_tgt, agg_pred, msr_indicator, prediction
        return loss

    def loss_key_score(self, prediction: torch.Tensor,
                       target: torch.Tensor, vendor_weight=0):
        """
        Loss calculation for primary key scoring task.
        :param prediction: the prediction of each field w.r.t primary key scoring task,
        which is a tuple that container two tensors both with shape batch_size * src_len * 2.
        :param target: the label of each field (B, L) w.r.t primary key.
        :param is_vendor: whether the data from vendor.
        :param vendor_weight: weight assigned for vendor data.
        """

        # Create a mask that indicate the data from vendor
        # vendor_mask = (is_vendor[:, :] == 1)

        # Calculate loss of primary key scoring Head.
        # Element-wise NLLLoss of primary key scoring
        # Shape: batch_size, src_len
        element_score_loss = self.score_criterion(prediction.permute(0, 2, 1), target)
        # element_score_loss[vendor_mask] *= vendor_weight
        score_loss = torch.sum(element_score_loss)

        del element_score_loss
        return score_loss

    def loss_msr_key_gby_score(self, prediction: List[torch.Tensor],
                               target: List[torch.Tensor], no_label_weight=1.0):
        """
        Loss calculation for dimension scoring and measure scoring task.
        :param prediction: the prediction of each field w.r.t dimension and measure scoring task,
        which is a tuple that container two tensors both with shape batch_size * src_len * 2.
        :param target: the label of each field (B, L, 2) w.r.t dimension and measure.
        :param is_vendor: whether the data from vendor.
        :param no_label_weight: weight assigned for no labeled data (Neither used as dimension nor measure).
        :param vendor_weight: weight assigned for vendor data.
        """
        # Shape: batch_size, src_len, 2
        measure_pred, key_pred, gby_pred = prediction[0].clone(), prediction[1].clone(), prediction[2].clone()
        # Shape: batch_size, src_len
        # Measure/dimension target
        dim_tgt, msr_tgt = target[3].clone(), target[4].clone()
        # primary target
        measure_tgt, key_tgt, gby_tgt = target[0].clone(), target[1].clone(), target[2].clone()

        # The field that are neither used as dimension nor measure are no labeled field
        # Create a mask that indicate which are no labeled field
        # Shape: batch_size, src_len
        no_label_mask = ((dim_tgt == 0) & (msr_tgt == 0))  # (B, L)

        # Calculate loss of key scoring head.
        # Element-wise NLLLoss of dimension scoring
        # Shape: batch_size, src_len
        element_key_score_loss = self.score_criterion(key_pred.permute(0, 2, 1), key_tgt)
        # For loss of no labeled field, times the original one with no_label_weight
        element_key_score_loss[no_label_mask] *= no_label_weight
        # Sum Loss together
        key_score_loss = torch.sum(element_key_score_loss)

        # Calculate loss of group by scoring head.
        # Element-wise NLLLoss of dimension scoring
        # Shape: batch_size, src_len
        element_gby_score_loss = self.score_criterion(gby_pred.permute(0, 2, 1), gby_tgt)
        # For loss of no labeled field, times the original one with no_label_weight
        element_gby_score_loss[no_label_mask] *= no_label_weight
        # Sum Loss together
        gby_score_loss = torch.sum(element_gby_score_loss)

        # Calculate loss of measure scoring Head.
        # Element-wise NLLLoss of measure scoring
        # Shape: batch_size, src_len
        element_msr_score_loss = self.score_criterion(measure_pred.permute(0, 2, 1), measure_tgt)
        element_msr_score_loss[no_label_mask] *= no_label_weight
        msr_score_loss = torch.sum(element_msr_score_loss)

        return msr_score_loss, gby_score_loss, key_score_loss

    def loss_msr_pair_score(self, prediction: torch.Tensor, target: torch.Tensor):
        '''
        Loss calculation for measure pair score
        '''
        # Calculate loss of msr pair scoring Head.
        # Element-wise NLLLoss of primary key scoring
        # Shape: batch_size, pair_len
        element_score_loss = self.msr_pair_criterion(prediction.permute(0, 2, 1), target)
        score_loss = torch.sum(element_score_loss)

        del element_score_loss
        return score_loss

    def loss_msr_type_score(self, prediction: torch.Tensor, target: torch.Tensor):
        '''
        Loss calculation for measure pair score
        '''
        # Calculate loss of msr type scoring Head.
        # Element-wise NLLLoss of primary key scoring
        # Shape: batch_size, pair_len
        element_score_loss = self.msr_type_criterion(prediction.permute(0, 2, 1), target)
        score_loss = torch.sum(element_score_loss)

        del element_score_loss
        return score_loss

    def calculate(self, data, is_train: bool):
        """
        Calculate loss and confusion matrix for the current batch

        :param data: input data batch. a dictionary with 'inputs' and 'outputs'.
                     The dimension of data['inputs'] is (B, L, H);
                     The dimension of data['outputs'] is (B, L, 7)
        :param is_train: indicate whether the state is training or evaluating
        """
        input_data_preprocess(data, self.embed_model, self.device)
        torch.cuda.empty_cache()

        with torch.set_grad_enabled(is_train):
            # 1. forward passing
            # the 1st head of Model is for measure classification;
            # the 2nd head of Model is for recall both from measure;
            # the 3rd head of Model is for sum aggregation classification;
            # the 4th head of Model is for average aggregation classification.
            # the 5th head of Model is for aggregation scoring (multi-classification).
            # the 6th head of Model is for dimension scoring (binary classification)
            # the 7th head of Model is for measure scoring (binary classification)
            # the 8th head of Model is for primary key scoring (binary classification)
            # the 9th head of Model is for measure pair scoring (binary classification)
            # the 10th head of Model is for measure type classification (multi-classification).
            prediction = self.model(data['inputs'], mode=self.mode)
            # print(prediction)
            target = data['outputs']

            losses = torch.zeros(len(Metadata_Output))

            # 2. NLL(negative log likelihood) loss of binary classification result
            loss0 = self.loss_main_task(prediction[Metadata_Output.Msr_res],
                                        [target['fields'][:, :, Metadata_Label.Dim_label],
                                         target['fields'][:, :, Metadata_Label.Msr_label]])  # ,
            loss1 = self.loss_agg_score(prediction[Metadata_Output.Agg_score_res],
                                        target['fields'][:, :,
                                        Metadata_Label.Agg_label_start:Metadata_Label.Agg_label_end + 1])
            loss2, loss3, loss4 = self.loss_msr_key_gby_score(
                [prediction[Metadata_Output.Msr_score_res], prediction[Metadata_Output.Key_score_res],
                 prediction[Metadata_Output.Gby_score_res]],
                [target['fields'][:, :, Metadata_Label.Msr_score], target['fields'][:, :, Metadata_Label.Key_score],
                 target['fields'][:, :, Metadata_Label.Gby_score],
                 target['fields'][:, :, Metadata_Label.Dim_label], target['fields'][:, :, Metadata_Label.Msr_label]],
                self.no_label_weight)

            loss5 = self.loss_msr_pair_score(prediction[Metadata_Output.Msr_pair_res], target['msr_pairs'])
            loss6 = self.loss_msr_type_score(prediction[Metadata_Output.Msr_type_res],
                                             target["fields"][:, :, Metadata_Label.Msr_type_subcategory])

            loss_list = [loss0, loss1, loss2, loss3, loss4, loss5, loss6]
            loss = sum([loss_list[i] for i in MODE2LOSS[self.mode]])
            losses += torch.tensor(loss_list)

            # 3. backward and optimization only in train
            if is_train:
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()

            # 4. evaluation metrics
            eval_res = MetaDataEval.all_eval_wrapped(target, prediction)

            # 5. get the loss value
            loss_val = loss.item()
            torch.cuda.empty_cache()
            del loss, loss0, loss1, loss2, loss4, target, prediction, data
            return loss_val, eval_res, losses

    def pipeline(self, loader: DataLoader):
        """
        Software pipeline to help load next batch while the previous batch is being processed.
        See https://dev.azure.com/msresearch/GCR/_wiki/wikis/GCR.wiki/3390/Pre-fetching-(Software-Pipelining)
        """
        stream = Stream(self.device)
        first = True
        data = None
        for next_data in loader:
            with torch.cuda.stream(stream):
                next_data = to_device(next_data, self.device, non_blocking=True)
            if not first:
                yield data
            else:
                first = False
            torch.cuda.current_stream().wait_stream(stream)
            data = next_data
        yield data


def train(train_data_loader, valid_data_loader, model, model_path, both_neg_weight, no_label_weight, class_weight, mode,
          device, epoch_init_fn,
          epochs=30, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01, log_freq=200, model_save_freq=1, rank=0,
          use_df=True, embed_model=None):
    if rank == 0:
        wandb.define_metric('epoch')
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("valid/*", step_metric="epoch")

    logger = logging.getLogger(f"{model.__class__.__name__} train()")
    logger.info(f"{model.__class__.__name__} #parameters = {sum([param.nelement() for param in model.parameters()])}")

    logger.info(f"Creating {model.__class__.__name__} trainer")
    logger.info(f"Weight on loss of measure task is {class_weight[0]}")
    logger.info(f"Weight on loss of sum task is {class_weight[1]}")
    logger.info(f"Weight on loss of average taks is {class_weight[2]}")
    logger.info(f"Weight on loss of both field is {both_neg_weight}")
    trainer = MetaDataTrainer(model, device=device, mode=mode, train_loader=train_data_loader,
                              test_loader=valid_data_loader, epoch_init_fn=epoch_init_fn,
                              class_weight=class_weight, lr=lr, betas=betas, weight_decay=weight_decay,
                              log_freq=log_freq, both_neg_weight=both_neg_weight, no_label_weight=no_label_weight,
                              rank=rank,
                              use_df=use_df, embed_model=embed_model)

    logger.info("Training start! \n")
    ba = 0
    acc_records = None
    prf1_records = None
    for epoch in range(epochs + 1):
        training_loss_sum, _, _, training_acc_records, _, training_losses = trainer.train(epoch)
        writer.add_scalar('loss/training_loss', training_loss_sum, epoch)
        writer.add_scalar('loss/training_loss0', training_losses[0], epoch)
        writer.add_scalar('loss/training_loss1', training_losses[1], epoch)
        writer.add_scalar('loss/training_loss2', training_losses[2], epoch)
        writer.add_scalar('loss/training_loss3', training_losses[3], epoch)
        writer.add_scalar('loss/training_loss4', training_losses[4], epoch)
        writer.add_scalar('msr_acc/training_msr_acc', training_acc_records['msr_conf_matrix'], epoch)
        writer.add_scalar('msr_pair_acc/training_msr_pair_acc', training_acc_records['msr_pair_matrix'], epoch)
        writer.add_scalar('msr_pair_acc/training_msr_type_acc', training_acc_records['msr_type_conf_matrix'], epoch)
        if rank == 0:
            wandb.log({
                "epoch": epoch,
                "train/loss": training_loss_sum,
                "train/loss0": training_losses[0],
                "train/loss1": training_losses[1],
                "train/loss2": training_losses[2],
                "train/loss3": training_losses[3],
                "train/loss4": training_losses[4],
                "train/msr_acc": training_acc_records['msr_conf_matrix'],
                "train/msr_pair": training_acc_records['msr_pair_matrix'],
                "train/msr_type": training_acc_records['msr_type_conf_matrix'],
            })

        if epoch % model_save_freq == 0:
            output_path = save_checkpoint(model_path, epoch, trainer.model.module, trainer.optim)
            logger.info("EP%d Model Saved on: " % epoch + output_path)

        if valid_data_loader is not None and len(valid_data_loader) != 0:
            logger.info("Validation start!")
            validation_loss_sum, _, _, validation_acc_records, _, validation_losses = trainer.test(epoch)
            writer.add_scalar('loss/validation_loss', validation_loss_sum, epoch)
            writer.add_scalar('loss/validation_loss0', validation_losses[0], epoch)
            writer.add_scalar('loss/validation_loss1', validation_losses[1], epoch)
            writer.add_scalar('loss/validation_loss2', validation_losses[2], epoch)
            writer.add_scalar('loss/validation_loss3', validation_losses[3], epoch)
            writer.add_scalar('loss/validation_loss4', validation_losses[4], epoch)
            writer.add_scalar('msr_acc/validation_msr_acc', validation_acc_records['msr_conf_matrix'], epoch)
            writer.add_scalar('msr_pair_acc/validation_msr_pair_acc', validation_acc_records['msr_pair_matrix'], epoch)
            writer.add_scalar('msr_pair_acc/validation_msr_type_acc', validation_acc_records['msr_type_conf_matrix'],
                              epoch)

            if rank == 0:
                wandb.log({
                    "valid/loss": training_loss_sum,
                    "valid/loss0": training_losses[0],
                    "valid/loss1": training_losses[1],
                    "valid/loss2": training_losses[2],
                    "valid/loss3": training_losses[3],
                    "valid/loss4": training_losses[4],
                    "valid/msr_acc": training_acc_records['msr_conf_matrix'],
                    "valid/msr_pair": training_acc_records['msr_pair_matrix'],
                    "valid/msr_type": training_acc_records['msr_type_conf_matrix'],
                })

        logger.info('\n')
    logger.info("Training end!")
    return acc_records, prf1_records, output_path


def add_fake_sample(value, mask=False):
    if type(value) == dict:
        for key in value.keys():
            value[key] = add_fake_sample(value[key], "mask" in key)
        return value
    elif type(value) == torch.Tensor:
        if mask:
            return torch.cat((value, torch.ones(value[0].size(), device=value.device, dtype=value.dtype).unsqueeze(0)),
                             dim=0)
        else:
            return torch.cat((value, torch.ones(value[0].size(), device=value.device, dtype=value.dtype).unsqueeze(0)),
                             dim=0)
    else:
        return value
