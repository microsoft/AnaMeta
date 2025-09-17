# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
The code is modified from https://github.com/allegro/allRank/blob/master/tests/losses/test_approxndcg.py
"""
from typing import List, Union, Optional

import numpy as np
import torch


def ndcg(y_pred, y_true, ats=None, gain_function=lambda x: torch.pow(2, x) - 1, padding_indicator=-1):
    """
    Normalized Discounted Cumulative Gain at k.
    Compute NDCG at ranks given by ats or at the maximum rank if ats is None.
    :param y_pred: predictions from the model, shape [batch_size, slate_length]
    :param y_true: ground truth labels, shape [batch_size, slate_length]
    :param ats: optional list of ranks for NDCG evaluation, if None, maximum rank is used
    :param gain_function: callable, gain function for the ground truth labels, e.g. torch.pow(2, x) - 1
    :param padding_indicator: an indicator of the y_true index containing a padded item, e.g. -1
    :return: NDCG values for each slate and rank passed, shape [batch_size, len(ats)]
    """
    idcg = dcg(y_true, y_true, ats, gain_function, padding_indicator)
    ndcg_ = dcg(y_pred, y_true, ats, gain_function, padding_indicator) / idcg
    idcg_mask = idcg == 0
    ndcg_[idcg_mask] = 0.  # if idcg == 0 , set ndcg to 0

    assert (ndcg_ < 0.0).sum() >= 0, "every ndcg should be non-negative"

    return ndcg_


def __apply_mask_and_get_true_sorted_by_preds(y_pred: torch.Tensor, y_true: torch.Tensor, padding_indicator=-1):
    # Shape: batch_size, slate_length
    mask = y_true == padding_indicator  # padding token with value True.

    y_pred[mask] = -1e9
    y_true[mask] = 0

    _, indices = y_pred.sort(descending=True, dim=-1)
    return torch.gather(y_true, dim=1, index=indices)


def dcg(y_pred: torch.Tensor, y_true: torch.Tensor, ats: Optional[Union[int, List]] = None,
        gain_function=lambda x: torch.pow(2, x) - 1, padding_indicator=-1):
    """
    Discounted Cumulative Gain at k.
    Compute DCG at ranks given by ats or at the maximum rank if ats is None.
    :param y_pred: predictions from the model, shape [batch_size, slate_length]
    :param y_true: ground truth labels, shape [batch_size, slate_length]
    :param ats: optional list of ranks for DCG evaluation, if None, maximum rank is used
    :param gain_function: callable, gain function for the ground truth labels, e.g. torch.pow(2, x) - 1
    :param padding_indicator: an indicator of the y_true index containing a padded item, e.g. -1
    :return: DCG values for each slate and evaluation position, shape [batch_size, len(ats)]
    """
    # Shape: batch_size, slate_length
    y_true = y_true.clone().detach()
    y_pred = y_pred.clone().detach()

    actual_length = y_true.shape[1]  # slate_length

    # The ranks of each slate
    if ats is None:
        ats = [actual_length]
    elif isinstance(ats, int):
        ats = [ats]
    ats = [min(at, actual_length) for at in ats]

    # The sorted value of prediction.
    # Shape: batch_size, slate_length
    true_sorted_by_preds = __apply_mask_and_get_true_sorted_by_preds(y_pred, y_true, padding_indicator)
    # The denominator for each relative score
    # Shape: slate_length,
    discounts = (torch.tensor(1) / torch.log2(torch.arange(true_sorted_by_preds.shape[1], dtype=torch.float) + 2.0)).to(
        device=true_sorted_by_preds.device)
    # The gain of each recommendation
    # Shape: batch_size, slate_length
    gains = gain_function(true_sorted_by_preds)
    # Get the true score of each recommendation
    # Shape: batch_size, max_rank
    discounted_gains = (gains * discounts)[:, :np.max(ats)]

    cum_dcg = torch.cumsum(discounted_gains, dim=1)

    ats_tensor = torch.tensor(ats, dtype=torch.long) - torch.tensor(1)
    # Shape: batch_size
    dcg_ = cum_dcg[:, ats_tensor]

    return dcg_


if __name__ == "__main__":
    rank = 3
    torch.manual_seed(1324)
    target = torch.tensor([[1, 0, -1, -1], [1, 1, 0, -1], [-1, -1, -1, -1]])
    print(target.dtype)
    pred = torch.rand(3, 4)
    print(pred)
    ndcg_score = ndcg(pred, target, rank)
    print(ndcg_score)
