"""Exact k-nearest-neighbour search with the interface of KNN_CUDA 0.2.

The wheel linked in the README (github.com/unlimblue/KNN_CUDA) returns 404.
KNN_CUDA is a brute-force search, so an exact search in PyTorch gives the
same neighbours (up to ties), sorted by distance.
"""
import torch
from torch import nn


class KNN(nn.Module):
    """k nearest points of `ref` for each point of `query`.

    transpose_mode=True:  ref B x N x D, query B x M x D, output B x M x k.
    transpose_mode=False: ref B x D x N, query B x D x M, output B x k x M.
    """

    def __init__(self, k, transpose_mode=False):
        super().__init__()
        self.k = k
        self.transpose_mode = transpose_mode

    def forward(self, ref, query):
        if ref.size(0) != query.size(0):
            raise ValueError("ref and query need the same batch size")
        with torch.no_grad():
            if not self.transpose_mode:
                ref, query = ref.transpose(1, 2), query.transpose(1, 2)
            dist = torch.cdist(query.float(), ref.float(), compute_mode="donot_use_mm_for_euclid_dist")
            dist, idx = dist.topk(self.k, dim=2, largest=False, sorted=True)
            if not self.transpose_mode:
                dist, idx = dist.transpose(1, 2).contiguous(), idx.transpose(1, 2).contiguous()
        return dist, idx
