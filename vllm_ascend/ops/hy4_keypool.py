
"""HY4 Prefill adapters for the A5 KeyPool and FlashInfer PKI operators."""
from functools import lru_cache
import os

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


def keypool_enabled():
    return os.getenv("VLLM_ASCEND_HY4_KEYPOOL", "0") == "1"


def pki_enabled():
    return os.getenv("VLLM_ASCEND_HY4_PKI", "0") == "1"


def pool_complete_groups(raw, wk, gate, ape):
    """Pool complete (already assembled) groups, leaving RMSNorm and RoPE to HY4."""
    groups, ratio, width = raw.shape
    assert ratio == 4 and width == 128
    assert wk.shape == gate.shape == (128, 128)
    from flashinfer.hy4 import key_pool

    hidden = raw.reshape(1, groups * ratio, width).float().contiguous()
    pooled = key_pool(
        hidden, wk.contiguous(), gate.contiguous(), ape.contiguous(),
        cmp_ratio=ratio, norm_eps=1e-6, rotary_mode=1, backend="ascendc",
    )
    logger.info_once("HY4 Prefill uses FlashInfer cache-free FP32 KeyPool for complete pooled keys.")
    return pooled.reshape(groups, width)


@lru_cache(maxsize=1024)
def _pki_metadata(device, stream_handle, rows, groups, tail, heads, ratio, topk):
    from flashinfer.hy import pool_key_indexer_metadata

    tails = torch.full((1,), tail, dtype=torch.int32, device=device)
    return pool_key_indexer_metadata(
        heads, topk, ratio, tails,
        max_seqlen_q=rows, max_seqlen_k=groups, backend="ascendc",
    )


def supports_prefill_pki(query, rows, visible, pool_rows, *, tp_shard, ratio, budget):
    from vllm_ascend.device.device_config import is_950

    return (
        pki_enabled()
        and is_950()
        and not tp_shard
        and ratio == 4
        and budget == 511
        and query.shape[-2:] == (16, 128)
        and 1 <= rows <= 8192
        and rows <= visible
        and 0 <= visible // ratio <= min(65536, pool_rows)
    )


def pool_key_indices(query, weights, packed_pool, visible, ratio, topk):
    from flashinfer.hy import pool_key_indexer

    rows, heads, width = query[0].shape
    complete, tail = divmod(visible, ratio)
    q, q_scale = query
    k, k_scale = packed_pool
    stream = torch.npu.current_stream(q.device)
    plan = _pki_metadata(q.device, stream.npu_stream, rows, complete, tail, heads, ratio, topk)
    indices, _ = pool_key_indexer(
        q.unsqueeze(0), k[:complete].reshape(1, complete, 1, width),
        weights.float().contiguous().unsqueeze(0),
        q_scale.float().contiguous().unsqueeze(0),
        k_scale[:complete].float().contiguous().reshape(1, complete, 1),
        topk, ratio, plan, backend="ascendc",
    )
    logger.info_once("HY4 Prefill uses FlashInfer AscendC PoolKeyIndexer and metadata.")
    return indices.reshape(rows, topk)
