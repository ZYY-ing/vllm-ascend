"""HY4 Prefill and Decode adapters for the A5 KeyPool and FlashInfer PKI operators."""

import os
from functools import lru_cache

import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)


def keypool_enabled():
    return os.getenv("VLLM_ASCEND_HY4_KEYPOOL", "0") == "1"


def pki_enabled():
    return os.getenv("VLLM_ASCEND_HY4_PKI", "0") == "1"


def pool_complete_groups(raw, wk, gate, ape, *, gamma=None, eps=1e-6):
    """Keep FP32 for Prefill's fused RoPE path and fuse RMSNorm for BF16 Decode."""
    groups, ratio, width = raw.shape
    assert ratio == 4 and width == 128
    assert wk.shape == gate.shape == (128, 128)
    from flashinfer.hy4 import key_pool

    hidden = raw.reshape(1, groups * ratio, width).float().contiguous()
    pooled = key_pool(
        hidden,
        wk.contiguous(),
        gate.contiguous(),
        ape.contiguous(),
        cmp_ratio=ratio,
        norm_eps=eps,
        rotary_mode=1,
        rms_norm_weight=gamma,
        backend="ascendc",
    )
    if gamma is None:
        logger.info_once("HY4 Prefill uses FlashInfer cache-free FP32 KeyPool for complete pooled keys.")
    else:
        logger.info_once("HY4 Decode uses FlashInfer KeyPool with RMSNorm.")
    return pooled.reshape(groups, width)


@lru_cache(maxsize=1024)
def _pki_metadata(device, stream_handle, rows, groups, tail, heads, ratio, topk):
    from flashinfer.hy import pool_key_indexer_metadata

    tails = torch.full((1,), tail, dtype=torch.int32, device=device)
    return pool_key_indexer_metadata(
        heads,
        topk,
        ratio,
        tails,
        max_seqlen_q=rows,
        max_seqlen_k=groups,
        backend="ascendc",
    )


def _supports_pki_schedule(device, rows, pools):
    # Split reductions in the general and partial-wave plans synchronize 32
    # core groups. On smaller devices, keep short histories, unsplit batches
    # and complete Prefill waves (32 groups of eight rows).
    if pools < 2048 or 16 < rows <= 256 or rows % 256 == 0:
        return True
    return torch.npu.get_device_properties(device).cube_core_num >= 32


def supports_prefill_pki(query, rows, visible, pool_rows, *, tp_shard, ratio, budget):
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
        and _supports_pki_schedule(query.device, rows, visible // ratio)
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
        q.unsqueeze(0),
        k[:complete].reshape(1, complete, 1, width),
        weights.float().contiguous().unsqueeze(0),
        q_scale.float().contiguous().unsqueeze(0),
        k_scale[:complete].float().contiguous().reshape(1, complete, 1),
        topk,
        ratio,
        plan,
        backend="ascendc",
    )
    logger.info_once("HY4 Prefill uses FlashInfer AscendC PoolKeyIndexer and metadata.")
    return indices.reshape(rows, topk)


def supports_decode_keypool(raw, projection, ape, gamma):
    if not (
        keypool_enabled()
        and raw.shape[0] in (2, 4, 8, 16)
        and raw.shape[1:] == (4, 128)
        and raw.dtype == torch.bfloat16
        and projection.dtype == ape.dtype == gamma.dtype == torch.float32
        and is_950()
    ):
        return False
    if not torch.npu.is_current_stream_capturing():
        return True
    # Older cache-free builds only support eager execution.
    from flashinfer.runtime import GraphCapability, get_global_registry

    kernels = get_global_registry().descriptors("hy4.key_pool")
    return bool(kernels) and all(k.graph_capability == GraphCapability.CAPTURE_SAFE for k in kernels)


def supports_decode_pki(query, visible, pages, table, max_groups, ratio, budget):
    return (
        pki_enabled()
        and visible.shape[0] in (2, 4, 8)
        and visible.shape[1] in (1, 6)
        and query.shape[-2:] == (16, 128)
        and (ratio, budget) == (4, 511)
        and pages.dtype == torch.float8_e4m3fn
        and pages.shape[1] in (16, 128)
        and table.dtype == torch.int32
        and table.shape[1] <= 4096
        and max_groups <= 65536
        and is_950()
        and _supports_pki_schedule(query.device, visible.numel(), max_groups)
    )
