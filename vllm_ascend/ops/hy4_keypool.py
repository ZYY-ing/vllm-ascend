
"""HY4 Prefill and Decode adapters for the A5 KeyPool and FlashInfer PKI operators."""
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


DECODE_PKI_MAX_POOLS = 65536


def pool_decode_groups(raw, projection, ape, rms_weight, eps):
    """Use complete groups reconstructed from HY4's authoritative paged cache.

    KeyPool's private state layout is different from the transferable HY4 cache.
    Pass all three optional state arguments as None and keep existing cache writes.
    """
    from vllm_ascend.device.device_config import is_950

    groups, ratio, width = raw.shape
    if not (keypool_enabled() and is_950() and raw.device.type == "npu"
            and raw.dtype == torch.bfloat16 and (ratio, width) == (4, 128)
            and projection.shape == (256, 128) and projection.dtype == torch.float32
            and ape.shape == (4, 128) and ape.dtype == torch.float32
            and rms_weight.shape == (128,) and rms_weight.dtype == torch.float32):
        return None
    from flashinfer.hy4 import key_pool

    wk, gate = projection.split(width, dim=0)
    hidden = raw.reshape(1, groups * ratio, width).float().contiguous()
    pooled = key_pool(hidden, wk.contiguous(), gate.contiguous(), ape.contiguous(),
                      state_cache=None, cache_block_table=None, start_pos=None,
                      cmp_ratio=ratio, norm_eps=eps, rotary_mode=1,
                      rms_norm_weight=rms_weight.contiguous(), backend="ascendc")
    logger.info_once("HY4 Decode uses FlashInfer FiKeyPool (complete groups, cache-free, fused RMSNorm).")
    return pooled.reshape(groups, width)


def decode_pki_context_limit(vllm_config):
    """A smaller operator limit is permitted only in the dedicated virtual D benchmark."""
    config = vllm_config.kv_transfer_config
    if config is None or not config.is_kv_consumer:
        return None
    limit = config.get_from_extra_config("hy4_pki_decode_context_limit", None)
    if limit is None:
        return None
    if (config.get_from_extra_config("local_decode_benchmark", False) is not True
            or type(limit) is not int or not 1 <= limit <= DECODE_PKI_MAX_POOLS * 4):
        raise ValueError("HY4 PKI Decode context limit requires dedicated virtual Decode and 1..262144 tokens")
    return limit


def supports_decode_pki(layer, query, visible, pages, scales, table, max_groups):
    from vllm_ascend.device.device_config import is_950

    capacity = getattr(layer, "flashinfer_pki_decode_context_limit", None)
    if capacity is not None:
        max_groups = min(max_groups, capacity // layer.indexer.ratio)
    return (pki_enabled() and is_950() and layer.use_pd_decode
            and query.device.type == "npu" and query.shape[-2:] == (16, 128)
            and layer.indexer.ratio == 4 and layer.indexer.budget == 511
            and 1 <= visible.shape[0] <= 256 and 1 <= visible.shape[1] <= 7
            and isinstance(pages, torch.Tensor) and pages.dtype == torch.float8_e4m3fn
            and pages.ndim == 4 and pages.shape[-2:] == (1, 128) and pages.is_contiguous()
            and 16 <= pages.shape[1] <= 1024 and pages.shape[1] % 16 == 0
            and isinstance(scales, torch.Tensor) and scales.dtype == torch.float32
            and scales.shape == pages.shape[:-1] and scales.is_contiguous()
            and table.dtype == torch.int32 and table.ndim == 2
            and 1 <= max_groups <= DECODE_PKI_MAX_POOLS)


def prepare_decode_pki(visible, table, page_groups, max_groups, limit, num_heads, ratio, budget):
    from flashinfer.hy import pool_key_indexer_metadata

    batch, queries = visible.shape
    if limit is not None:
        max_groups = min(max_groups, limit // ratio)
    max_groups = min(max_groups, table.shape[1] * page_groups, DECODE_PKI_MAX_POOLS)
    columns = (max_groups + page_groups - 1) // page_groups
    table = table[:, :columns].contiguous()
    # Right-align the captured Q window, retaining the position of every live slot,
    # including graphs with trailing padding. Small or entirely padded rows are
    # assigned a legal short plan and subsequently masked using the actual positions.
    offsets = torch.arange(queries - 1, -1, -1, device=visible.device)
    right = (visible + offsets).masked_fill(visible < 0, 0).amax(dim=1) + 1
    length = right.clamp_min(queries).to(torch.int32)
    # The PR78 six-row sharded kernel cannot mix empty padded requests
    # with long-context requests. Give inactive rows the longest active shape
    # and a valid dummy page; select_decode_pki masks every output of those rows.
    inactive = (visible < 0).all(dim=1)
    length = torch.where(inactive, length.amax(), length)
    table = table.masked_fill(inactive[:, None], 0)
    lengths = (length // ratio).contiguous()
    tails = (length % ratio).contiguous()
    plan = pool_key_indexer_metadata(num_heads, (budget + 1) * ratio, ratio, tails,
                                     seqused_k=lengths, max_seqlen_q=queries,
                                     max_seqlen_k=max_groups, layout_k="PA_BBND", backend="ascendc")
    return table, plan


def select_decode_pki(query, weights, pages, scales, visible, state, ratio, budget):
    from flashinfer.hy import pool_key_indexer
    from vllm_ascend.ops.triton.hy_v4_flash.encode_indexpool_fp8 import pack_c8_queries

    batch, queries = visible.shape
    heads, width = query.shape[-2:]
    table, plan = state
    encoded, query_scales = pack_c8_queries(query)
    indices, _ = pool_key_indexer(encoded.reshape(batch, queries, heads, width), pages,
                                  weights.reshape(batch, queries, heads).float().contiguous(),
                                  query_scales.reshape(batch, queries, heads), scales,
                                  (budget + 1) * ratio, ratio, plan,
                                  block_table=table, backend="ascendc")
    # PKI already returns logical token IDs, not pool IDs. Keep the original
    # padding / causal contract before passing them to paged QSFA and DFly.
    indices.masked_fill_((visible < 0)[..., None] | (indices > visible[..., None]), -1)
    logger.info_once("HY4 Decode uses FlashInfer PoolKeyIndexerMetadata and paged PoolKeyIndexer.")
    return indices
