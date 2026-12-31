# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verification for DSpark speculative decoding."""

import os
import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu import tilelang_inputs
from vllm.v1.worker.gpu.async_utils import stream
from vllm.v1.worker.gpu.attn_utils import (
    get_attn_cg_support,
    get_query_lens_mismatch_unsupported_backend,
)
from vllm.v1.worker.gpu.input_batch import DeadRows
from vllm.v1.worker.gpu.spec_decode.draft_depth import (
    ArbiterConfig,
    ArbiterDecision,
    CopySuffixMatcher,
    DrafterRegime,
    LONG_CTX_CONCURRENT_TOKENS,
    ThinkBoundaryTracker,
    ThinkTagSpec,
    ZeroTaxDrafterArbiter,
    is_copy_suffix_enabled,
    is_zero_tax_arbiter_enabled,
    short_block,
)

logger = init_logger(__name__)
# Dead rows: verification rows past the first draft whose survival (running
# product of this step's confidences) falls below this threshold are marked
# as padding, so routed MoE skips them, and the request commits at most one
# token past its last live row. Decided on device, inside the draft combine,
# from the current drafts' confidences; the batch shape is unchanged. 0 = off.
_DEAD_ROWS_TAU = float(os.environ.get("SPARK_DS41F_DSPARK_DEAD_ROWS_TAU", "0"))


def dead_rows_enabled() -> bool:
    """Whether an adaptive verification manager marks dead verification rows."""
    return _DEAD_ROWS_TAU > 0


if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.attn_utils import AttentionCGSupportInfo
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup


# Consecutive steps that may schedule drafts yet verify none before one step
# verifies a draft per request anyway (see ``get_num_tokens``).
EXPLORE_AFTER_IDLE_STEPS = 32

# Two-slope verification row-cost knee: once a step crosses one 16-row Tensor
# Core MMA tile, additional verification rows share the already-launched expert
# and dense weight tiles at a reduced marginal cost.
HIGH_ROW_COST_KNEE = 16
HIGH_ROW_COST_SCALE = 0.55


def resolve_adaptive_cudagraph_mode(
    mode: CUDAGraphMode, *, piecewise_capture_available: bool
) -> CUDAGraphMode:
    """Select a separate decode route for variable-length verification."""
    assert mode.has_full_cudagraphs()
    if mode == CUDAGraphMode.FULL_DECODE_ONLY or not piecewise_capture_available:
        return CUDAGraphMode.FULL_DECODE_ONLY
    return CUDAGraphMode.FULL_AND_PIECEWISE


def preparation_tail_sizes(
    capture_sizes: Iterable[int], max_num_tokens: int
) -> tuple[int, ...]:
    """Exact eager token counts past the capture limit, warmed once at startup."""
    capture_sizes = tuple(capture_sizes)
    size = capture_sizes[-1] if capture_sizes else 0
    tail_sizes = set()
    if size:
        tail_sizes.add(min(size + size // 2, max_num_tokens))
        while size < max_num_tokens:
            size = min(size * 2, max_num_tokens)
            tail_sizes.add(size)
        tail_sizes -= set(capture_sizes)
    return tuple(sorted(tail_sizes))


_ONLINE_COST_DECAY = 0.97
_ONLINE_COST_MIN_RC = 0.02
_ONLINE_COST_MAX_RC = 0.50


class OnlineStepCostModel:
    """Exponentially decayed weighted least-squares fit of ``step_s = a + s * rows``
    for single-rank expert-offload shapes, where NVMe miss latency dominates marginal
    verification row cost and varies across prompts (e.g. code vs prose).

    A concurrency-scaled prior of 2 pseudo-passes at ``x_bar +/- num_reqs``
    passing through the observed mean ``(x_bar, y_bar)`` with relative slope
    ``min(prior_row_cost, 0.18)`` keeps the fit well-conditioned before 2+
    distinct row counts arrive without introducing off-center leverage or
    fixed-intercept distortion at multi-request concurrencies (c2..c16).
    """

    def __init__(
        self,
        prior_row_cost: float,
        *,
        decay: float = _ONLINE_COST_DECAY,
        prior_base_s: float = 0.10,
        min_row_cost: float = _ONLINE_COST_MIN_RC,
        max_row_cost: float = _ONLINE_COST_MAX_RC,
    ) -> None:
        self.prior_row_cost = max(min_row_cost, min(max_row_cost, float(prior_row_cost)))
        self.decay = float(decay)
        self.prior_base_s = float(prior_base_s)
        self.min_row_cost = float(min_row_cost)
        self.max_row_cost = float(max_row_cost)
        self._rc_init = min(self.prior_row_cost, 0.18)
        # Per-concurrency running sufficient statistics: [w, wx, wxx, wy, wxy].
        self._stats: dict[int, list[float]] = {}
        # Per-concurrency EWMA of marginal SSD/NVMe miss penalty per verification row.
        self._ssd_penalty: dict[int, float] = {}
        self._last_t: float | None = None
        self._last_reqs: int = 0
        self._last_rows: int = 0
        self._last_pure_decode: bool = False

    def observe(
        self,
        *,
        now_s: float,
        num_reqs: int,
        rows: int,
        pure_decode: bool,
        ssd_miss_cost_per_row: float = 0.0,
    ) -> None:
        cur_reqs = int(num_reqs)
        # Only update a concurrency bucket on steady-state uniform-concurrency
        # steps so join/leave transitions never contaminate B=1..4 slopes.
        if (
            self._last_t is not None
            and self._last_pure_decode
            and self._last_reqs > 0
            and self._last_rows > 0
            and (cur_reqs == self._last_reqs or not pure_decode)
        ):
            dt = float(now_s - self._last_t)
            if 0.005 <= dt <= 1.5:
                st = self._stats.get(self._last_reqs)
                if st is None:
                    st = [0.0, 0.0, 0.0, 0.0, 0.0]
                    self._stats[self._last_reqs] = st
                g = self.decay
                x = float(self._last_rows)
                st[0] = st[0] * g + 1.0
                st[1] = st[1] * g + x
                st[2] = st[2] * g + x * x
                st[3] = st[3] * g + dt
                st[4] = st[4] * g + x * dt
                if ssd_miss_cost_per_row >= 0.0:
                    prev_p = self._ssd_penalty.get(self._last_reqs, 0.0)
                    self._ssd_penalty[self._last_reqs] = (
                        prev_p * g + float(ssd_miss_cost_per_row) * (1.0 - g)
                    )
        self._last_t = float(now_s)
        self._last_reqs = cur_reqs
        self._last_rows = int(rows)
        self._last_pure_decode = bool(pure_decode)

    def reset_bucket(self, num_reqs: int) -> None:
        """Clear learned statistics for one concurrency tier."""
        n = max(1, int(num_reqs))
        self._stats.pop(n, None)
        self._ssd_penalty.pop(n, None)

    def row_cost(self, num_reqs: int) -> float:
        n = max(1, int(num_reqs))
        ssd_add = max(0.0, self._ssd_penalty.get(n, 0.0))
        st = self._stats.get(n)
        if st is None or st[0] < 1.0:
            return max(
                self.min_row_cost, min(self.max_row_cost, self.prior_row_cost + ssd_add)
            )
        w = st[0]
        x_bar = st[1] / w
        y_bar = st[3] / w
        s_xx = max(0.0, st[2] - w * x_bar * x_bar)
        s_xy = st[4] - w * x_bar * y_bar
        rc_init = self._rc_init
        a0 = y_bar / (1.0 + rc_init * x_bar) if y_bar > 0.0 else self.prior_base_s
        s0 = a0 * rc_init
        p_xx = 2.0 * (float(n) ** 2)
        denom = s_xx + p_xx
        if denom <= 1e-9:
            return max(
                self.min_row_cost, min(self.max_row_cost, self.prior_row_cost + ssd_add)
            )
        s = (s_xy + p_xx * s0) / denom
        a = y_bar - s * x_bar
        if a <= 0.005 or s <= 0.0:
            base = self.min_row_cost if s <= 0.0 else self.prior_row_cost
            return max(self.min_row_cost, min(self.max_row_cost, base + ssd_add))
        rc = (s / a) + ssd_add
        return max(self.min_row_cost, min(self.max_row_cost, float(rc)))


class ZeroTaxVerificationArbiter:
    """Wave 2 3-signal zero-tax verification arbiter + zero-GPU ``CopySuffix`` matcher.

    Layers cleanly on top of Wave 1's per-concurrency ``OnlineStepCostModel`` and
    ragged verification while preserving 100% TP-rank lockstep:
      1. ``<think>`` boundary gate: tightens verification tail cost inside reasoning
         blocks (instant enter/exit from shared committed tokens).
      2. Concurrency ``C >= 4`` scaling gate: smoothly raises verification selectivity
         at ``C >= 4``, ``C >= 8``, and ``C >= 2 && max_ctx >= 32K``.
      3. Per-concurrency EWMA ``tok/ms`` (+3% hysteresis, min dwell 8, 32->64->128
         exponential probe backoff) + zero-GPU ``CopySuffix`` verbatim matcher.

    Any timed EWMA scale is broadcast from rank 0 via ``sync_fn`` on ``tp_size > 1``
    (or uses deterministic non-timed gates if ``sync_fn is None`` / ``reproducible=True``),
    so every TP rank computes the exact same verification budget and dead-row cutoff.
    """

    HYSTERESIS = 1.03
    EMA_ALPHA = 0.20
    MIN_DWELL = 8
    PROBE_INIT = 32
    PROBE_MAX = 128
    PROBE_STEPS = 2
    THINK_COST_SCALE = 1.15
    CONCURRENT_C4_SCALE = 1.08
    CONCURRENT_C8_SCALE = 1.18
    EWMA_TIGHT_SCALE = 1.12

    def __init__(
        self,
        max_draft: int,
        *,
        config: ArbiterConfig | None = None,
        tp_size: int = 1,
        sync_fn: Callable[[float], float] | None = None,
        sync_interval: int = 1,
    ) -> None:
        self.cfg = config or ArbiterConfig()
        self.max_draft = max(1, int(max_draft))
        self.tp_size = max(1, int(tp_size))
        self._sync_fn = sync_fn
        self._sync_interval = max(1, int(sync_interval))
        self._sync_step: int = 0
        self._cached_synced_ewma_scale: float = 1.0
        self._think: dict[str, ThinkBoundaryTracker] = {}
        self.suffix_matcher = CopySuffixMatcher(
            min_match=self.cfg.copy_min_match,
            max_draft=min(self.cfg.copy_max_draft, self.max_draft),
            max_window=self.cfg.copy_max_window,
        )
        # Per-concurrency bucket: [ema_full_tps, ema_tight_tps, tight_active, dwell, probe_int, probe_rem, probe_sum, probe_cnt]
        self._buckets: dict[int, list[float]] = {}
        self.stats: dict[str, int] = {
            "copy_suffix_hits": 0,
            "think_steps": 0,
            "concurrent_c4_steps": 0,
            "ewma_tight_steps": 0,
            "ewma_probes": 0,
        }

    @staticmethod
    def _bucket_key(num_reqs: int) -> int:
        n = max(1, int(num_reqs))
        return n if n <= 4 else (8 if n >= 8 else 4)

    def _bucket(self, num_reqs: int) -> list[float]:
        key = self._bucket_key(num_reqs)
        b = self._buckets.get(key)
        if b is None:
            b = [0.0, 0.0, 0.0, 0.0, float(self.PROBE_INIT), 0.0, 0.0, 0.0]
            self._buckets[key] = b
        return b

    def observe_tokens(
        self, req_id: str, tokens: Iterable[int], *, prompt: bool = False
    ) -> bool:
        tok_list = [int(t) for t in tokens]
        tracker = self._think.get(req_id)
        if tracker is None:
            tracker = ThinkBoundaryTracker(self.cfg.think_tags)
            self._think[req_id] = tracker
        flipped = (
            tracker.seed_from_prompt(tok_list)
            if prompt
            else tracker.observe(tok_list)
        )
        if self.cfg.enable_copy_suffix and tok_list:
            self.suffix_matcher.append(req_id, tok_list)
        return flipped

    def is_in_think(self, req_id: str) -> bool:
        tracker = self._think.get(req_id)
        return bool(tracker is not None and tracker.in_think)

    def lookup_copy_suffix(
        self, req_ids: Iterable[str], *, max_draft: int | None = None
    ) -> dict[str, tuple[int, ...]]:
        """Zero-GPU verbatim suffix lookup per request (< 20 us host CPU, 100% TP-lockstep)."""
        if not self.cfg.enable_copy_suffix:
            return {}
        cap = self.max_draft if max_draft is None else max(1, min(int(max_draft), self.max_draft))
        hits: dict[str, tuple[int, ...]] = {}
        for rid in req_ids:
            seq = self.suffix_matcher.lookup(rid, max_draft=cap)
            if seq:
                hits[rid] = tuple(seq)
                self.stats["copy_suffix_hits"] += 1
        return hits

    def observe_step(
        self,
        *,
        num_reqs: int,
        emitted_tokens: int,
        dt_s: float,
        used_tight: bool,
        reproducible: bool = False,
    ) -> None:
        """Update per-concurrency EWMA tok/ms and hysteresis probe state."""
        if reproducible or emitted_tokens <= 0 or not (0.001 <= dt_s <= 2.0):
            return
        tps = float(emitted_tokens) / (float(dt_s) * 1000.0)
        b = self._bucket(num_reqs)
        alpha = self.EMA_ALPHA
        if b[5] > 0.0:
            # Active probe back to full depth.
            b[6] += tps
            b[7] += 1.0
            b[5] -= 1.0
            if b[5] <= 0.0:
                probe_tps = b[6] / max(1.0, b[7])
                b[0] = probe_tps if b[0] == 0.0 else b[0] + alpha * (probe_tps - b[0])
                if b[1] > 0.0 and probe_tps > b[1] * self.HYSTERESIS:
                    b[2] = 0.0
                    b[4] = float(self.PROBE_INIT)
                else:
                    b[2] = 1.0
                    b[4] = min(float(self.PROBE_MAX), b[4] * 2.0)
                b[3] = 0.0
            return

        if used_tight:
            b[1] = tps if b[1] == 0.0 else b[1] + alpha * (tps - b[1])
            b[3] += 1.0
            if b[3] >= max(float(self.MIN_DWELL), b[4]):
                b[5] = float(self.PROBE_STEPS)
                b[6] = 0.0
                b[7] = 0.0
                self.stats["ewma_probes"] += 1
        else:
            b[0] = tps if b[0] == 0.0 else b[0] + alpha * (tps - b[0])
            b[3] += 1.0
            if b[3] >= float(self.MIN_DWELL) and b[1] > 0.0 and b[1] > b[0] * self.HYSTERESIS:
                b[2] = 1.0
                b[3] = 0.0
                b[4] = float(self.PROBE_INIT)

    def effective_row_cost_scale(
        self,
        req_ids: Iterable[str],
        *,
        num_reqs: int,
        max_ctx_len: int = 0,
        reproducible: bool = False,
    ) -> float:
        """Compute lockstep row-cost multiplier from all 3 signals (1.0 = zero tax)."""
        if not self.cfg.enable_arbiter:
            return 1.0
        ids = list(req_ids)
        scale = 1.0

        # Signal 1: <think> boundary (deterministic across TP ranks).
        if ids and all(self.is_in_think(rid) for rid in ids):
            scale = max(scale, self.THINK_COST_SCALE)
            self.stats["think_steps"] += 1

        # Signal 2: Concurrency C>=4 / C>=8 / long-context C>=2 scaling (deterministic).
        if num_reqs >= self.cfg.high_concurrent_min or (
            num_reqs >= 2 and max_ctx_len >= self.cfg.long_ctx_concurrent_tokens
        ):
            scale = max(scale, self.CONCURRENT_C8_SCALE)
            self.stats["concurrent_c4_steps"] += 1
        elif num_reqs >= self.cfg.concurrent_scale_min:
            scale = max(scale, self.CONCURRENT_C4_SCALE)
            self.stats["concurrent_c4_steps"] += 1

        # Signal 3: Timed EWMA tok/ms (only when single-rank or TP-synced from rank 0).
        # Sync cadence depends ONLY on rank-identical _sync_step (never local dt_s)
        # so multi-rank TP broadcast can never diverge or deadlock.
        can_use_timed = not reproducible and (self.tp_size == 1 or self._sync_fn is not None)
        if can_use_timed:
            b = self._bucket(num_reqs)
            local_ewma_scale = 1.0
            if b[2] > 0.5 and b[5] <= 0.0:
                local_ewma_scale = self.EWMA_TIGHT_SCALE
                self.stats["ewma_tight_steps"] += 1
            if self.tp_size > 1 and self._sync_fn is not None:
                if (self._sync_step % self._sync_interval) == 0:
                    self._cached_synced_ewma_scale = float(
                        self._sync_fn(max(scale, local_ewma_scale))
                    )
                self._sync_step += 1
                scale = max(scale, self._cached_synced_ewma_scale)
            else:
                scale = max(scale, local_ewma_scale)

        return float(scale)

    def forget(self, req_id: str) -> None:
        self._think.pop(req_id, None)
        self.suffix_matcher.forget(req_id)




class AdaptiveVerificationManager:
    def __init__(
        self,
        req_states: "RequestState",
        query_start_loc: torch.Tensor,
        num_bonus_tokens: int,
        max_total_logits: int,
        row_cost: float,
        planned_confidences: bool = False,
        num_draft_steps: int | None = None,
        *,
        tp_invariant_confidence: bool = False,
        calibrated_confidence: bool | Callable[[], bool] = False,
        enable_zero_tax_arbiter: bool | None = None,
        tp_size: int = 1,
        online_row_cost_sync_fn: Callable[[float], float] | None = None,
        arbiter_sync_interval: int = 8,
    ):
        self.req_states = req_states
        self.num_speculative_steps = req_states.num_speculative_steps
        self.num_draft_steps = num_draft_steps or self.num_speculative_steps
        self.step_steps = self.num_speculative_steps
        device = req_states.device
        self._copy_stream = torch.cuda.Stream(device)

        self.num_bonus_tokens = num_bonus_tokens
        # Rejection sampling verifies logits in one contiguous chunk; the
        # chunked path indexes by scheduled (untrimmed) offsets and cannot
        # address the compacted layout, so the budget must fit one chunk.
        self._max_total_logits = max_total_logits
        # The cost of one more verification row as a fraction of a step's fixed
        # cost: a recipe constant, so the budget is a rule of the inputs, the same
        # on every build and boot, with nothing timed.
        self.row_cost = row_cost
        self.high_row_cost_knee = HIGH_ROW_COST_KNEE
        self.high_row_cost_scale = HIGH_ROW_COST_SCALE
        use_arbiter = (
            is_zero_tax_arbiter_enabled()
            if enable_zero_tax_arbiter is None
            else bool(enable_zero_tax_arbiter)
        )
        self._zero_tax_arbiter: ZeroTaxVerificationArbiter | None = (
            ZeroTaxVerificationArbiter(
                self.num_speculative_steps,
                tp_size=tp_size,
                sync_fn=online_row_cost_sync_fn,
                sync_interval=arbiter_sync_interval,
            )
            if use_arbiter
            else None
        )
        self._step_arbiter_scale: float = 1.0
        self._last_decode_ts: float | None = None
        self.tp_invariant_confidence = tp_invariant_confidence
        self.calibrated_confidence = calibrated_confidence
        self.dead_rows_tau = _DEAD_ROWS_TAU
        self._has_admitted_drafts = False
        self._dead_row_cut = torch.empty(
            req_states.max_num_reqs, dtype=torch.int32, device=device
        )
        if self.dead_rows_tau > 0:
            logger.info(
                "DSpark dead verification rows below survival %.3g", self.dead_rows_tau
            )
        self.query_start_loc = query_start_loc
        self._batch_budget: tuple[dict[str, int], dict[str, int], int] | None = None
        max_num_reqs = req_states.max_num_reqs
        # Current per-slot confidences, and with copy drafts (planned_confidences)
        # the confidences a later step's budget reads: a copy's are those of the
        # proposal after the current one, whose rows the scheduler lays out from
        # the same copy state. One buffer, so one broadcast keeps both TP-wide.
        self._confidence_buffer = torch.empty(
            (1 + planned_confidences, max_num_reqs, self.num_speculative_steps),
            dtype=torch.float32,
            device=device,
        )
        self._confidence_probs = self._confidence_buffer[0]
        self._planned_probs = self._confidence_buffer[-1]
        self._batch_draft_capacity = torch.empty(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self._num_non_draft_tokens = torch.empty_like(query_start_loc[:-1])
        self._cu_num_logits = torch.empty_like(query_start_loc)

        # Two D2H slots preserve stale inputs for budget selection.
        self._stale_confidences = [
            CpuGpuBuffer(
                max_num_reqs,
                self.num_speculative_steps,
                dtype=torch.float32,
                device=device,
            )
            for _ in range(2)
        ]
        self._copy_events = [torch.cuda.Event(blocking=True) for _ in range(2)]
        self._pending_resets: list[int] = []
        # The new requests' confidence rows, set to 1 together (apply_staged_writes).
        self._new_rows: list[int] = []
        self._stale_idx = 0
        for slot in self._stale_confidences:
            slot.np.fill(1.0)

    def add_request(self, req_idx: int) -> None:
        self._stale_confidences[self._stale_idx].np[req_idx].fill(1.0)
        self._pending_resets.append(req_idx)
        self._new_rows.append(req_idx)

    def apply_staged_writes(self) -> None:
        """Set the new requests' confidences to 1 in one launch."""
        if self._new_rows:
            rows = async_tensor_h2d(
                self._new_rows, dtype=torch.int64, device=self._confidence_probs.device
            )
            tilelang_inputs.fill_rows(rows, self._confidence_probs, 1.0)
            if self._confidence_buffer.shape[0] > 1:
                # Nothing of the slot's previous request reaches a later budget.
                tilelang_inputs.fill_rows(rows, self._planned_probs, 1.0)
            self._new_rows.clear()

    def warm_tail_shapes(
        self, run_dummy: Callable[..., object], capture_sizes: list[int]
    ) -> None:
        """Run each eager token count past the capture limit once, untimed, so its
        kernels compile before the first long prefill does."""
        max_num_tokens = self.req_states.max_num_batched_tokens
        for num_tokens in preparation_tail_sizes(capture_sizes, max_num_tokens):
            run_dummy(num_tokens=num_tokens)
            if torch.cuda.is_available():
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()

    def load_draft_budget_kernels(self) -> None:
        """Run the draft-budget selection once at its smallest and largest shapes,
        so its kernels are loaded at startup rather than on the first step that
        trims a budget."""
        device = self._confidence_probs.device
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        probs = torch.ones_like(self._confidence_probs)
        max_reqs = probs.shape[0]
        for steps in dict.fromkeys((num_draft_steps, self.num_speculative_steps)):
            step_probs = probs[:, :steps]
            for num_reqs, draft_budget in ((1, 1), (max_reqs, max_reqs * steps - 1)):
                if not 0 < draft_budget < num_reqs * steps:
                    continue
                capacities = torch.full(
                    (num_reqs,),
                    steps,
                    dtype=self._batch_draft_capacity.dtype,
                    device=device,
                )
                idx_mapping = torch.arange(num_reqs, dtype=torch.int64, device=device)
                tilelang_inputs.assign_draft_budget(
                    step_probs, idx_mapping, capacities, draft_budget, steps
                )
        torch.cuda.synchronize(device)

    def record_confidences(
        self,
        confidence_probs: torch.Tensor,
        input_batch: "InputBatch",
        planned: torch.Tensor | None = None,
    ) -> None:
        """Publish this step's raw confidences for the ranking kernel and start
        copying them to the CPU, where a later step's budget reads them; with
        copy drafts, ``planned`` holds what that budget reads instead."""
        ready_idx = self._stale_idx ^ 1
        with gpu_sync_allowed():
            self._copy_events[ready_idx].synchronize()
        if self._pending_resets:
            self._stale_confidences[ready_idx].np[self._pending_resets] = 1.0
            self._pending_resets.clear()
        # Last step's copy has landed: budgets read it, this step overwrites the
        # slot they were reading before.
        self._stale_idx, write_idx = ready_idx, self._stale_idx

        tilelang_inputs.scatter_rows(
            input_batch.idx_mapping, confidence_probs, self._confidence_probs
        )
        assert (planned is not None) == (self._confidence_buffer.shape[0] > 1)
        if planned is not None:
            tilelang_inputs.scatter_rows(
                input_batch.idx_mapping, planned, self._planned_probs
            )
        if getattr(input_batch, "has_prefill", False):
            # Requests still mid-prefill after this step have not reached the
            # end of their prompt; keep their confidences at 1 until their
            # final prefill chunk emits a real draft proposal.
            incomplete_prefill_np = (
                input_batch.num_computed_prefill_tokens_np
                + input_batch.num_scheduled_tokens
                < input_batch.prefill_len_np
            )
            if incomplete_prefill_np.any():
                mid_prefill_slots = input_batch.idx_mapping_np[
                    incomplete_prefill_np
                ].tolist()
                self._stale_confidences[self._stale_idx].np[mid_prefill_slots] = 1.0
                self._pending_resets.extend(mid_prefill_slots)
                self._new_rows.extend(mid_prefill_slots)
                self.apply_staged_writes()
        # Replicated projections may differ through unordered floating-point
        # reductions unless both the TP group's reductions and the confidence
        # head are rank-invariant. Both CPU graph selection and GPU request
        # compaction must consume one TP-wide confidence snapshot.
        tp_group = get_tp_group()
        if tp_group.world_size > 1 and not (
            getattr(self, "tp_invariant_confidence", False)
            and getattr(
                getattr(tp_group, "device_communicator", None),
                "rank_order_reduce_scatter",
                False,
            )
        ):
            tp_group.broadcast(self._confidence_buffer, src=0)
        write_slot = self._stale_confidences[write_idx]
        write_slot.gpu.copy_(self._planned_probs)

        current_stream = torch.cuda.current_stream(self.req_states.device)
        self._copy_stream.wait_stream(current_stream)
        with stream(self._copy_stream, current_stream):
            write_slot.copy_to_cpu()
            self._copy_events[write_idx].record()

    def observe_committed_tokens(
        self, req_id: str, tokens: Iterable[int], *, prompt: bool = False
    ) -> bool:
        """Feed committed prompt/output token IDs to the zero-tax arbiter & CopySuffix."""
        arb = getattr(self, "_zero_tax_arbiter", None)
        if arb is None:
            return False
        return arb.observe_tokens(req_id, tokens, prompt=prompt)

    def lookup_copy_suffix(
        self, req_ids: Iterable[str], *, max_draft: int | None = None
    ) -> dict[str, list[int]]:
        """Zero-GPU verbatim CopySuffix lookup across active requests (100% TP-lockstep)."""
        arb = getattr(self, "_zero_tax_arbiter", None)
        if arb is None:
            return {}
        return arb.lookup_copy_suffix(req_ids, max_draft=max_draft)

    def forget_request(self, req_id: str) -> None:
        """Release per-request arbiter & CopySuffix state on request completion."""
        arb = getattr(self, "_zero_tax_arbiter", None)
        if arb is not None:
            arb.forget(req_id)

    def observe_step_timing(
        self, *, num_reqs: int, emitted_tokens: int, dt_s: float, reproducible: bool = False
    ) -> None:
        """Feed measured decode throughput to Signal 3 EWMA arbiter."""
        arb = getattr(self, "_zero_tax_arbiter", None)
        if arb is not None:
            arb.observe_step(
                num_reqs=num_reqs,
                emitted_tokens=emitted_tokens,
                dt_s=dt_s,
                used_tight=float(getattr(self, "_step_arbiter_scale", 1.0)) > 1.01,
                reproducible=reproducible,
            )

    def _step_cost(self, rows: np.ndarray) -> np.ndarray:
        """Relative verification step cost with a 16-row Tensor Core MMA tile knee
        and Wave 2 TP-lockstep zero-tax arbiter scaling."""
        knee = getattr(self, "high_row_cost_knee", HIGH_ROW_COST_KNEE)
        scale = getattr(self, "high_row_cost_scale", HIGH_ROW_COST_SCALE)
        if knee > 0 and scale != 1.0:
            effective_rows = np.minimum(rows, knee) + scale * np.maximum(
                rows - knee, 0
            )
        else:
            effective_rows = rows
        arb_scale = float(getattr(self, "_step_arbiter_scale", 1.0))
        return 1.0 + (self.row_cost * arb_scale) * effective_rows

    def effective_dead_rows_tau(self) -> float:
        """Survival threshold for dead-row pruning on host and device.

        Raw ``confidence_head`` survival is inflated by ~3x at tail positions,
        which ``_DEAD_ROWS_TAU`` (0.20) was scaled to cut. Once online IRLS
        calibration fits the per-position intercepts, survival probabilities are
        already on the true acceptance scale, so the threshold matches the
        single-request marginal row-cost break-even ``2 * row_cost / (1 + 3 * row_cost)``
        instead of double-counting the tail decay.
        """
        tau = float(getattr(self, "dead_rows_tau", 0.0))
        if tau <= 0.0:
            return 0.0
        calibrated = getattr(self, "calibrated_confidence", False)
        if callable(calibrated):
            calibrated = bool(calibrated())
        if calibrated and self.row_cost > 0.0:
            return min(tau, 2.0 * self.row_cost / (1.0 + 3.0 * self.row_cost))
        return tau

    def get_num_tokens(
        self,
        num_tokens_per_req: dict[str, int],
        draft_tokens: dict[str, list[int]],
    ) -> int:
        """Token count once the draft budget is trimmed to fit.

        The budget maximises expected tokens per unit of step cost: the step's
        sampling requests plus the survival probabilities of the admitted draft
        slots (best first), over ``1 + row_cost * rows``, where ``rows`` counts
        the step's non-draft rows and admitted draft rows; within the one-chunk
        logits limit. Stashes it in ``_batch_budget`` for the compaction and
        reallocation that follow in the same step.
        """
        req_ids = list(num_tokens_per_req)
        num_reqs = len(req_ids)
        scheduled_tokens = np.fromiter(
            num_tokens_per_req.values(), dtype=np.int32, count=num_reqs
        )
        scheduled_drafts = np.fromiter(
            (len(draft_tokens.get(req_id, ())) for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_non_draft_tokens = scheduled_tokens - scheduled_drafts
        slots = np.fromiter(
            (self.req_states.req_id_to_index[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=len(req_ids),
        )
        # The scheduler's drafts, not a rank's own view of the latest proposal:
        # the budget reads only what every rank holds alike (these and the
        # confidence snapshot), so every rank lays out the same step (#852).
        eligible_drafts = scheduled_drafts
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        step_steps = (
            num_draft_steps
            if int(eligible_drafts.max(initial=0)) <= num_draft_steps
            else self.num_speculative_steps
        )
        stale_confidences = self._stale_confidences[self._stale_idx].np[
            slots, :step_steps
        ]
        survival_probability = np.cumprod(stale_confidences.astype(np.float64), axis=1)
        steps = np.arange(step_steps)
        valid = steps[None, :] < eligible_drafts[:, None]
        tau = self.effective_dead_rows_tau()
        if tau > 0:
            # Never admit draft slots on the host that the device dead-row
            # threshold will immediately mask as padding.
            valid &= survival_probability >= tau
        scores = np.sort(survival_probability[valid])[::-1]
        max_draft_budget = min(
            int(eligible_drafts.sum()),
            max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),
        )
        scores = scores[:max_draft_budget]
        num_drafts_per_req = {
            req_id: int(num_drafts)
            for req_id, num_drafts in zip(req_ids, eligible_drafts, strict=True)
        }
        num_non_draft_tokens_per_req = {
            req_id: int(num_tokens)
            for req_id, num_tokens in zip(req_ids, num_non_draft_tokens, strict=True)
        }
        num_sampling_requests = np.count_nonzero(
            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
            >= self.req_states.prefill_len.np[slots]
        )
        expected_tokens = np.concatenate(
            ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))
        )
        arb = getattr(self, "_zero_tax_arbiter", None)
        if arb is not None:
            max_ctx_len = int(
                self.req_states.num_computed_tokens_np[slots].max(initial=0)
            )
            now_s = time.monotonic()
            prev_ts = getattr(self, "_last_decode_ts", None)
            if prev_ts is not None and num_sampling_requests == num_reqs and num_reqs > 0:
                dt_s = now_s - prev_ts
                arb.observe_step(
                    num_reqs=num_reqs,
                    emitted_tokens=max(1, int(num_sampling_requests)),
                    dt_s=dt_s,
                    used_tight=float(getattr(self, "_step_arbiter_scale", 1.0)) > 1.01,
                )
            self._last_decode_ts = now_s
            self._step_arbiter_scale = arb.effective_row_cost_scale(
                req_ids,
                num_reqs=num_reqs,
                max_ctx_len=max_ctx_len,
            )
        else:
            self._step_arbiter_scale = 1.0
        rows = int(num_non_draft_tokens.sum()) + np.arange(len(scores) + 1)
        utilities = expected_tokens / self._step_cost(rows)
        draft_budget = int(np.argmax(utilities))
        # The confidences come from an estimator that learns only from admitted
        # drafts, so a long run of empty budgets would leave it without the
        # evidence to ever admit one again. Periodically verify one draft per
        # request to keep it grounded.
        idle = getattr(self, "_steps_without_drafts", 0)
        if draft_budget == 0 and max_draft_budget > 0:
            idle += 1
            if idle >= EXPLORE_AFTER_IDLE_STEPS:
                draft_budget = min(num_reqs, max_draft_budget)
                idle = 0
        else:
            idle = 0
        self._steps_without_drafts = idle
        logger.debug(
            "DSpark adaptive verification selected %d/%d draft rows for %d "
            "requests at row cost %.3g",
            draft_budget,
            int(scheduled_drafts.sum()),
            num_reqs,
            self.row_cost,
        )
        self._batch_budget = (
            num_drafts_per_req,
            num_non_draft_tokens_per_req,
            draft_budget,
        )
        return sum(num_non_draft_tokens_per_req.values()) + draft_budget

    def compact_batch(
        self,
        num_draft_tokens_per_req: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        cu_num_logits_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compact the CPU batch to the chosen draft budget.

        Returns the compacted per-request token counts and the CPU cu_num_logits_np.
        If the draft budget is 0, we can know cu_num_logits_np exactly, otherwise
        its unchanged/an-upper-bound.
        """
        batch_budget = self._batch_budget
        assert batch_budget is not None
        _, _, draft_budget = batch_budget
        num_drafts = int(num_draft_tokens_per_req.sum())
        if draft_budget == num_drafts:
            return num_scheduled_tokens, cu_num_logits_np

        num_non_draft_tokens = num_scheduled_tokens - num_draft_tokens_per_req
        if draft_budget == 0:
            # The draft budget is 0, so we can know cu_num_logits_np exactly. This helps
            # when we would exceed the sampler logit chunk size.
            num_reqs = num_scheduled_tokens.shape[0]
            cu_num_logits_np = (
                np.arange(num_reqs + 1, dtype=cu_num_logits_np.dtype)
                * self.num_bonus_tokens
            )
            return num_non_draft_tokens, cu_num_logits_np

        is_verification_request = num_draft_tokens_per_req > 0
        num_verification_reqs = int(is_verification_request.sum())
        # sort_batch_req_ids keeps verification requests at the front.
        assert np.all(is_verification_request[:num_verification_reqs])
        # for the CPU side buffer we distribute draft tokens evenly
        draft_lens_cpu = np.zeros_like(num_non_draft_tokens)
        draft_lens_cpu[:num_verification_reqs] = draft_budget // num_verification_reqs
        draft_lens_cpu[: draft_budget % num_verification_reqs] += 1
        return num_non_draft_tokens + draft_lens_cpu, cu_num_logits_np

    def dead_row_args(self, is_padding: torch.Tensor, num_reqs: int) -> DeadRows | None:
        """Arguments for the fused dead-row marking, or None when disabled.

        The confidences are the current drafts', broadcast from rank 0, so
        every rank marks the same rows.
        """
        tau = self.effective_dead_rows_tau()
        if tau <= 0 or not getattr(self, "_has_admitted_drafts", True):
            return None
        return DeadRows(
            self._confidence_probs,
            is_padding,
            self._dead_row_cut[:num_reqs],
            float(np.log(tau)),
        )

    def get_verified_draft_counts(
        self, num_reqs: int, dead_row_cut: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the device-selected live draft count for each request."""
        capacities = self._batch_draft_capacity[:num_reqs]
        if dead_row_cut is not None:
            torch.minimum(capacities, dead_row_cut[:num_reqs], out=capacities)
        return capacities

    def reallocate_drafts(
        self, req_ids: list[str], idx_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """The step's logits offsets, query starts and draft budget, and its
        expanded state indices and positions (``expand_idx_mapping``'s), all
        from the admitted drafts."""
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        num_drafts_per_req, num_non_draft_tokens_per_req, draft_budget = batch_budget
        num_reqs = idx_mapping.shape[0]
        scheduled_drafts = np.fromiter(
            (num_drafts_per_req[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_non_draft_tokens = np.fromiter(
            (num_non_draft_tokens_per_req[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_tokens = int(num_non_draft_tokens.sum()) + draft_budget

        # Rank draft slots by survival probability and admit the best prefix.
        # capacities enters holding each request's valid draft count (the kernel
        # uses it to bound eligible slots) and leaves holding the admitted count.
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        step_steps = (
            num_draft_steps
            if int(scheduled_drafts.max(initial=0)) <= num_draft_steps
            else self.num_speculative_steps
        )
        self.step_steps = step_steps
        self._has_admitted_drafts = draft_budget > 0
        capacities = self._batch_draft_capacity[:num_reqs]
        if draft_budget:
            async_tensor_h2d(scheduled_drafts, out=capacities)
            if draft_budget < int(scheduled_drafts.sum()):
                tilelang_inputs.assign_draft_budget(
                    self._confidence_probs[:, :step_steps],
                    idx_mapping,
                    capacities,
                    draft_budget,
                    step_steps,
                )

        num_non_draft_tokens_gpu = self._num_non_draft_tokens[:num_reqs]
        async_tensor_h2d(num_non_draft_tokens, out=num_non_draft_tokens_gpu)
        # Both prefix sums, query_start_loc's tail and the expanded logits rows in
        # one kernel, which zeroes capacities on a step without drafts.
        expanded_idx_mapping, expanded_local_pos = tilelang_inputs.adaptive_offsets(
            capacities,
            num_non_draft_tokens_gpu,
            self._cu_num_logits,
            self.query_start_loc,
            idx_mapping,
            num_reqs * self.num_bonus_tokens + draft_budget,
            step_steps + self.num_bonus_tokens,
            self.num_bonus_tokens,
            num_tokens,
            drafted=draft_budget > 0,
        )
        return (
            self._cu_num_logits[: num_reqs + 1],
            self.query_start_loc,
            draft_budget,
            expanded_idx_mapping,
            expanded_local_pos,
        )


def maybe_create_adaptive_verification_manager(
    *,
    enable_adaptive_verification: bool,
    attn_groups: list[list["AttentionGroup"]],
    attn_cg_support: "AttentionCGSupportInfo",
    req_states: "RequestState",
    query_start_loc: torch.Tensor,
    num_bonus_tokens: int,
    max_total_logits: int,
    vllm_config: "VllmConfig",
    adaptive_verification_row_cost: float = 0.02,
    target_layer_names: set[str] | None = None,
    additional_attn_cg_support: tuple[AttentionCGSupport, str | None] | None = None,
    planned_confidences: bool = False,
    tp_invariant_confidence: bool = False,
    calibrated_confidence: bool | Callable[[], bool] = False,
) -> AdaptiveVerificationManager | None:
    if not enable_adaptive_verification:
        return None

    # The selector rejects unsupported backends, but models that
    # hard-wire theirs (e.g. DeepSeek-V4) never go through it.
    backend = get_query_lens_mismatch_unsupported_backend(
        attn_groups,
        checked_layer_names=target_layer_names,
    )
    if backend is not None:
        raise ValueError(
            "Adaptive verification trims verification requests on device, which"
            f" the {backend} attention backend does not support. Pass "
            "enable_adaptive_verification=false in the speculative config, or "
            "use a backend that does."
        )

    target_attn_cg_support = attn_cg_support
    if target_layer_names is not None:
        target_attn_cg_support = get_attn_cg_support(
            attn_groups,
            vllm_config,
            checked_layer_names=target_layer_names,
        )
        if additional_attn_cg_support is not None:
            target_attn_cg_support = target_attn_cg_support.narrow(
                *additional_attn_cg_support
            )
    varlen_unsupported = []
    groups_to_check = (
        attn_groups
        if target_attn_cg_support.min_cg_support != AttentionCGSupport.ALWAYS
        else []
    )
    for groups in groups_to_check:
        for group in groups:
            if target_layer_names is not None and target_layer_names.isdisjoint(
                group.layer_names
            ):
                continue
            builder = group.get_metadata_builder(0)
            support = builder.get_cudagraph_support(vllm_config, group.kv_cache_spec)
            if support != AttentionCGSupport.ALWAYS and not (
                support == AttentionCGSupport.UNIFORM_BATCH
                and getattr(builder, "supports_varlen_decode_cudagraph", False)
            ):
                varlen_unsupported.append(group.backend.__name__)
    if (
        additional_attn_cg_support is not None
        and additional_attn_cg_support[0] != AttentionCGSupport.ALWAYS
    ):
        varlen_unsupported.append(str(additional_attn_cg_support[1]))
    if varlen_unsupported:
        raise ValueError(
            "Adaptive verification requires variable-length decode CUDA graphs; "
            f"unsupported target backends: {', '.join(varlen_unsupported)}. Pass "
            "enable_adaptive_verification=false in the speculative config, or "
            "use a backend that does."
        )

    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    tp_size = int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1)
    online_row_cost_sync_fn: Callable[[float], float] | None = None
    if tp_size > 1 and is_zero_tax_arbiter_enabled():
        def _broadcast_rank0_row_cost(local_rc: float) -> float:
            try:
                import torch.distributed as dist
                from vllm.distributed import get_tp_group, model_parallel_is_initialized

                if not model_parallel_is_initialized() or not dist.is_initialized():
                    return local_rc
                tp_group = get_tp_group()
                if hasattr(tp_group, "broadcast_object"):
                    return float(tp_group.broadcast_object(float(local_rc), src=0))
                cpu_group = getattr(tp_group, "cpu_group", None)
                if cpu_group is None:
                    return local_rc
                box = [float(local_rc)]
                src_rank = tp_group.ranks[0] if getattr(tp_group, "ranks", None) else 0
                dist.broadcast_object_list(box, src=src_rank, group=cpu_group)
                return float(box[0])
            except Exception:
                return local_rc

        online_row_cost_sync_fn = _broadcast_rank0_row_cost

    return AdaptiveVerificationManager(
        req_states,
        query_start_loc,
        num_bonus_tokens,
        max_total_logits=max_total_logits,
        row_cost=adaptive_verification_row_cost,
        planned_confidences=planned_confidences,
        num_draft_steps=getattr(
            getattr(vllm_config, "speculative_config", None),
            "num_speculative_tokens",
            None,
        )
        or None,
        tp_invariant_confidence=tp_invariant_confidence,
        calibrated_confidence=calibrated_confidence,
        tp_size=tp_size,
        online_row_cost_sync_fn=online_row_cost_sync_fn,
        arbiter_sync_interval=8,
    )


_TRITON_REFS = frozenset(("_assign_draft_token_budget",))


def __getattr__(name: str):
    if name in _TRITON_REFS:
        from vllm.v1.worker.gpu import _triton_refs

        return getattr(_triton_refs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
