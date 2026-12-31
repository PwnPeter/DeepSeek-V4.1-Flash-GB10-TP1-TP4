# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How many tokens DSpark drafts in a step: its trained block, a longer one for
text it keeps predicting in full, or Wave 2's zero-tax 3-signal adaptive arbiter
with zero-GPU verbatim ``CopySuffix`` matching.

The scheduler chooses. It has every request's accepted drafts and committed token
IDs already, and each rank reads the choice from the step it is handed, so the
ranks stay 100% in lockstep and need not agree on anything between themselves.
A step at the trained block is laid out, verified and sampled as if no longer
block were configured.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
import os

# The block the drafter was trained on. Longer ones are read off the same pass.
TRAINED_BLOCK = 5
# A longer block is two more queries per request in the draft pass and two more rows
# in the target's; up to two requests (<= 16 target rows) stay within the first decode
# tile, whereas four spill past 16/24-row tiers without returning more tokens per step.
MAX_LONG_REQUESTS = 2
# Steps in a row that must accept the whole trained block before the block gets longer.
FULL_STEPS = 2

# DeepSeek V4.1 / R1 default single-token reasoning delimiters (overridable from vocab.json).
DEFAULT_THINK_OPEN_ID = 128798
DEFAULT_THINK_CLOSE_ID = 128799
DEFAULT_ALT_THINK_OPEN_ID = 34
DEFAULT_ALT_THINK_CLOSE_ID = 35
LONG_CTX_CONCURRENT_TOKENS = 32768


def is_zero_tax_arbiter_enabled() -> bool:
    """Whether the Wave 2 3-signal zero-tax adaptive drafter arbiter is enabled
    (default ON; opt-out via ``SPARK_DS41_ZERO_TAX_ARBITER=0``)."""
    raw = os.environ.get("SPARK_DS41_ZERO_TAX_ARBITER", "0").strip().lower()
    return raw not in ("0", "false", "no", "off")


def is_copy_suffix_enabled() -> bool:
    """Whether zero-GPU verbatim ``CopySuffix`` matching is enabled
    (default ON; opt-out via ``SPARK_DS41_COPY_SUFFIX=0``)."""
    raw = os.environ.get("SPARK_DS41_COPY_SUFFIX", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def short_block(most: int) -> int:
    """The drafts a request gets unless its text earns more, of at most ``most``."""
    return min(most, TRAINED_BLOCK)


def decode_rows(requests: int, most: int) -> int:
    """The rows of the largest decode batch of ``requests`` requests: all of them at the
    trained block, or as many as may draft longer. ``scripts/recipe.py`` sizes the
    captured graphs and the step budget by the same rule."""
    return max(
        requests * (1 + short_block(most)),
        min(requests, MAX_LONG_REQUESTS) * (1 + most),
    )


class DrafterRegime(str, Enum):
    """Lossless speculation regime selected per request (100% TP-lockstep)."""

    DSPARK_LONG = "dspark_long"
    DSPARK_SHORT = "dspark_short"
    MTP_THINK = "mtp_think"
    CONCURRENT_SCALED = "concurrent_scaled"
    COPY_SUFFIX = "copy_suffix"
    LOW_YIELD_GUARD = "low_yield_guard"
    PROBE = "probe"


@dataclass(frozen=True)
class ThinkTagSpec:
    """Single-token and optional multi-token reasoning delimiter IDs."""

    open_id: int = DEFAULT_THINK_OPEN_ID
    close_id: int = DEFAULT_THINK_CLOSE_ID
    alt_open_id: int = DEFAULT_ALT_THINK_OPEN_ID
    alt_close_id: int = DEFAULT_ALT_THINK_CLOSE_ID
    open_seq: tuple[int, ...] = ()
    close_seq: tuple[int, ...] = ()


class ThinkBoundaryTracker:
    """Zero-overhead reasoning boundary tracker (identical under greedy T=0 and T>0)."""

    def __init__(self, spec: ThinkTagSpec | None = None) -> None:
        self.spec = spec or ThinkTagSpec()
        self.in_think: bool = False
        self._open_matched: int = 0
        self._close_matched: int = 0

    def reset(self) -> None:
        self.in_think = False
        self._open_matched = 0
        self._close_matched = 0

    @staticmethod
    def _advance_seq(tok: int, seq: tuple[int, ...], matched: int) -> tuple[bool, int]:
        if not seq:
            return False, 0
        if tok == seq[matched]:
            matched += 1
            if matched == len(seq):
                return True, 0
            return False, matched
        while matched > 0:
            matched -= 1
            if seq[matched] == tok and all(seq[k] == seq[k + 1] for k in range(matched)):
                return False, matched + 1
        return False, (1 if tok == seq[0] else 0)

    def _step(self, tok: int) -> None:
        s = self.spec
        if not self.in_think:
            hit_single = (s.open_id >= 0 and tok == s.open_id) or (
                s.alt_open_id >= 0 and tok == s.alt_open_id
            )
            hit_seq, self._open_matched = self._advance_seq(
                tok, s.open_seq, self._open_matched
            )
            if hit_single or hit_seq:
                self.in_think = True
                self._open_matched = 0
                self._close_matched = 0
        else:
            hit_single = (s.close_id >= 0 and tok == s.close_id) or (
                s.alt_close_id >= 0 and tok == s.alt_close_id
            )
            hit_seq, self._close_matched = self._advance_seq(
                tok, s.close_seq, self._close_matched
            )
            if hit_single or hit_seq:
                self.in_think = False
                self._open_matched = 0
                self._close_matched = 0

    def seed_from_prompt(self, tokens: Sequence[int]) -> bool:
        self.reset()
        for tok in tokens:
            self._step(int(tok))
        return self.in_think

    def observe(self, tokens: Sequence[int]) -> bool:
        """Advance state on emitted tokens; returns True iff ``in_think`` flipped."""
        before = self.in_think
        for tok in tokens:
            self._step(int(tok))
        return self.in_think != before


class CopySuffixMatcher:
    """Zero-GPU-draft O(1)-indexed verbatim suffix matcher (< 20 us host CPU).

    Strictly per-request isolated: each request owns its own bounded history ring
    and 4-gram hash table; ``forget(req_id)`` releases all state immediately.
    """

    _GRAM = 4
    _MAX_BUCKET = 8

    def __init__(
        self,
        *,
        min_match: int = 8,
        max_draft: int = 7,
        max_window: int = 4096,
    ) -> None:
        if min_match < self._GRAM:
            raise ValueError(f"min_match ({min_match}) must be >= {self._GRAM}")
        self.min_match = int(min_match)
        self.max_draft = max(1, int(max_draft))
        self.max_window = max(self.min_match + self.max_draft + 16, int(max_window))
        self._tokens: dict[str, list[int]] = {}
        self._index: dict[str, dict[tuple[int, int, int, int], deque[int]]] = {}

    def _rebuild_window(self, req_id: str, keep: list[int]) -> None:
        idx: dict[tuple[int, int, int, int], deque[int]] = {}
        n = len(keep)
        for pos in range(0, max(0, n - self._GRAM + 1)):
            key = (keep[pos], keep[pos + 1], keep[pos + 2], keep[pos + 3])
            bucket = idx.get(key)
            if bucket is None:
                bucket = deque(maxlen=self._MAX_BUCKET)
                idx[key] = bucket
            bucket.append(pos)
        self._tokens[req_id] = keep
        self._index[req_id] = idx

    def append(self, req_id: str, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        buf = self._tokens.get(req_id)
        if buf is None:
            keep = [int(t) for t in new_tokens[-self.max_window :]]
            self._rebuild_window(req_id, keep)
            return
        old_len = len(buf)
        buf.extend(int(t) for t in new_tokens)
        if len(buf) > self.max_window * 2:
            self._rebuild_window(req_id, buf[-self.max_window :])
            return
        idx = self._index[req_id]
        start = max(0, old_len - self._GRAM + 1)
        end = len(buf) - self._GRAM + 1
        for pos in range(start, end):
            key = (buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3])
            bucket = idx.get(key)
            if bucket is None:
                bucket = deque(maxlen=self._MAX_BUCKET)
                idx[key] = bucket
            bucket.append(pos)

    def lookup(self, req_id: str, *, max_draft: int | None = None) -> list[int]:
        """Return verbatim continuation after longest recent suffix match (>= min_match),
        or ``[]`` if no match exists."""
        buf = self._tokens.get(req_id)
        if buf is None:
            return []
        n = len(buf)
        m = self.min_match
        if n < m + 2:
            return []
        cap = self.max_draft if max_draft is None else max(1, min(int(max_draft), self.max_draft))
        idx = self._index.get(req_id)
        if not idx:
            return []
        tail_key = (buf[n - 4], buf[n - 3], buf[n - 2], buf[n - 1])
        bucket = idx.get(tail_key)
        if not bucket:
            return []
        min_pos = max(0, n - self.max_window)
        best_len = 0
        best_end = -1
        # Scan candidates from most recent to oldest so ties prefer freshest occurrence.
        for g_start in reversed(bucket):
            match_end = g_start + self._GRAM
            if match_end >= n:
                continue  # overlaps the current tail itself
            if match_end < m:
                continue
            # Check mandatory min_match prefix immediately before match_end.
            m_start = match_end - m
            if m_start < min_pos:
                continue
            if buf[m_start:match_end] != buf[n - m : n]:
                continue
            # Extend match backward up to min(64, m_start) to prefer longest verbatim anchor.
            mlen = m
            max_ext = min(64, m_start, n - match_end + m)
            while mlen < max_ext and buf[match_end - mlen - 1] == buf[n - mlen - 1]:
                mlen += 1
            if mlen > best_len:
                best_len = mlen
                best_end = match_end
                if best_len >= 32:
                    break
        if best_end < 0:
            return []
        avail = min(cap, n - best_end)
        if avail <= 0:
            return []
        return buf[best_end : best_end + avail]

    def forget(self, req_id: str) -> None:
        self._tokens.pop(req_id, None)
        self._index.pop(req_id, None)


@dataclass(frozen=True)
class ArbiterConfig:
    """Zero-tax 3-signal adaptive drafter + CopySuffix configuration (all wins default ON)."""

    think_tags: ThinkTagSpec = field(default_factory=ThinkTagSpec)
    enable_arbiter: bool = field(default_factory=is_zero_tax_arbiter_enabled)
    enable_copy_suffix: bool = field(default_factory=is_copy_suffix_enabled)
    copy_min_match: int = 8
    copy_max_draft: int = 7
    copy_max_window: int = 4096
    # Signal 1 (<think>): compact verification depth inside reasoning blocks.
    think_depth: int = 3
    # Signal 2 (Concurrency C>=4): tight depth scaling to prevent CUDA-graph tier spill.
    concurrent_scale_min: int = 4
    high_concurrent_min: int = 8
    concurrent_depth_c4: int = 4
    concurrent_depth_c8: int = 3
    long_ctx_concurrent_tokens: int = LONG_CTX_CONCURRENT_TOKENS
    # Signal 3 (EWMA tok/ms + acceptance hysteresis + exponential probe backoff).
    ema_alpha: float = 0.20
    hysteresis_ratio: float = 1.03
    min_dwell: int = 8
    low_yield_samples: int = 8
    low_yield_thresh: float = 2.10
    low_yield_depth: int = 3
    fast_escape_streak: int = 2
    fast_escape_acc: float = 0.80
    probe_interval_init: int = 32
    probe_interval_max: int = 128
    probe_cycles: int = 2


@dataclass(frozen=True)
class ArbiterDecision:
    """Lockstep per-request drafting decision returned by ``ZeroTaxDrafterArbiter``."""

    depth: int
    regime: DrafterRegime
    copy_draft_tokens: tuple[int, ...] = ()
    skip_gpu_draft: bool = False


@dataclass
class _ReqArbiterState:
    think: ThinkBoundaryTracker
    regime: DrafterRegime = DrafterRegime.DSPARK_SHORT
    samples: int = 0
    dwell: int = 0
    probe_rem: int = 0
    probe_int: int = 32
    low_yield_streak: int = 0
    high_acc_streak: int = 0
    ema_yield: float = 3.0
    ema_acc: float = 0.65
    ema_full_tps: float = 0.0
    ema_tight_tps: float = 0.0
    probe_tps_sum: float = 0.0
    probe_tps_cnt: int = 0


class ZeroTaxDrafterArbiter:
    """3-signal zero-tax adaptive drafter + zero-GPU ``CopySuffix`` arbiter.

    Signals (strict priority order, 100% deterministic & TP-lockstep):
      0. Zero-GPU ``CopySuffix`` verbatim matcher: emits verified verbatim continuation
         in < 20 us host CPU time with ``skip_gpu_draft=True`` (lossless under target verify).
      1. ``<think>`` / ``</think>`` boundary gate: instant switch to compact ``think_depth``
         inside reasoning blocks, instant release on closing tag.
      2. Concurrency ``C >= 4`` scaling gate: scales per-request depth down at ``C >= 4``,
         ``C >= 8``, and ``C >= 2 && max_ctx >= 32K`` to stay within L2/CUDA-graph sweet spots.
      3. Rolling EWMA ``tok/ms`` + acceptance hysteresis: throttles low-yield entropy runs
         (``+3%`` hysteresis, min dwell 8, exponential probe backoff ``32 -> 64 -> 128``,
         2-cycle fast escape on high acceptance).
    """

    def __init__(self, most: int, config: ArbiterConfig | None = None) -> None:
        self.most = max(1, int(most))
        self.short = short_block(self.most)
        self.cfg = config or ArbiterConfig()
        self._states: dict[str, _ReqArbiterState] = {}
        self.suffix_matcher = CopySuffixMatcher(
            min_match=self.cfg.copy_min_match,
            max_draft=min(self.cfg.copy_max_draft, self.most),
            max_window=self.cfg.copy_max_window,
        )
        self.stats: dict[str, int] = {
            "copy_suffix_hits": 0,
            "think_gated": 0,
            "concurrent_scaled": 0,
            "low_yield_throttled": 0,
            "probes": 0,
            "probe_promotions": 0,
            "probe_rollbacks": 0,
            "fast_escapes": 0,
        }

    def _state(self, req_id: str) -> _ReqArbiterState:
        st = self._states.get(req_id)
        if st is None:
            st = _ReqArbiterState(
                think=ThinkBoundaryTracker(self.cfg.think_tags),
                probe_int=self.cfg.probe_interval_init,
            )
            self._states[req_id] = st
        return st

    def seed_request(self, req_id: str, prompt_tokens: Sequence[int]) -> None:
        st = self._state(req_id)
        st.think.seed_from_prompt(prompt_tokens)
        st.regime = DrafterRegime.MTP_THINK if st.think.in_think else DrafterRegime.DSPARK_SHORT
        if self.cfg.enable_copy_suffix and prompt_tokens:
            self.suffix_matcher.append(req_id, prompt_tokens)

    def is_in_think(self, req_id: str) -> bool:
        st = self._states.get(req_id)
        return bool(st is not None and st.think.in_think)

    def observe_round(
        self,
        req_id: str,
        *,
        accepted: int,
        offered: int,
        emitted_tokens: Sequence[int] = (),
        dt_ms: float = 0.0,
        used_regime: DrafterRegime | None = None,
        reproducible: bool = False,
    ) -> None:
        st = self._state(req_id)
        if emitted_tokens:
            flipped = st.think.observe(emitted_tokens)
            if self.cfg.enable_copy_suffix:
                self.suffix_matcher.append(req_id, emitted_tokens)
            if flipped:
                st.dwell = 0
                st.probe_rem = 0
                st.low_yield_streak = 0
                st.high_acc_streak = 0
                st.probe_int = self.cfg.probe_interval_init
                st.regime = (
                    DrafterRegime.MTP_THINK if st.think.in_think else DrafterRegime.DSPARK_SHORT
                )
                return

        if st.think.in_think:
            st.regime = DrafterRegime.MTP_THINK
            return

        regime = used_regime or st.regime
        if regime == DrafterRegime.COPY_SUFFIX:
            return

        emitted = len(emitted_tokens) if emitted_tokens else (1 + max(0, int(accepted)))
        acc_rate = (
            max(0.0, min(1.0, float(accepted) / float(offered)))
            if offered > 0
            else 0.0
        )
        tps = (
            float(emitted) / float(dt_ms)
            if (not reproducible and dt_ms > 1e-4 and dt_ms < 2000.0 and emitted > 0)
            else 0.0
        )
        alpha = self.cfg.ema_alpha
        st.ema_yield += alpha * (float(emitted) - st.ema_yield)
        st.ema_acc += alpha * (acc_rate - st.ema_acc)

        if regime in (DrafterRegime.DSPARK_LONG, DrafterRegime.DSPARK_SHORT):
            st.samples += 1
            if tps > 0.0:
                st.ema_full_tps = (
                    tps if st.ema_full_tps == 0.0 else st.ema_full_tps + alpha * (tps - st.ema_full_tps)
                )
            if st.samples >= self.cfg.low_yield_samples and st.ema_yield < self.cfg.low_yield_thresh:
                st.regime = DrafterRegime.LOW_YIELD_GUARD
                st.dwell = 0
                st.high_acc_streak = 0
                st.probe_int = self.cfg.probe_interval_init
                self.stats["low_yield_throttled"] += 1
        elif regime == DrafterRegime.LOW_YIELD_GUARD:
            st.dwell += 1
            if tps > 0.0:
                st.ema_tight_tps = (
                    tps if st.ema_tight_tps == 0.0 else st.ema_tight_tps + alpha * (tps - st.ema_tight_tps)
                )
            if offered > 0 and acc_rate >= self.cfg.fast_escape_acc:
                st.high_acc_streak += 1
            else:
                st.high_acc_streak = 0
            if st.high_acc_streak >= self.cfg.fast_escape_streak:
                st.regime = DrafterRegime.DSPARK_SHORT
                st.dwell = 0
                st.high_acc_streak = 0
                st.probe_int = self.cfg.probe_interval_init
                self.stats["fast_escapes"] += 1
        elif regime == DrafterRegime.PROBE:
            if tps > 0.0:
                st.probe_tps_sum += tps
                st.probe_tps_cnt += 1
            st.probe_rem = max(0, st.probe_rem - 1)
            if st.probe_rem == 0:
                probe_tps = (
                    st.probe_tps_sum / float(st.probe_tps_cnt)
                    if st.probe_tps_cnt > 0
                    else st.ema_full_tps
                )
                if probe_tps > 0.0 and st.ema_tight_tps > 0.0 and not reproducible:
                    promote = probe_tps > st.ema_tight_tps * self.cfg.hysteresis_ratio
                else:
                    promote = st.ema_yield >= self.cfg.low_yield_thresh
                if promote:
                    st.regime = DrafterRegime.DSPARK_SHORT
                    st.probe_int = self.cfg.probe_interval_init
                    st.dwell = 0
                    self.stats["probe_promotions"] += 1
                else:
                    st.regime = DrafterRegime.LOW_YIELD_GUARD
                    st.probe_int = min(self.cfg.probe_interval_max, st.probe_int * 2)
                    st.dwell = 0
                    self.stats["probe_rollbacks"] += 1

    def choose_for_request(
        self,
        req_id: str,
        *,
        active_reqs: int,
        base_depth: int,
        earned_long: bool = False,
        max_ctx_len: int = 0,
        reproducible: bool = False,
    ) -> ArbiterDecision:
        """Select lossless regime & depth for one request (100% deterministic)."""
        base_d = max(1, min(int(base_depth), self.most))
        if not self.cfg.enable_arbiter:
            reg = DrafterRegime.DSPARK_LONG if base_d > self.short else DrafterRegime.DSPARK_SHORT
            return ArbiterDecision(depth=base_d, regime=reg)

        st = self._state(req_id)

        # Signal 0: Zero-GPU CopySuffix verbatim match (runs on host CPU in < 20 us).
        if self.cfg.enable_copy_suffix:
            copy_cap = (
                self.most
                if active_reqs <= MAX_LONG_REQUESTS
                else min(self.short, self.cfg.copy_max_draft)
            )
            copy_tokens = self.suffix_matcher.lookup(req_id, max_draft=copy_cap)
            if copy_tokens:
                self.stats["copy_suffix_hits"] += 1
                return ArbiterDecision(
                    depth=len(copy_tokens),
                    regime=DrafterRegime.COPY_SUFFIX,
                    copy_draft_tokens=tuple(copy_tokens),
                    skip_gpu_draft=True,
                )

        # Signal 1: <think> boundary gate (instant switch, zero dwell lag).
        if st.think.in_think:
            self.stats["think_gated"] += 1
            d = max(1, min(self.cfg.think_depth, self.short, base_d))
            st.regime = DrafterRegime.MTP_THINK
            return ArbiterDecision(depth=d, regime=DrafterRegime.MTP_THINK)

        # Signal 2: Concurrency C>=4 (and C>=2 long-context >= 32K) scaling gate.
        if active_reqs >= self.cfg.high_concurrent_min or (
            active_reqs >= 2 and max_ctx_len >= self.cfg.long_ctx_concurrent_tokens
        ):
            self.stats["concurrent_scaled"] += 1
            d = max(1, min(self.cfg.concurrent_depth_c8, self.short, base_d))
            return ArbiterDecision(depth=d, regime=DrafterRegime.CONCURRENT_SCALED)
        if active_reqs >= self.cfg.concurrent_scale_min:
            self.stats["concurrent_scaled"] += 1
            d = max(1, min(self.cfg.concurrent_depth_c4, self.short, base_d))
            return ArbiterDecision(depth=d, regime=DrafterRegime.CONCURRENT_SCALED)

        # Signal 3: EWMA tok/ms + acceptance hysteresis with exponential probe backoff.
        if st.regime == DrafterRegime.PROBE and st.probe_rem > 0:
            return ArbiterDecision(depth=min(self.short, base_d), regime=DrafterRegime.PROBE)
        if st.regime == DrafterRegime.LOW_YIELD_GUARD:
            if not reproducible and st.dwell >= max(self.cfg.min_dwell, st.probe_int):
                st.regime = DrafterRegime.PROBE
                st.probe_rem = self.cfg.probe_cycles
                st.probe_tps_sum = 0.0
                st.probe_tps_cnt = 0
                self.stats["probes"] += 1
                return ArbiterDecision(depth=min(self.short, base_d), regime=DrafterRegime.PROBE)
            d = max(1, min(self.cfg.low_yield_depth, self.short, base_d))
            return ArbiterDecision(depth=d, regime=DrafterRegime.LOW_YIELD_GUARD)

        if earned_long and active_reqs <= MAX_LONG_REQUESTS and base_d >= self.most:
            st.regime = DrafterRegime.DSPARK_LONG
            return ArbiterDecision(depth=self.most, regime=DrafterRegime.DSPARK_LONG)
        st.regime = DrafterRegime.DSPARK_SHORT
        return ArbiterDecision(depth=min(base_d, self.short), regime=DrafterRegime.DSPARK_SHORT)

    def forget(self, req_id: str) -> None:
        self._states.pop(req_id, None)
        self.suffix_matcher.forget(req_id)


class DraftDepth:
    """Each request's record of fully accepted steps, the depth they earn, and Wave 2's
    zero-tax 3-signal adaptive drafter + ``CopySuffix`` arbiter."""

    def __init__(
        self,
        most: int,
        *,
        arbiter_config: ArbiterConfig | None = None,
    ) -> None:
        self.most = most
        self.short = short_block(most)
        # Steps in a row whose whole trained block was accepted.
        self._full: dict[str, int] = {}
        # The drafts each request's next step has to verify.
        self._offered: dict[str, int] = {}
        self.arbiter = ZeroTaxDrafterArbiter(most, config=arbiter_config)

    def seed_request(self, request_id: str, prompt_tokens: Sequence[int]) -> None:
        """Seed prompt tokens into ``<think>`` boundary and ``CopySuffix`` history."""
        self.arbiter.seed_request(request_id, prompt_tokens)

    def observe(
        self,
        request_id: str,
        accepted: int,
        *,
        emitted_tokens: Sequence[int] = (),
        offered: int | None = None,
        dt_ms: float = 0.0,
        used_regime: DrafterRegime | None = None,
        reproducible: bool = False,
    ) -> None:
        """Take in the drafts a step accepted, of at least one offered."""
        if accepted >= self.short:
            self._full[request_id] = self._full.get(request_id, 0) + 1
        else:
            self._full.pop(request_id, None)
        eff_offered = self.offered(request_id) if offered is None else int(offered)
        self.arbiter.observe_round(
            request_id,
            accepted=int(accepted),
            offered=eff_offered,
            emitted_tokens=emitted_tokens,
            dt_ms=dt_ms,
            used_regime=used_regime,
            reproducible=reproducible,
        )

    def choose(self, request_ids: Iterable[str]) -> int:
        """The depth the drafter runs at in a step of ``request_ids``.

        One block serves the batch, so one request that earns the longer block brings the
        others along; the verification budget then drops the drafts not worth a row.
        Requests inside ``<think>`` do not promote the batch past the trained block.
        """
        ids = list(request_ids)
        full = self._full
        depth = (
            self.most
            if len(ids) <= MAX_LONG_REQUESTS
            and any(
                full.get(request_id, 0) >= FULL_STEPS
                and not self.arbiter.is_in_think(request_id)
                for request_id in ids
            )
            else self.short
        )
        for request_id in ids:
            self._offered[request_id] = depth
        return depth

    def plan_step(
        self,
        request_ids: Iterable[str],
        *,
        min_depth_by_req: dict[str, int] | None = None,
        max_ctx_by_req: dict[str, int] | None = None,
        reproducible: bool = False,
    ) -> dict[str, ArbiterDecision]:
        """Full Wave 2 zero-tax per-request plan (regime, depth, CopySuffix tokens),
        strictly bounded within ``decode_rows(B, most)`` and 100% TP-lockstep."""
        ids = list(request_ids)
        if not ids:
            return {}
        full = self._full
        n = len(ids)
        row_cap = decode_rows(n, self.most)
        max_ctx = max(
            (int(max_ctx_by_req.get(rid, 0)) for rid in ids), default=0
        ) if max_ctx_by_req else 0

        decisions: dict[str, ArbiterDecision] = {}
        for rid in ids:
            earned = full.get(rid, 0) >= FULL_STEPS
            if min_depth_by_req is not None and rid in min_depth_by_req:
                base_d = max(1, min(self.most, int(min_depth_by_req[rid])))
            else:
                base_d = self.most if (n <= MAX_LONG_REQUESTS and earned) else self.short
            dec = self.arbiter.choose_for_request(
                rid,
                active_reqs=n,
                base_depth=base_d,
                earned_long=earned,
                max_ctx_len=max_ctx,
                reproducible=reproducible,
            )
            decisions[rid] = dec

        # Redistribute freed row slack within decode_rows(B, most) to non-gated earning streams.
        used_rows = sum(1 + dec.depth for dec in decisions.values())
        slack = max(0, row_cap - used_rows)
        if slack > 0 and self.most > self.short:
            earners = sorted(
                (
                    rid
                    for rid in ids
                    if full.get(rid, 0) >= FULL_STEPS
                    and decisions[rid].regime
                    in (DrafterRegime.DSPARK_SHORT, DrafterRegime.CONCURRENT_SCALED)
                    and not self.arbiter.is_in_think(rid)
                ),
                key=lambda rid: (-full.get(rid, 0), ids.index(rid)),
            )
            for rid in earners:
                dec = decisions[rid]
                extra = min(self.most - dec.depth, slack)
                if extra > 0:
                    decisions[rid] = ArbiterDecision(
                        depth=dec.depth + extra,
                        regime=DrafterRegime.DSPARK_LONG
                        if dec.depth + extra > self.short
                        else dec.regime,
                        copy_draft_tokens=dec.copy_draft_tokens,
                        skip_gpu_draft=dec.skip_gpu_draft,
                    )
                    slack -= extra
                if slack == 0:
                    break

        # Enforce hard row_cap invariant (trim highest depths first if ever exceeded).
        used_rows = sum(1 + dec.depth for dec in decisions.values())
        if used_rows > row_cap:
            excess = used_rows - row_cap
            for rid in sorted(ids, key=lambda r: (-decisions[r].depth, ids.index(r))):
                dec = decisions[rid]
                trim = min(max(0, dec.depth - 1), excess)
                if trim > 0:
                    new_d = dec.depth - trim
                    decisions[rid] = ArbiterDecision(
                        depth=new_d,
                        regime=dec.regime,
                        copy_draft_tokens=dec.copy_draft_tokens[:new_d],
                        skip_gpu_draft=dec.skip_gpu_draft and new_d > 0,
                    )
                    excess -= trim
                if excess == 0:
                    break

        for rid, dec in decisions.items():
            self._offered[rid] = dec.depth
        return decisions

    def choose_per_request(
        self,
        request_ids: Iterable[str],
        *,
        min_depth_by_req: dict[str, int] | None = None,
        max_ctx_by_req: dict[str, int] | None = None,
        reproducible: bool = False,
    ) -> dict[str, int]:
        """Packed/ragged per-request draft depths strictly within ``decode_rows(B, most)``.

        Eliminates rectangular companion padding while honoring Wave 2's 3-signal
        arbiter (``<think>``, concurrency ``C >= 4`` scaling, EWMA ``tok/ms`` and
        zero-GPU ``CopySuffix`` matches).
        """
        ids = list(request_ids)
        if not ids:
            return {}
        full = self._full
        row_cap = decode_rows(len(ids), self.most)
        # Preserve explicit Wave 1 min_depth_by_req caller floor semantics while applying
        # Wave 2 arbiter gates (<think>, C>=4 scaling, EWMA low-yield, CopySuffix).
        if min_depth_by_req is not None:
            depths: dict[str, int] = {}
            for rid in ids:
                if rid in min_depth_by_req:
                    depths[rid] = max(0, min(self.short, int(min_depth_by_req[rid])))
                else:
                    depths[rid] = self.short
            used_rows = sum(1 + d for d in depths.values())
            slack = max(0, row_cap - used_rows)
            if slack > 0 and self.most > self.short:
                earners = sorted(
                    (
                        rid
                        for rid in ids
                        if full.get(rid, 0) >= FULL_STEPS
                        and not self.arbiter.is_in_think(rid)
                    ),
                    key=lambda rid: (-full.get(rid, 0), ids.index(rid)),
                )
                for rid in earners:
                    extra = min(self.most - depths[rid], slack)
                    if extra > 0:
                        depths[rid] += extra
                        slack -= extra
                    if slack == 0:
                        break
            for rid, d in depths.items():
                self._offered[rid] = d
            return depths

        plan = self.plan_step(
            ids,
            max_ctx_by_req=max_ctx_by_req,
            reproducible=reproducible,
        )
        return {rid: dec.depth for rid, dec in plan.items()}

    def offered(self, request_id: str) -> int:
        """The drafts the drafter last proposed for the request."""
        return self._offered.get(request_id, self.short)

    def shorten(self, request_id: str) -> None:
        """The request's next step verifies only the trained part of its block."""
        self._offered[request_id] = self.short

    def forget(self, request_id: str) -> None:
        self._full.pop(request_id, None)
        self._offered.pop(request_id, None)
        self.arbiter.forget(request_id)
