"""
SongRyeon R20 — Core-Inherited Metainfo Ledger & Lineage Store (`core_ledger.py`)
=================================================================================
Strictly enforces `SCHEMA_METAINFO_POLICY_v0.md`, `Night_Government_Graph_Memory_Philosophy`,
and `Source_Lineage_And_Summary_First_Surface_Philosophy` from `SongRyeon_Core`:

  1. Three Information Classes (`info_class`):
       - `absolute`: System-checkable reference records written ONLY by code
         (`data_id`, `trace_id`, `observed_at`, `content_sha256`, `copied_from`,
          exact unmodified copied raw text, counts, matrix hashes, operational statuses,
          computed prediction error & survival tone scalars).
       - `relative`: Semantic interpretation/summary grounded 1-to-1 (`source_mode="direct_field"`)
         in ONE identifiable absolute record (`len(source_data_ids) == 1`).
       - `mixed`: Semantic synthesis across MULTIPLE absolute records or summaries
         (`source_mode="source_bundle"`, tracking `summary_depth` and cumulative `source_leaf_count`).

  2. Code No-Paraphrase Rule:
       - Code NEVER writes semantic prose pretending to be interpretation.
       - When code copies user/document/LLM text, it records `copied_from`, `selection_by="CODE"`,
         `selection_method`, and `truncated=False` (never cutting raw leaves mid-sentence).
       - When code emits operational statuses, it uses explicit controlled prefixes
         (`CODE:OPERATION_CHECK`, `CODE:POLICY_STUB`, `LLM_SEMANTIC=ran|not_run`).

  3. Raw Lineage vs Summary-First Surface & Non-Destructive Invalidation:
       - `RawLeafNode` (`summary_depth = 0`, `info_class = "absolute"`): Immutable, append-only
         under `CoreEgo -> TimeAxis -> TimeBundle`.
       - `SummaryGraphNode` (`SUMMARY_OF` edges, `info_class in {"relative", "mixed"}`): Separate node,
         never mutating `RawLeafNode` attributes.
       - Dynamic Source Lineage (`source_key` -> version chain): When a new `RawLeafNode` supersedes
         an earlier version (`content_sha256` changed), old leaves and old derived summaries are
         NEVER deleted; derived summaries transition to:
           `validity_status = "invalidated_by_source_change"`
           `invalidated_by_data_id = new_leaf.data_id`
         so historical reasoning remains 100% auditable while Node 4 blocks stale summaries from
         being used as current factual basis.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

VALID_INFO_CLASSES = {"absolute", "relative", "mixed"}
VALID_VALIDITY = {"active", "superseded_raw", "invalidated_by_source_change"}


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@dataclass
class TraceEvent:
    trace_id: str
    turn_id: int
    node_id: str
    generated_by: str          # e.g. "CODE:TRACE_STORE", "LLM:qwen3.8", "CODE:POLICY_STUB"
    info_class: str            # always "absolute" for trace metadata itself
    status_label: str          # controlled operational label
    semantic_judgement_status: str  # "ran" | "not_run"
    observed_at: float
    input_data_ids: list[str] = field(default_factory=list)
    output_data_ids: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


@dataclass
class RawLeafNode:
    """Depth-0 immutable absolute observation record (`TimeAxis -> TimeBundle -> RawLeaf`)."""
    data_id: str
    turn_id: int
    time_bundle_id: str
    source_kind: str           # "user_utterance" | "explicit_slot_source" | "document_raw"
    source_key: str            # logical lineage key (e.g. topic/slot key or "turn_0001_utterance")
    version_num: int
    observed_at: float
    content_sha256: str
    raw_text: str              # exact copied text (ZERO paraphrase, ZERO mid-leaf truncation)
    copied_from: str           # e.g. "turn_input.user_raw_text"
    selection_by: str = "CODE"
    selection_method: str = "exact_full_leaf"
    truncated: bool = False
    generated_by: str = "CODE:RAW_LEAF_RECORDER"
    info_class: str = "absolute"
    semantic_judgement_status: str = "not_run"
    summary_depth: int = 0
    validity_status: str = "active"
    superseded_by_data_id: Optional[str] = None


@dataclass
class SummaryGraphNode:
    """Separate derived semantic node (`SUMMARY_OF -> RawLeafNode / SummaryGraphNode`)."""
    data_id: str
    turn_id: int
    time_bundle_id: str
    topic_hint: str
    claim_text: str
    generated_by: str          # e.g. "LLM:qwen3.8-flash-next"
    info_class: str            # "relative" (1 source) or "mixed" (2+ sources or summary-of-summary)
    source_mode: str           # "direct_field" | "source_bundle"
    semantic_judgement_status: str  # "ran"
    source_data_ids: list[str]
    source_trace_ids: list[str]
    source_version_hashes: dict[str, str]  # {raw_leaf_data_id: content_sha256}
    summary_depth: int         # 1 for direct raw-leaf summary, max(child_depths)+1 for higher
    source_leaf_count: int     # cumulative count of underlying depth-0 raw leaves
    source_summary_count: int
    created_at: float
    truncated: bool = False
    topic_assignment_info_class: str = "absolute"
    validity_status: str = "active"
    invalidated_at: Optional[float] = None
    invalidated_by_data_id: Optional[str] = None
    invalidated_reason_code: Optional[str] = None


@dataclass
class NodeMovement:
    step_index: int
    node_id: str
    trace_id: str
    generated_by: str
    info_class: str
    semantic_judgement_status: str
    status_label: str
    in_data_ids: list[str]
    out_data_ids: list[str]


@dataclass
class TurnStateCapsule:
    turn_id: int
    time_bundle_id: str
    started_at: float
    user_raw_leaf_id: str
    movements: list[NodeMovement] = field(default_factory=list)
    answer_basis_mode: str = "not_set"
    w_triage_route: Optional[str] = None
    gatekeeper_status: str = "not_run"     # "passed" | "needs_revision_remanded" | "blocked_safe_failure"
    remand_count: int = 0
    vessel_hash_before: str = ""
    vessel_hash_after: str = ""
    vedana_tone: float = 0.0
    prediction_error: float = 0.0


class CoreLineageStore:
    """Code-owned absolute provenance, raw lineage, summary-first surface, and hash invalidation."""

    def __init__(self, time_bundle_id: str = "bundle_2026_12_26_session_001"):
        self.time_bundle_id = time_bundle_id
        self.turn_counter = 0
        self.trace_counter = 0
        self.data_counter = 0
        self.traces: dict[str, TraceEvent] = {}
        self.raw_leaves: dict[str, RawLeafNode] = {}
        self.summaries: dict[str, SummaryGraphNode] = {}
        self.capsules: dict[int, TurnStateCapsule] = {}
        # Lineage map: source_key -> ordered list of RawLeafNode data_ids (oldest .. newest active)
        self.lineage_by_key: dict[str, list[str]] = {}
        # Reverse dependency index: raw_leaf_data_id -> list of derived summary data_ids
        self.derived_from_leaf: dict[str, list[str]] = {}

    def _next_trace_id(self) -> str:
        self.trace_counter += 1
        return f"trace_{self.trace_counter:06d}"

    def _next_data_id(self, prefix: str) -> str:
        self.data_counter += 1
        return f"{prefix}_{self.data_counter:06d}"

    def record_trace(
        self,
        turn_id: int,
        node_id: str,
        generated_by: str,
        status_label: str,
        semantic_ran: bool,
        in_ids: Optional[list[str]] = None,
        out_ids: Optional[list[str]] = None,
        metrics: Optional[dict] = None,
        capsule: Optional[TurnStateCapsule] = None,
    ) -> TraceEvent:
        tid = self._next_trace_id()
        ev = TraceEvent(
            trace_id=tid,
            turn_id=turn_id,
            node_id=node_id,
            generated_by=generated_by,
            info_class="absolute",
            status_label=status_label,
            semantic_judgement_status="ran" if semantic_ran else "not_run",
            observed_at=time.time(),
            input_data_ids=list(in_ids or []),
            output_data_ids=list(out_ids or []),
            metrics=dict(metrics or {}),
        )
        self.traces[tid] = ev
        if capsule is not None:
            capsule.movements.append(
                NodeMovement(
                    step_index=len(capsule.movements) + 1,
                    node_id=node_id,
                    trace_id=tid,
                    generated_by=generated_by,
                    info_class="absolute",
                    semantic_judgement_status=ev.semantic_judgement_status,
                    status_label=status_label,
                    in_data_ids=list(in_ids or []),
                    out_data_ids=list(out_ids or []),
                )
            )
        return ev

    def record_raw_leaf(
        self,
        turn_id: int,
        source_kind: str,
        source_key: str,
        raw_text: str,
        copied_from: str,
    ) -> tuple[RawLeafNode, list[str]]:
        """
        Appends an immutable depth-0 RawLeafNode.
        If `source_key` already had an active leaf with a DIFFERENT `content_sha256`,
        marks the previous leaf `superseded_raw` (WITHOUT deleting it) and cascades
        `invalidated_by_source_change` to every derived SummaryGraphNode!
        """
        assert isinstance(raw_text, str) and raw_text.strip(), "Empty raw leaf prohibited"
        chash = sha256_text(raw_text)
        chain = self.lineage_by_key.setdefault(source_key, [])
        invalidated_summary_ids: list[str] = []

        if chain:
            prev_leaf = self.raw_leaves[chain[-1]]
            if prev_leaf.content_sha256 == chash and prev_leaf.validity_status == "active":
                return prev_leaf, []

        did = self._next_data_id("raw_leaf")
        ver = len(chain) + 1
        leaf = RawLeafNode(
            data_id=did,
            turn_id=turn_id,
            time_bundle_id=self.time_bundle_id,
            source_kind=source_kind,
            source_key=source_key,
            version_num=ver,
            observed_at=time.time(),
            content_sha256=chash,
            raw_text=raw_text,
            copied_from=copied_from,
        )
        self.raw_leaves[did] = leaf

        if chain:
            now = time.time()
            for old_id in chain:
                old_leaf = self.raw_leaves[old_id]
                if old_leaf.validity_status == "active":
                    old_leaf.validity_status = "superseded_raw"
                    old_leaf.superseded_by_data_id = did
                # Cascade invalidation to all summaries derived from `old_id`
                for sum_id in self.derived_from_leaf.get(old_id, []):
                    s_node = self.summaries[sum_id]
                    if s_node.validity_status == "active":
                        s_node.validity_status = "invalidated_by_source_change"
                        s_node.invalidated_at = now
                        s_node.invalidated_by_data_id = did
                        s_node.invalidated_reason_code = "source_content_hash_changed"
                        invalidated_summary_ids.append(sum_id)

        # Also invalidate any active LLM utterance summary assigned to the same semantic `topic_hint == source_key`
        if source_kind == "explicit_slot_source":
            now = time.time()
            for sum_id, s_node in self.summaries.items():
                if s_node.validity_status == "active" and s_node.topic_hint == source_key and did not in s_node.source_version_hashes:
                    s_node.validity_status = "invalidated_by_source_change"
                    s_node.invalidated_at = now
                    s_node.invalidated_by_data_id = did
                    s_node.invalidated_reason_code = "explicit_source_superseded_semantic_topic"
                    if sum_id not in invalidated_summary_ids:
                        invalidated_summary_ids.append(sum_id)

        chain.append(did)
        return leaf, invalidated_summary_ids

    def record_summary_node(
        self,
        turn_id: int,
        topic_hint: str,
        claim_text: str,
        generated_by: str,
        source_data_ids: list[str],
        source_trace_ids: list[str],
        truncated: bool = False,
        topic_assignment_info_class: Optional[str] = None,
    ) -> SummaryGraphNode:
        """
        Attaches a separate `SummaryGraphNode` (`SUMMARY_OF` edges).
        Automatically enforces SongRyeon Core's `relative` vs `mixed` rule and `summary_depth` math:
          - 1 raw leaf (depth 0) -> `info_class="relative"`, `source_mode="direct_field"`, `summary_depth=1`
          - 2+ raw leaves OR any summary source -> `info_class="mixed"`, `source_mode="source_bundle"`,
            `summary_depth = max(source_depths) + 1`, cumulative `source_leaf_count`.
        """
        assert (
            generated_by.startswith("LLM:") or generated_by == "CODE:TEST_DOUBLE_EXACT_COPY"
        ), "Code No-Paraphrase Rule: only LLM nodes (or exact-copy offline test double) may create SummaryGraphNodes!"
        assert source_data_ids, "SummaryGraphNode must cite at least one source_data_id!"
        sem_status = "ran" if generated_by.startswith("LLM:") else "not_run"

        underlying_leaves: set[str] = set()
        max_depth = 0
        sum_src_count = 0
        version_hashes: dict[str, str] = {}

        for sid in source_data_ids:
            if sid in self.raw_leaves:
                lf = self.raw_leaves[sid]
                underlying_leaves.add(sid)
                version_hashes[sid] = lf.content_sha256
                max_depth = max(max_depth, 0)
            elif sid in self.summaries:
                sn = self.summaries[sid]
                sum_src_count += 1
                max_depth = max(max_depth, sn.summary_depth)
                for r_id, r_hash in sn.source_version_hashes.items():
                    underlying_leaves.add(r_id)
                    version_hashes[r_id] = r_hash
            else:
                raise KeyError(f"Unknown source_data_id: {sid}")

        is_single_raw = (len(source_data_ids) == 1 and sum_src_count == 0)
        info_cls = "relative" if is_single_raw else "mixed"
        src_mode = "direct_field" if is_single_raw else "source_bundle"
        s_depth = 1 if sum_src_count == 0 else (max_depth + 1)

        did = self._next_data_id("summary_node")
        node = SummaryGraphNode(
            data_id=did,
            turn_id=turn_id,
            time_bundle_id=self.time_bundle_id,
            topic_hint=topic_hint,
            claim_text=claim_text,
            generated_by=generated_by,
            info_class=info_cls,
            source_mode=src_mode,
            semantic_judgement_status=sem_status,
            source_data_ids=list(source_data_ids),
            source_trace_ids=list(source_trace_ids),
            source_version_hashes=version_hashes,
            summary_depth=s_depth,
            source_leaf_count=len(underlying_leaves),
            source_summary_count=sum_src_count,
            created_at=time.time(),
            truncated=truncated,
            topic_assignment_info_class=topic_assignment_info_class or ("relative" if sem_status == "ran" else "absolute"),
        )
        # If any underlying leaf was ALREADY superseded before this summary finished, invalidate immediately!
        for r_id, expected_hash in version_hashes.items():
            lf = self.raw_leaves[r_id]
            self.derived_from_leaf.setdefault(r_id, []).append(did)
            if lf.validity_status != "active" or lf.content_sha256 != expected_hash:
                node.validity_status = "invalidated_by_source_change"
                node.invalidated_at = time.time()
                node.invalidated_by_data_id = lf.superseded_by_data_id or r_id
                node.invalidated_reason_code = "stale_source_version_at_creation"

        self.summaries[did] = node
        return node

    def code_owned_counts(self) -> dict:
        """Code-verified absolute counts — never estimated by LLM."""
        active_leaves = sum(1 for x in self.raw_leaves.values() if x.validity_status == "active")
        superseded_leaves = sum(1 for x in self.raw_leaves.values() if x.validity_status != "active")
        active_rel = sum(1 for x in self.summaries.values() if x.validity_status == "active" and x.info_class == "relative")
        active_mix = sum(1 for x in self.summaries.values() if x.validity_status == "active" and x.info_class == "mixed")
        invalidated_sum = sum(1 for x in self.summaries.values() if x.validity_status != "active")
        return {
            "info_class": "absolute",
            "generated_by": "CODE:LINEAGE_COUNTER",
            "total_raw_leaves": len(self.raw_leaves),
            "active_raw_leaves": active_leaves,
            "superseded_raw_leaves": superseded_leaves,
            "active_relative_summaries": active_rel,
            "active_mixed_summaries": active_mix,
            "invalidated_summaries_preserved": invalidated_sum,
            "total_traces": len(self.traces),
        }

    def export_snapshot(self, path: Path):
        payload = {
            "time_bundle_id": self.time_bundle_id,
            "turn_counter": self.turn_counter,
            "trace_counter": self.trace_counter,
            "data_counter": self.data_counter,
            "raw_leaves": {k: dataclasses.asdict(v) for k, v in self.raw_leaves.items()},
            "summaries": {k: dataclasses.asdict(v) for k, v in self.summaries.items()},
            "lineage_by_key": self.lineage_by_key,
            "derived_from_leaf": self.derived_from_leaf,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
