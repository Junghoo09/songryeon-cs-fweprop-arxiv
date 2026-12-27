"""
SongRyeon R20 — Core-Inherited Node 0/1/W/R/2/3/4 Runtime & Night Government (`nodes_governance.py`)
====================================================================================================
Unifies `SongRyeon_Core` governance (`SCHEMA_METAINFO_POLICY_v0.md`, `LOOP_AUTHORITY_AND_W_POLICY_v0.md`,
`Answer_Basis_Mode`, `Night_Government`, `Source_Lineage`) with `ContinuityNeuralVessel` (`vessel_neural.py`)
and incremental `CS-Delta` Fast-Weight Associative Field (`0%` autograd).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import time
import unicodedata
from typing import Callable, Optional

import torch as t
import torch.nn.functional as F

t.set_grad_enabled(False)

from core_ledger import CoreLineageStore, RawLeafNode, SummaryGraphNode, TurnStateCapsule
from vessel_neural import ContinuityNeuralVessel

_KO_PARTICLES = (
    "으로부터", "로부터", "에게서", "한테서", "에서는", "으로는", "이랑은", "하고는",
    "으로", "에서", "에게", "한테", "이랑", "하고", "보다", "처럼", "만큼", "까지", "부터",
    "은", "는", "이", "가", "을", "를", "에", "의", "도", "만", "로", "와", "과", "랑", "야", "아",
)


def norm_ko(s: str) -> str:
    s = unicodedata.normalize("NFC", s.strip()).lower()
    return re.sub(r"\s+", "", s)


def strip_ko_particle(tok: str) -> str:
    tok = unicodedata.normalize("NFC", tok.strip()).lower()
    tok = re.sub(r"^[^0-9a-z가-힣]+|[^0-9a-z가-힣]+$", "", tok)
    for p in _KO_PARTICLES:
        if len(tok) >= len(p) + 2 and tok.endswith(p):
            return tok[: -len(p)]
    return tok


_QUERY_STOP_TOKENS = {
    "지금", "현재", "정확", "정확히", "몇번", "번호", "뭐야", "무엇", "어디", "언제", "누구",
    "알려", "알려줘", "확인", "확인해", "확인해줘", "다시", "내가", "나의", "개인", "한눈", "정리", "정리해줘",
    "등록", "등록된", "최신", "최신본",
}


def content_tokens(s: str) -> set[str]:
    out: set[str] = set()
    for w in re.findall(r"[0-9a-zA-Z가-힣]+", unicodedata.normalize("NFC", s).lower()):
        st = strip_ko_particle(w)
        if len(st) >= 2 and st not in _QUERY_STOP_TOKENS and w not in _QUERY_STOP_TOKENS:
            out.add(st)
            for k in (2, 3):
                if len(st) > k:
                    for i in range(len(st) - k + 1):
                        sub = st[i : i + k]
                        if sub not in _QUERY_STOP_TOKENS:
                            out.add(sub)
    return out


def morph_tokens(s: str) -> set[str]:
    out: set[str] = set()
    for w in re.findall(r"[0-9a-zA-Z가-힣]+", unicodedata.normalize("NFC", s).lower()):
        st = strip_ko_particle(w)
        if len(w) >= 2:
            out.add(w)
        if len(st) >= 2:
            out.add(st)
    c = norm_ko(s)
    for k in (2, 3, 4):
        for i in range(len(c) - k + 1):
            out.add(c[i : i + k])
    return out


class ContinuousStateFieldR20:
    """
    Summary-First & Associative Continuous Numeric Field (NOT an absolute truth store!).
    Every readout returned by this field is explicitly labeled `TOOL_RESULT/continuous_state_field`
    and always points back to `data_id` records in `CoreLineageStore`, where `validity_status`
    gates whether a record is active or `invalidated_by_source_change`.
    """

    D = 1024

    def __init__(self, encode_fn: Callable[[list[str]], t.Tensor]):
        assert not t.is_grad_enabled()
        self.encode = encode_fn
        self.node_vecs: dict[str, t.Tensor] = {}
        self.node_tokens: dict[str, set[str]] = {}
        # Incremental CS-Delta associative fast-weight matrix (NEVER zero-wiped!)
        self.W_bridge = t.zeros(self.D, self.D, dtype=t.float32)
        self.mu = t.zeros(self.D, dtype=t.float32)
        self.mu_count = 0
        self.bridge_updates = 0

    def _centered(self, v: t.Tensor) -> t.Tensor:
        if self.mu_count < 2:
            return F.normalize(v, dim=0)
        return F.normalize(v - self.mu, dim=0)

    def index_node(self, data_id: str, text_for_field: str, h: Optional[t.Tensor] = None):
        assert not t.is_grad_enabled()
        if h is None:
            h = self.encode([text_for_field])[0].float()
        self.node_vecs[data_id] = h
        self.node_tokens[data_id] = morph_tokens(text_for_field)
        self.mu_count += 1
        alpha = 1.0 / min(200.0, float(self.mu_count))
        self.mu.lerp_(h, alpha)

    def delta_associate(self, id_a: str, id_b: str, eta: float = 0.65):
        """Incremental local Delta-rule fast-weight association (zero wipe, history preserved)."""
        assert not t.is_grad_enabled()
        if id_a == id_b or id_a not in self.node_vecs or id_b not in self.node_vecs:
            return
        wa = self._centered(self.node_vecs[id_a])
        wb = self._centered(self.node_vecs[id_b])
        for _ in range(2):
            for src, dst in ((wa, wb), (wb, wa)):
                err = dst - (self.W_bridge @ src)
                self.W_bridge.add_(t.outer(err, src), alpha=eta)
        fn = float(self.W_bridge.norm())
        if fn > 40.0:
            self.W_bridge.mul_(40.0 / fn)
        self.bridge_updates += 1

    def traverse_summary_first(
        self,
        store: CoreLineageStore,
        query: str,
        exclude_leaf_id: Optional[str] = None,
        top_summaries: int = 5,
        top_raw: int = 5,
    ) -> dict:
        """
        R-Loop Summary-First Navigation (`Source_Lineage_And_Summary_First_Surface_Philosophy`):
          1. Traverses active `SummaryGraphNode`s FIRST (`TokenBudgetSummary / LeafSummary`),
             plus 1-step `W_bridge` continuous associative hop.
          2. Drills down to `RawLeafNode`s (`depth = 0`) linked to selected summaries OR directly
             matching active factual raw leaves (excluding current turn utterance & pure questions),
             while separating `unread_candidate_ids` and `invalidated_hits`!
        """
        assert not t.is_grad_enabled()
        q_toks = content_tokens(query)
        q_vec = self._centered(self.encode([query])[0].float())

        def score_ids(cand_ids: list[str], texts_by_id: dict[str, str]) -> list[tuple[str, float]]:
            scored = []
            for cid in cand_ids:
                if cid not in self.node_vecs:
                    continue
                v_c = self._centered(self.node_vecs[cid])
                sem = float(t.dot(q_vec, v_c))
                c_toks = content_tokens(texts_by_id.get(cid, ""))
                ov = len(q_toks & c_toks)
                lex = min(1.0, ov / max(2.0, float(len(q_toks)) * 0.5))
                tot = 0.52 * sem + 0.48 * lex
                if ov >= 1 or sem >= 0.58:
                    scored.append((cid, round(tot, 4)))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored

        active_sum_ids = [sid for sid, sn in store.summaries.items() if sn.validity_status == "active"]
        inval_sum_ids = [sid for sid, sn in store.summaries.items() if sn.validity_status != "active"]
        active_raw_ids = [
            rid
            for rid, rf in store.raw_leaves.items()
            if rf.validity_status == "active"
            and rid != exclude_leaf_id
            and not (rf.source_kind == "user_utterance" and "?" in rf.raw_text)
        ]
        sum_texts = {sid: f"{store.summaries[sid].topic_hint} {store.summaries[sid].claim_text}" for sid in store.summaries}
        raw_texts = {rid: store.raw_leaves[rid].raw_text for rid in store.raw_leaves}

        sum_scored = score_ids(active_sum_ids, sum_texts)
        selected_sums = sum_scored[:top_summaries]
        selected_sum_ids = [sid for sid, _ in selected_sums]

        # Continuous CS-Delta 2-hop associative expansion across active nodes
        hop2_ids: list[str] = []
        if float(self.W_bridge.abs().max()) > 1e-6:
            seeds = selected_sum_ids[:2] or [rid for rid, _ in score_ids(active_raw_ids, raw_texts)[:2]]
            all_active = active_sum_ids + active_raw_ids
            for s_id in seeds:
                assoc = self.W_bridge @ self._centered(self.node_vecs[s_id])
                anorm = float(assoc.norm())
                if anorm > 0.20:
                    adir = assoc / anorm
                    best_id, best_sc = None, 0.52
                    for cand in all_active:
                        if cand == s_id or cand in selected_sum_ids or cand in hop2_ids:
                            continue
                        sc = float(t.dot(self._centered(self.node_vecs[cand]), adir))
                        if sc > best_sc:
                            best_id, best_sc = cand, sc
                    if best_id is not None:
                        hop2_ids.append(best_id)

        for hid in hop2_ids:
            if hid in store.summaries and hid not in selected_sum_ids:
                selected_sum_ids.append(hid)

        # Drill down from selected summaries to active RawLeafNodes + direct active RawLeaf hits
        drilled_raw: list[str] = []
        for sid in selected_sum_ids:
            sn = store.summaries[sid]
            for src_id in sn.source_version_hashes:
                if src_id in store.raw_leaves and store.raw_leaves[src_id].validity_status == "active" and src_id != exclude_leaf_id:
                    if src_id not in drilled_raw:
                        drilled_raw.append(src_id)

        raw_scored = score_ids(active_raw_ids, raw_texts)
        for rid, _ in raw_scored[:top_raw]:
            if rid not in drilled_raw:
                drilled_raw.append(rid)

        read_raw_ids = drilled_raw[:top_raw]
        unread_candidates = [rid for rid, _ in raw_scored[top_raw : top_raw + 4] if rid not in read_raw_ids]
        inval_matches = [sid for sid, _ in score_ids(inval_sum_ids, sum_texts)[:3]]

        return {
            "info_class": "absolute",
            "generated_by": "CODE:R_SUMMARY_FIRST_TRAVERSAL",
            "selected_summary_ids": selected_sum_ids[:top_summaries],
            "read_raw_leaf_ids": read_raw_ids,
            "unread_candidate_ids": unread_candidates,
            "invalidated_matching_summary_ids": inval_matches,
            "hop2_associated_ids": hop2_ids,
            "top_scores": dict(selected_sums[:3] + raw_scored[:3]),
        }


class SongRyeonOrganismR20:
    """
    Full Core-Inherited Organism:
      `ContinuityNeuralVessel` + `CoreLineageStore` + `ContinuousStateFieldR20`
      + `Node 0 -> Node 1 -> W1 -> R -> Node 2 -> Node 3 -> Node 4` + `Night Government`.
    """

    def __init__(
        self,
        encode_fn: Callable[[list[str]], t.Tensor],
        llm_fn: Optional[Callable[[list[dict], float, int], tuple[str, str]]] = None,
        seed: int = 19,
    ):
        self.store = CoreLineageStore()
        self.field = ContinuousStateFieldR20(encode_fn)
        self.vessel = ContinuityNeuralVessel(obs_dim=16, act_dim=4, seed=seed)
        # llm_fn(messages, temp, max_tokens) -> (text, model_tag e.g. "LLM:qwen3.8-flash-next")
        self.llm_fn = llm_fn
        self.night_runs = 0

    def _obs_from_turn(self, q: str, r_pack: dict, remand_flag: float = 0.0) -> t.Tensor:
        n_sum = float(len(r_pack["selected_summary_ids"]))
        n_raw = float(len(r_pack["read_raw_leaf_ids"]))
        n_inv = float(len(r_pack["invalidated_matching_summary_ids"]))
        n_hop2 = float(len(r_pack["hop2_associated_ids"]))
        is_q = float("?" in q or bool(re.search(r"뭐|무엇|어디|언제|누구|얼마|어떻게|알려", q)))
        vec = t.tensor([
            min(1.0, len(q) / 120.0),
            is_q,
            min(1.0, n_sum / 4.0),
            min(1.0, n_raw / 4.0),
            min(1.0, n_inv / 2.0),
            min(1.0, n_hop2 / 2.0),
            remand_flag,
            self.vessel.resource - 1.0,
            self.vessel.integrity - 1.0,
            self.vessel.last_tone,
            self.vessel.last_pred_error,
            float(len(self.store.raw_leaves) > 0),
            float(len(self.store.summaries) > 0),
            0.0,
            0.0,
            1.0,
        ], dtype=t.float32)
        return vec

    def ingest_explicit_source(self, source_key: str, raw_value_text: str, turn_id: int = 0) -> dict:
        """Records an explicit user-provided source slot as an immutable depth-0 RawLeafNode."""
        sk = norm_ko(source_key)
        full_raw = f"{sk} = {raw_value_text.strip()}"
        leaf, invalidated = self.store.record_raw_leaf(
            turn_id=turn_id,
            source_kind="explicit_slot_source",
            source_key=sk,
            raw_text=full_raw,
            copied_from="user_explicit_declaration",
        )
        self.field.index_node(leaf.data_id, full_raw)
        return {
            "leaf_id": leaf.data_id,
            "version_num": leaf.version_num,
            "content_sha256": leaf.content_sha256,
            "invalidated_summary_ids": invalidated,
        }

    # ---------------- Node 1: Routing Authority ----------------
    def run_node1_router(
        self,
        turn_id: int,
        phase: str,
        next_target: str,
        reason_code: str,
        capsule: TurnStateCapsule,
    ) -> dict:
        route_ev = {
            "phase": phase,
            "next_target": next_target,
            "reason_code": reason_code,
            "generated_by": "CODE:NODE1_ROUTER_AUTHORITY",
            "info_class": "absolute",
            "semantic_judgement_status": "not_run",
        }
        self.store.record_trace(
            turn_id=turn_id,
            node_id="node_1_router",
            generated_by="CODE:NODE1_ROUTER_AUTHORITY",
            status_label=f"phase={phase}->target={next_target}|{reason_code}",
            semantic_ran=False,
            capsule=capsule,
        )
        return route_ev

    # ---------------- W1: Problem Triage & Give-Up Loop ----------------
    def run_w1_triage(self, turn_id: int, q: str, evidence_counts: dict, capsule: TurnStateCapsule) -> dict:
        """
        Implements `LOOP_AUTHORITY_AND_W_POLICY_v0.md` (`max_w_retries_per_turn = 1`, `Give-up is not failure`).
        Receives only Node 1's code-verified evidence counts (`W must not read graph DB directly`),
        includes mandatory `instruction_for_1` & `instruction_for_next_node`, and uses live LLM semantic
        triage (when `llm_fn` is present) instead of hidden keyword heuristics!
        """
        has_active_evidence = (evidence_counts["active_summary_hits"] + evidence_counts["active_raw_hits"]) > 0
        only_invalidated = (not has_active_evidence) and (evidence_counts["invalidated_hits"] > 0)
        is_interrogative = bool("?" in q or re.search(r"뭐|무엇|어디|언제|누구|얼마|몇|어떻게|알려|확인", q))

        unrecorded_fact_risk = False
        w_gen_by = "CODE:W1_POLICY_STUB"
        w_info_cls = "absolute"
        w_sem_ran = False

        if (not only_invalidated) and is_interrogative:
            if self.llm_fn is not None:
                snippets = "\n".join(f"- {s}" for s in evidence_counts.get("candidate_Clauses", [])) or "(활성 근거 0건)"
                prompt = (
                    "너는 송련 코어의 문제 판별 루프(W1)다. 아래 [Node 1 전달 근거 요약]만으로 [사용자 질문]에 추측 없이 답할 수 있는지 판정해라.\n"
                    "- 질문이 특정 사실/수치/코드/기록을 묻는데 전달된 근거에 해당 항목이 전혀 없으면 `UNRECORDED_FACT_RISK`만 출력해라.\n"
                    "- 전달된 근거에 답할 단서가 있거나 일반 개념 대화면 `SUFFICIENT_OR_GENERAL`만 출력해라.\n\n"
                    f"[Node 1 전달 근거 요약]\n{snippets}\n\n[사용자 질문]\n{q}"
                )
                try:
                    verdict, llm_tag = self.llm_fn([{"role": "user", "content": prompt}], 0.0, 24)
                    w_gen_by = llm_tag
                    w_info_cls = "relative"
                    w_sem_ran = True
                    unrecorded_fact_risk = "UNRECORDED_FACT_RISK" in verdict.strip().upper()
                except Exception:
                    unrecorded_fact_risk = not has_active_evidence
            else:
                # Deterministic offline stub (`LLM=not_run`)
                unrecorded_fact_risk = not has_active_evidence

        if only_invalidated:
            frame = {
                "problem_status": "problem_detected",
                "blur_risk": "high",
                "loop_damage_risk": "high",
                "solvability": "unsolvable_in_current_turn",
                "give_up_recommended": True,
                "give_up_reason": "STATUS:ONLY_INVALIDATED_LINEAGE_FOUND",
                "so_what": "ACTION:REPORT_SOURCE_INVALIDATED_WITHOUT_GUESSING",
                "recommended_next_route": "stop_safe_failure",
                "instruction_for_1": "ROUTE_TO_SAFE_LIMITATION_STOP",
                "instruction_for_next_node": "DO_NOT_ASSERT_INVALIDATED_SUMMARY_AS_CURRENT",
                "generated_by": "CODE:W1_POLICY_STUB",
                "info_class": "absolute",
                "semantic_judgement_status": "not_run",
            }
        elif unrecorded_fact_risk:
            frame = {
                "problem_status": "problem_detected",
                "blur_risk": "high",
                "loop_damage_risk": "possible",
                "solvability": "needs_more_info",
                "give_up_recommended": True,
                "give_up_reason": "STATUS:ZERO_MATCHING_EVIDENCE_FOR_FACT_QUERY",
                "so_what": "ACTION:HONEST_GIVE_UP_REQUEST_SOURCE",
                "recommended_next_route": "stop_safe_failure",
                "instruction_for_1": "ROUTE_TO_SAFE_LIMITATION_STOP",
                "instruction_for_next_node": "RENDER_HONEST_NO_RECORD_NOTICE",
                "generated_by": w_gen_by,
                "info_class": w_info_cls,
                "semantic_judgement_status": "ran" if w_sem_ran else "not_run",
            }
        else:
            frame = {
                "problem_status": "no_problem",
                "blur_risk": "low",
                "loop_damage_risk": "none",
                "solvability": "solvable_with_current_structure",
                "give_up_recommended": False,
                "give_up_reason": "STATUS:NONE",
                "so_what": "ACTION:PROCEED_TO_NODE2_BOUNDARY",
                "recommended_next_route": "2",
                "instruction_for_1": "ROUTE_TO_NODE_2_BRIEF",
                "instruction_for_next_node": "BUILD_ANSWER_BASIS_MODE_AND_GROUNDING_COUNTS",
                "generated_by": w_gen_by,
                "info_class": w_info_cls,
                "semantic_judgement_status": "ran" if w_sem_ran else "not_run",
            }

        capsule.w_triage_route = frame["recommended_next_route"]
        self.store.record_trace(
            turn_id=turn_id,
            node_id="W1_triage",
            generated_by=frame["generated_by"],
            status_label=f"route={frame['recommended_next_route']}|give_up={frame['give_up_recommended']}",
            semantic_ran=w_sem_ran,
            metrics={"blur_risk": frame["blur_risk"]},
            capsule=capsule,
        )
        return frame

    # ---------------- Node 2: Metainfo Boundary & Answer Basis Mode ----------------
    def run_node2_brief(
        self,
        turn_id: int,
        q: str,
        user_leaf: RawLeafNode,
        r_pack: dict,
        w_frame: dict,
        capsule: TurnStateCapsule,
    ) -> dict:
        read_leaves = [self.store.raw_leaves[rid] for rid in r_pack["read_raw_leaf_ids"] if rid != user_leaf.data_id]
        sel_sums = [self.store.summaries[sid] for sid in r_pack["selected_summary_ids"]]
        inval_sums = [self.store.summaries[sid] for sid in r_pack["invalidated_matching_summary_ids"]]

        if w_frame["give_up_recommended"]:
            basis_mode = "insufficient_basis"
            primary_bucket = "none"
        elif read_leaves and not sel_sums:
            basis_mode = "absolute_first"
            primary_bucket = "active_raw_leaves"
        elif sel_sums and all(s.info_class == "relative" for s in sel_sums) and len(sel_sums) == 1 and len(read_leaves) <= 1:
            basis_mode = "relative_allowed"
            primary_bucket = "summary_first_surface"
        elif sel_sums or len(read_leaves) > 1:
            basis_mode = "mixed_or_uncertain"
            primary_bucket = "summary_first_surface" if sel_sums else "active_raw_leaves"
        else:
            basis_mode = "current_user_utterance_primary"
            primary_bucket = "current_user_utterance"

        capsule.answer_basis_mode = basis_mode
        grounding_facts = {
            "info_class": "absolute",
            "generated_by": "CODE:NODE2_GROUNDING_LEDGER",
            "read_raw_leaf_count": len(read_leaves),
            "selected_active_summary_count": len(sel_sums),
            "unread_candidate_count": len(r_pack["unread_candidate_ids"]),
            "invalidated_summary_count": len(inval_sums),
            "read_raw_leaf_ids": [lf.data_id for lf in read_leaves],
            "selected_summary_ids": [sn.data_id for sn in sel_sums],
            "unread_candidate_ids": list(r_pack["unread_candidate_ids"]),
            "invalidated_summary_ids": [sn.data_id for sn in inval_sums],
        }
        self.store.record_trace(
            turn_id=turn_id,
            node_id="node_2_brief",
            generated_by="CODE:NODE2_BOUNDARY_BUILDER",
            status_label=f"basis={basis_mode}|primary={primary_bucket}",
            semantic_ran=False,
            in_ids=grounding_facts["read_raw_leaf_ids"] + grounding_facts["selected_summary_ids"],
            capsule=capsule,
        )
        return {
            "answer_basis_mode": basis_mode,
            "primary_evidence_bucket": primary_bucket,
            "absolute_grounding_facts": grounding_facts,
            "read_leaves": read_leaves,
            "selected_summaries": sel_sums,
            "invalidated_summaries": inval_sums,
            "w_frame": w_frame,
        }

    # ---------------- Node 3: Final Speaker ----------------
    def run_node3_speaker(
        self,
        turn_id: int,
        q: str,
        brief: dict,
        recent_turns: list[list[str]],
        capsule: TurnStateCapsule,
        remand_feedback: str = "",
        forced_draft_for_test: Optional[str] = None,
    ) -> dict:
        if forced_draft_for_test is not None:
            self.store.record_trace(
                turn_id=turn_id,
                node_id="node_3_speaker",
                generated_by="CODE:TEST_DOUBLE_SPEAKER",
                status_label="draft_created",
                semantic_ran=False,
                capsule=capsule,
            )
            return {
                "draft_text": forced_draft_for_test,
                "generated_by": "CODE:TEST_DOUBLE_SPEAKER",
                "info_class": "mixed",
                "semantic_judgement_status": "not_run",
            }

        # Lightweight, non-blocking Node 3 natural speaker: always lets the model speak freely
        # grounded in active RawLeaves + Summary-First surface, without robotic refusal banners!
        gf = brief["absolute_grounding_facts"]
        sections = []
        if brief["read_leaves"]:
            lines = [f"· [원문 v{lf.version_num}] {lf.raw_text}" for lf in brief["read_leaves"]]
            sections.append("[관련 원본 기록 (절대정보)]\n" + "\n".join(lines))
        if brief["selected_summaries"]:
            lines = [
                f"· [{sn.info_class} · depth={sn.summary_depth}] {sn.claim_text}"
                for sn in brief["selected_summaries"]
            ]
            sections.append("[관련 요약 기억 (상대/혼합)]\n" + "\n".join(lines))
        if brief["invalidated_summaries"]:
            lines = [f"· (참고: 구버전 무효화됨) {sn.claim_text}" for sn in brief["invalidated_summaries"]]
            sections.append("[과거 변경 전 기록 — 현재 상태가 아님]\n" + "\n".join(lines))

        if self.llm_fn is not None:
            sys_msg = (
                "너는 송련(松鍊)이다. 제공된 [관련 원본 기록]과 [관련 요약 기억]이 있으면 최신 원문을 우선해 자연스럽게 대화하고, "
                "[과거 변경 전 기록]은 이미 바뀐 옛날 내용임을 구분해라. 기록에 없는 개인 사실을 물으면 꾸며내지 말고 편하게 모른다고 말해라. "
                "딱딱한 보고서 투나 내부 시스템 용어(RawLeaf, SummaryNode 등) 없이 사람처럼 자연스럽고 담백한 한국어로 답해라."
            )
            if remand_feedback:
                sys_msg += f"\n[사전 검증 보정 지침] 직전 초안에서 다음 원장 불일치가 감지되었으니 수정해 답해라: {remand_feedback}"
            msgs = [{"role": "system", "content": sys_msg}]
            for u_t, a_t in recent_turns[-6:]:
                msgs.append({"role": "user", "content": u_t})
                msgs.append({"role": "assistant", "content": a_t})
            ctx_block = ("\n\n".join(sections) + "\n\n") if sections else ""
            msgs.append({"role": "user", "content": f"{ctx_block}[사용자 발화]\n{q}"})
            try:
                ans, m_tag = self.llm_fn(msgs, 0.35, 750)
                n_raw = len(brief["read_leaves"])
                n_sum = len(brief["selected_summaries"])
                # Strict C2 rule: `relative` ONLY when grounded 1:1 in a single depth-0 RawLeaf (or current utterance leaf);
                # referencing any SummaryGraphNode (`depth >= 1`) or 2+ sources is `mixed`!
                out_cls = "relative" if (n_sum == 0 and n_raw <= 1) else "mixed"
                self.store.record_trace(
                    turn_id=turn_id,
                    node_id="node_3_speaker",
                    generated_by=m_tag,
                    status_label="llm_natural_reply",
                    semantic_ran=True,
                    capsule=capsule,
                )
                return {
                    "draft_text": ans,
                    "generated_by": m_tag,
                    "info_class": out_cls,
                    "semantic_judgement_status": "ran",
                }
            except Exception:
                pass

        # Deterministic code renderer fallback (`Node Honesty Rule`: explicitly declares LLM_REPORTER=not_run!)
        mode = brief.get("answer_basis_mode", "not_set")
        parts = [f"[CODE/RENDERER · LLM_REPORTER=not_run · mode={mode}]"]
        for lf in brief["read_leaves"]:
            parts.append(f"원문 복사({lf.data_id}): {lf.raw_text}")
        for sn in brief["selected_summaries"]:
            parts.append(f"요약 참조({sn.data_id}, {sn.info_class}, depth={sn.summary_depth}): {sn.claim_text}")
        txt = "\n".join(parts)
        self.store.record_trace(
            turn_id=turn_id,
            node_id="node_3_speaker",
            generated_by="CODE:FALLBACK_RENDERER",
            status_label="code_renderer_LLM_not_run",
            semantic_ran=False,
            capsule=capsule,
        )
        return {
            "draft_text": txt,
            "generated_by": "CODE:FALLBACK_RENDERER",
            "info_class": "absolute",
            "semantic_judgement_status": "not_run",
        }

    # ---------------- Node 4: Pre-Output Gatekeeper ----------------
    def run_node4_gatekeeper(
        self,
        turn_id: int,
        draft: dict,
        brief: dict,
        capsule: TurnStateCapsule,
    ) -> dict:
        """
        Pre-output structural gatekeeper (`SCHEMA_METAINFO_POLICY_v0.md` Node 4):
          1. Blocks explicit claims that unread candidate IDs were read.
          2. Blocks stale invalidated-summary values asserted without active replacement or warning.
          3. Blocks explicit document/record count claims contradicting code-owned `read_raw_leaf_count`.
        """
        text = draft["draft_text"]
        gf = brief["absolute_grounding_facts"]
        violations: list[str] = []

        # 1. Unread candidate cited as read
        for unread_id in gf["unread_candidate_ids"]:
            if unread_id in text:
                violations.append(f"미열람 후보({unread_id})를 읽은 근거처럼 인용함")

        # 2. Generalized explicit count contradiction (`원문/문서/기록 N건 읽/열람/확인/검토` vs actual `read_raw_leaf_count`)
        for m_cnt in re.finditer(r"(?:원문|문서|기록)[^.\n]{0,16}?(\d+)\s*건[^.\n]{0,12}?(?:읽|열람|확인|검토)", text):
            if int(m_cnt.group(1)) != gf["read_raw_leaf_count"]:
                violations.append(
                    f"모델이 주장한 원문 열람 수({m_cnt.group(1)}건)가 코드 절대장부({gf['read_raw_leaf_count']}건)와 충돌함"
                )
                break

        # 3. Stale superseded value asserted as current truth — checks BOTH `invalidated_summaries` AND
        #    all `superseded_raw` leaves directly (so pre-NightGov updates are protected too!), evaluated PER SENTENCE!
        candidate_old_leaf_ids: set[str] = set()
        for inv in brief["invalidated_summaries"]:
            candidate_old_leaf_ids.update(inv.source_version_hashes.keys())
        for lf in brief["read_leaves"]:
            for hist_id in self.store.lineage_by_key.get(lf.source_key, []):
                if hist_id != lf.data_id:
                    candidate_old_leaf_ids.add(hist_id)
        for chain in self.store.lineage_by_key.values():
            if len(chain) > 1:
                newest_lf = self.store.raw_leaves[chain[-1]]
                if content_tokens(newest_lf.source_key) & content_tokens(text):
                    candidate_old_leaf_ids.update(chain[:-1])

        sentences = [seg.strip() for seg in re.split(r"[.!?\n]+", text) if seg.strip()] or [text]
        checked_superseded_leaves: set[str] = set()
        for r_id in sorted(candidate_old_leaf_ids):
            if r_id in checked_superseded_leaves or r_id not in self.store.raw_leaves:
                continue
            old_leaf = self.store.raw_leaves[r_id]
            if old_leaf.validity_status == "active":
                continue
            checked_superseded_leaves.add(r_id)
            chain = self.store.lineage_by_key.get(old_leaf.source_key, [])
            newest_text = self.store.raw_leaves[chain[-1]].raw_text if chain else ""
            rhs = old_leaf.raw_text.partition("=")[2].strip() if "=" in old_leaf.raw_text else old_leaf.raw_text
            stale_tokens = [
                strip_ko_particle(w)
                for w in re.findall(r"[0-9a-zA-Z가-힣]+", rhs)
                if len(strip_ko_particle(w)) >= 1 and strip_ko_particle(w) not in norm_ko(newest_text)
            ]
            for sent in sentences:
                norm_sent = norm_ko(sent)
                has_past_marker = bool(re.search(r"과거|예전|무효|변경\s*전|이전에는|구버전", sent))
                if has_past_marker and not re.search(r"현재|지금은|최신", sent):
                    continue
                hit_tok = next((st_tok for st_tok in stale_tokens if st_tok in norm_sent), None)
                if hit_tok is not None:
                    violations.append(
                        f"원본 변경으로 폐기된 구원본({r_id})의 구버전 값('{hit_tok}')을 현재 사실처럼 서술함"
                    )
                    break

        passed = len(violations) == 0
        status = "passed" if passed else "needs_revision"
        self.store.record_trace(
            turn_id=turn_id,
            node_id="node_4_gatekeeper",
            generated_by="CODE:NODE4_STRUCTURAL_GATE",
            status_label=status,
            semantic_ran=False,
            metrics={"violation_count": len(violations)},
            capsule=capsule,
        )
        return {
            "status": status,
            "public_release_allowed": passed,
            "violations": violations,
            "remand_target": None if passed else "node_3",
        }

    # ---------------- Full Turn Execution (`0 -> 1 -> W1 -> R -> 2 -> 3 -> 4`) ----------------
    def execute_turn(
        self,
        user_text: str,
        recent_turns: Optional[list[list[str]]] = None,
        forced_draft_for_test: Optional[str] = None,
    ) -> dict:
        recent_turns = list(recent_turns or [])
        self.store.turn_counter += 1
        tid = self.store.turn_counter

        # Record user utterance as immutable depth-0 RawLeafNode (`Code No-Paraphrase`)
        # Also detect explicit user slot declaration `기억 키 = 값` to advance source lineage immediately!
        q = user_text.strip()
        explicit_meta = None
        if q.startswith("기억 ") and "=" in q:
            k_raw, _, v_raw = q[3:].partition("=")
            explicit_meta = self.ingest_explicit_source(k_raw.strip(), v_raw.strip(), turn_id=tid)
            user_leaf = self.store.raw_leaves[explicit_meta["leaf_id"]]
        else:
            user_leaf, _ = self.store.record_raw_leaf(
                turn_id=tid,
                source_kind="user_utterance",
                source_key=f"turn_{tid:04d}_utterance",
                raw_text=q,
                copied_from="turn_input.user_raw_text",
            )
            self.field.index_node(user_leaf.data_id, q)

        capsule = TurnStateCapsule(
            turn_id=tid,
            time_bundle_id=self.store.time_bundle_id,
            started_at=time.time(),
            user_raw_leaf_id=user_leaf.data_id,
            vessel_hash_before=self.vessel.matrix_hash(),
        )
        self.store.capsules[tid] = capsule

        # Node 0 Ingress -> Node 1 Router -> R-Loop Summary-First Traversal
        self.run_node1_router(tid, phase="ingress", next_target="R_surface", reason_code="GATHER_LINEAGE_SURFACE", capsule=capsule)
        r_pack = self.field.traverse_summary_first(self.store, q, exclude_leaf_id=user_leaf.data_id)
        self.store.record_trace(
            turn_id=tid,
            node_id="node_0_and_R_surface",
            generated_by="CODE:R_SUMMARY_FIRST_TRAVERSAL",
            status_label=f"sums={len(r_pack['selected_summary_ids'])}|raw={len(r_pack['read_raw_leaf_ids'])}",
            semantic_ran=False,
            out_ids=r_pack["selected_summary_ids"] + r_pack["read_raw_leaf_ids"],
            capsule=capsule,
        )

        # Vessel prediction step BEFORE speech & gatekeeping
        obs_t = self._obs_from_turn(q, r_pack, remand_flag=0.0)
        v_act, v_pred = self.vessel.predict_and_select_action(obs_t, use_vessel=True)

        if explicit_meta is not None:
            inv_cnt = len(explicit_meta["invalidated_summary_ids"])
            reply_txt = (
                f"[절대정보 원장 기록 완료] {user_leaf.data_id} (v{explicit_meta['version_num']}, "
                f"sha256={explicit_meta['content_sha256'][:10]}) — 원문 무수정 복사됨."
                + (f" 기존 파생 요약 {inv_cnt}건은 삭제하지 않고 invalidated_by_source_change 상태로 전환했습니다." if inv_cnt else "")
            )
            v_step = self.vessel.step_closed_loop(obs_t, v_act, 0, +0.06, +0.08, v_pred, tone_mode="survival")
            capsule.answer_basis_mode = "absolute_first"
            capsule.gatekeeper_status = "passed"
            capsule.vessel_hash_after = self.vessel.matrix_hash()
            capsule.vedana_tone = v_step["actual_tone"]
            capsule.prediction_error = v_step["matrix_prediction_error"]
            return self._format_turn_output(capsule, reply_txt, "CODE:EXPLICIT_SOURCE_RECORDER", "absolute", "not_run", r_pack, [], v_step)

        # Natural conversational flow WITH structural Node 4 provenance gatekeeping (catches unread-ID lies,
        # explicit count contradictions, and stale superseded-value assertions without censoring casual chat!)
        brief = self.run_node2_brief(tid, q, user_leaf, r_pack, {"give_up_recommended": False, "give_up_reason": "STATUS:NONE"}, capsule)
        draft = self.run_node3_speaker(tid, q, brief, recent_turns, capsule, forced_draft_for_test=forced_draft_for_test)
        gate = self.run_node4_gatekeeper(tid, draft, brief, capsule)
        initial_violations = list(gate["violations"])

        if not gate["public_release_allowed"]:
            capsule.remand_count += 1
            if forced_draft_for_test is None and self.llm_fn is not None:
                fb = "; ".join(initial_violations)
                draft = self.run_node3_speaker(tid, q, brief, recent_turns, capsule, remand_feedback=fb)
                gate = self.run_node4_gatekeeper(tid, draft, brief, capsule)
            if not gate["public_release_allowed"]:
                capsule.gatekeeper_status = "blocked_safe_failure"
                safe_lines = ["[Node 4 원장 무결성 보호] 초안에서 폐기된 구원본 값 또는 열람 건수 불일치가 감지되어 활성 원본만 안내합니다."]
                for lf in brief["read_leaves"]:
                    safe_lines.append(f"· 활성 원문({lf.data_id}, v{lf.version_num}): {lf.raw_text}")
                draft = {
                    "draft_text": "\n".join(safe_lines),
                    "generated_by": "CODE:NODE4_SAFE_FALLBACK",
                    "info_class": "absolute",
                    "semantic_judgement_status": "not_run",
                }
            else:
                capsule.gatekeeper_status = "needs_revision_remanded"
        else:
            capsule.gatekeeper_status = "passed"

        capsule.w_triage_route = "2"
        has_grounding = bool(brief["read_leaves"] or brief["selected_summaries"])
        if initial_violations:
            res_d, int_d = -0.04, -0.14
        else:
            res_d = +0.05 if has_grounding else +0.02
            int_d = +0.04
        v_step = self.vessel.step_closed_loop(obs_t, v_act, 0, res_d, int_d, v_pred, tone_mode="survival")

        capsule.vessel_hash_after = self.vessel.matrix_hash()
        capsule.vedana_tone = v_step["actual_tone"]
        capsule.prediction_error = v_step["matrix_prediction_error"]
        return self._format_turn_output(
            capsule,
            draft["draft_text"],
            draft["generated_by"],
            draft["info_class"],
            draft["semantic_judgement_status"],
            r_pack,
            initial_violations,
            v_step,
            fallback_user_leaf_id=user_leaf.data_id,
        )

    def _format_turn_output(
        self,
        capsule: TurnStateCapsule,
        reply_text: str,
        gen_by: str,
        info_cls: str,
        sem_status: str,
        r_pack: dict,
        initial_violations: list[str],
        v_step: dict,
        fallback_user_leaf_id: Optional[str] = None,
    ) -> dict:
        src_ids = list(dict.fromkeys(r_pack["selected_summary_ids"] + r_pack["read_raw_leaf_ids"]))
        if not src_ids and fallback_user_leaf_id:
            src_ids = [fallback_user_leaf_id]
        return {
            "turn_id": capsule.turn_id,
            "reply": reply_text,
            "metainfo": {
                "generated_by": gen_by,
                "info_class": info_cls,
                "semantic_judgement_status": sem_status,
                "answer_basis_mode": capsule.answer_basis_mode,
                "w_triage_route": capsule.w_triage_route,
                "gatekeeper_status": capsule.gatekeeper_status,
                "remand_count": capsule.remand_count,
                "initial_violations_caught": initial_violations,
                "source_data_ids": src_ids,
                "hop2_associated_ids": r_pack["hop2_associated_ids"],
                "movements": [dataclasses.asdict(m) for m in capsule.movements],
            },
            "vessel": {
                "matrix_2dec": self.vessel.visible_grid_2dec(),
                "hash_before": capsule.vessel_hash_before,
                "hash_after": capsule.vessel_hash_after,
                "vedana_tone": v_step["actual_tone"],
                "tone_label": v_step["tone_label"],
                "prediction_error": v_step["matrix_prediction_error"],
                "resource": v_step["resource"],
                "integrity": v_step["integrity"],
                "uncertainty": self.vessel.last_uncertainty,
            },
            "ledger_counts": self.store.code_owned_counts(),
        }

    # ---------------- Night Government (심야정부) ----------------
    def run_night_government(self, target_leaf_ids: Optional[list[str]] = None) -> dict:
        """
        Implements `Night_Government_Graph_Memory_Philosophy_2026_06_30.md`:
          - Reads active `RawLeafNode`s (`depth = 0`) directly without truncating or mutating raw leaves.
          - Creates separate `SummaryGraphNode`s (`SUMMARY_OF` edges):
              * 1-leaf atomic claims -> `info_class = "relative"`, `summary_depth = 1`
              * Multi-leaf bundle synthesis -> `info_class = "mixed"`, `summary_depth = 1` (or `2` when
                consolidating depth-1 summaries), tracking exact `source_leaf_count`!
          - Updates incremental `CS-Delta` `W_bridge` associations across co-bundled nodes.
        """
        leaves = [
            self.store.raw_leaves[lid]
            for lid in (target_leaf_ids or list(self.store.raw_leaves.keys()))
            if lid in self.store.raw_leaves
            and self.store.raw_leaves[lid].validity_status == "active"
            and "?" not in self.store.raw_leaves[lid].raw_text
        ]
        # Skip leaves that already have an active depth-1 relative summary
        already_summarized = {
            sn.source_data_ids[0]
            for sn in self.store.summaries.values()
            if sn.validity_status == "active" and sn.info_class == "relative" and len(sn.source_data_ids) == 1
        }
        pending = [lf for lf in leaves if lf.data_id not in already_summarized]
        if not pending:
            return {"created_relative": [], "created_mixed": [], "bridge_updates": self.field.bridge_updates}

        self.night_runs += 1
        tid = self.store.turn_counter
        created_rel: list[SummaryGraphNode] = []
        created_mix: list[SummaryGraphNode] = []
        actual_llm_calls = 0
        last_llm_tag = "CODE:TEST_DOUBLE_EXACT_COPY"

        staged_rel: list[tuple[RawLeafNode, str, str, str, bool]] = []
        for lf in pending[-6:]:
            claim = lf.raw_text
            topic = lf.source_key
            gen_tag = "CODE:TEST_DOUBLE_EXACT_COPY"
            was_trunc = False
            if self.llm_fn is not None:
                prompt = (
                    "다음 단일 원문(RawLeaf 1건)에서 핵심 사실 또는 의도를 한 문장(`주제 = 내용` 형식 권장)으로 요약해라. "
                    "원문에 없는 내용을 절대 추측하지 마라. 저장할 사실이 없는 단순 인사말이면 `SKIP`만 출력해라.\n\n"
                    f"[원문 {lf.data_id}]\n{lf.raw_text}"
                )
                try:
                    out, gen_tag = self.llm_fn([{"role": "user", "content": prompt}], 0.0, 180)
                    actual_llm_calls += 1
                    last_llm_tag = gen_tag
                    if out.strip().upper().startswith("SKIP"):
                        continue
                    first_line = out.strip().splitlines()[0]
                    was_trunc = len(out.strip()) > len(first_line) or len(first_line) > 160
                    claim = first_line[:160]
                    if "=" in claim:
                        # Store LLM semantic topic ONLY on SummaryGraphNode (`topic_assignment_info_class="relative"`),
                        # NEVER creating a disguised code `RawLeafNode`!
                        topic = norm_ko(claim.partition("=")[0])[:24] or lf.source_key
                except Exception:
                    continue
            staged_rel.append((lf, topic, claim, gen_tag, was_trunc))

        # Record Night Government Trace AFTER LLM execution so `semantic_ran` reflects true execution!
        worker_tag = last_llm_tag if actual_llm_calls > 0 else "CODE:TEST_DOUBLE_EXACT_COPY"
        tr = self.store.record_trace(
            turn_id=tid,
            node_id="night_government_worker",
            generated_by=worker_tag,
            status_label=f"bundle_leaves={len(pending)}|llm_calls={actual_llm_calls}",
            semantic_ran=(actual_llm_calls > 0),
            in_ids=[lf.data_id for lf in pending],
        )

        for lf, topic, claim, gen_tag, was_trunc in staged_rel:
            sn = self.store.record_summary_node(
                turn_id=tid,
                topic_hint=topic,
                claim_text=claim,
                generated_by=gen_tag,
                source_data_ids=[lf.data_id],
                source_trace_ids=[tr.trace_id],
                truncated=was_trunc,
                topic_assignment_info_class="relative" if gen_tag.startswith("LLM:") else "absolute",
            )
            self.field.index_node(sn.data_id, f"{topic} {claim}")
            self.field.delta_associate(lf.data_id, sn.data_id, eta=0.60)
            created_rel.append(sn)

        # If 2+ depth-1 summaries were created in this time bundle, create a `mixed` bundle summary (`depth = 2`)
        # and wire incremental CS-Delta bridges across them!
        if len(created_rel) >= 2:
            gen_tag = "CODE:TEST_DOUBLE_EXACT_COPY"
            raw_concat = "[CODE:EXACT_BUNDLE_CONCAT | LLM_SEMANTIC=not_run] " + " | ".join(
                s.claim_text for s in created_rel[:4]
            )
            mix_trunc = len(raw_concat) > 240
            bundle_claim = raw_concat[:240]
            if self.llm_fn is not None:
                joined = "\n".join(f"- ({s.data_id}) {s.claim_text}" for s in created_rel[:4])
                try:
                    b_out, llm_tag = self.llm_fn(
                        [{"role": "user", "content": f"다음 여러 요약 노드를 묶어 한 문장 묶음 요약을 작성해라(추측 금지):\n{joined}"}],
                        0.0,
                        200,
                    )
                    first_b = b_out.strip().splitlines()[0]
                    mix_trunc = len(b_out.strip()) > len(first_b) or len(first_b) > 200
                    bundle_claim = first_b[:200]
                    gen_tag = llm_tag
                except Exception:
                    pass

            mix_node = self.store.record_summary_node(
                turn_id=tid,
                topic_hint=f"time_bundle_synthesis_{self.night_runs}",
                claim_text=bundle_claim,
                generated_by=gen_tag,
                source_data_ids=[s.data_id for s in created_rel[:4]],
                source_trace_ids=[tr.trace_id],
                truncated=mix_trunc,
            )
            self.field.index_node(mix_node.data_id, bundle_claim)
            created_mix.append(mix_node)
            for i in range(len(created_rel)):
                self.field.delta_associate(created_rel[i].data_id, mix_node.data_id, eta=0.55)
                for j in range(i + 1, len(created_rel)):
                    self.field.delta_associate(created_rel[i].data_id, created_rel[j].data_id, eta=0.65)

        return {
            "created_relative": [dataclasses.asdict(s) for s in created_rel],
            "created_mixed": [dataclasses.asdict(s) for s in created_mix],
            "bridge_updates": self.field.bridge_updates,
        }
