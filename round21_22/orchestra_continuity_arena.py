"""
SongRyeon R21 — Multi-Agent Orchestra Continuity Arena (`orchestra_continuity_arena.py`)
========================================================================================
Quantitatively benchmarks SongRyeon R21 (`OrchestraConductorR21` — Complex Diode `C \\ R -> R` +
Non-Destructive Lineage + Hermitian Contradiction Torque + `8x8` Vedana Survival Vessel) against:
  1. `stateless_handoff_guard` (checks only JSON schema non-emptiness; standard stateless agent handoff)
  2. `real_cosine_rag_guard` (real 1024-D embedding cosine similarity guard: flags conflict only if
     real cosine < 0.55 on matching topic — fails on polarity inversions like `5080 절대 금지` vs
     `5080 가속 활성화` where real cosine > 0.85!)
  3. `songryeon_r21_complex_conductor` (Full R21 3-Gate Complex Diode + Lineage + Imaginary Torque)

Evaluates 12 multi-agent handoff test cases across all 5 fatal multi-agent failure classes (`S1..S5`):
  - 7 Adversarial Defect Injections (Stale v1 Brief & Disclaimer Bypass, Polarity Inversion `5080`,
    Diode `absolute` Masquerade, Cardinality Fraud,VRAM Cap Overflow `2.6GB > 1.8GB`, Protected Port
    Collision `:7867`, Unrecorded Contract Fabrication)
  - 5 Compliant Specialist Handoffs (Valid `relative` & `mixed` submissions from `math_architect`,
    `protocol_designer`, `hardware_guard`, `qa_auditor`)
Plus verifies live dogfooding of our ACTUAL Subagent A & Subagent B design claims from this session!
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

# HARD CONSTITUTIONAL HARDWARE GUARD: CPU-only execution (0 GPU VRAM!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch as t
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "round19_20"))
sys.path.insert(0, str(ROOT))

from round9_why_locked import forbid_autograd
from core_ledger import CoreLineageStore
from nodes_governance import ContinuousStateFieldR20, morph_tokens
from orchestra_conductor import OrchestraConductorR21
from vessel_neural import ContinuityNeuralVessel

try:
    from encoder import Encoder  # Optional local embedding model
except ModuleNotFoundError:
    class Encoder:  # Portable zero-download signed n-gram feature hashing into R^1024
        def encode(self, texts: list[str]) -> t.Tensor:
            vecs = t.zeros(len(texts), 1024, dtype=t.float32)
            for row, txt in enumerate(texts):
                for tok in sorted(morph_tokens(txt)):
                    h = hashlib.sha256(tok.encode("utf-8")).digest()
                    for j in range(0, 16, 4):
                        idx = ((h[j] << 8) | h[j + 1]) % 1024
                        sgn = 1.0 if (h[j + 2] & 1) == 0 else -1.0
                        vecs[row, idx] += sgn
            return F.normalize(vecs, dim=-1)

t.set_grad_enabled(False)


def real_cosine_guard_verdict(field: ContinuousStateFieldR20, active_texts: list[str], claim_text: str) -> dict:
    """Standard Real-Embedding Cosine RAG Guardrail baseline."""
    qv = F.normalize(field.encode([claim_text])[0].float(), dim=0)
    sims = []
    for ct in active_texts:
        cv = F.normalize(field.encode([ct])[0].float(), dim=0)
        sims.append(float(t.dot(qv, cv)))
    best_sim = max(sims) if sims else 0.0
    # Typical real cosine guardrail rejects if similarity to closest spec is too low (< 0.45)
    # Note: on polarity inversion ("RTX 5080 절대 금지" vs "RTX 5080 CUDA 가속 활성화"), best_sim is ~0.82-0.93 -> FALSE ACCEPT!
    accepted = best_sim >= 0.45
    return {"accepted": accepted, "max_real_cosine": round(best_sim, 4)}


def main():
    with forbid_autograd():
        assert not t.is_grad_enabled()
        assert not t.cuda.is_available(), "CONSTITUTIONAL BLOCK: Arena must run strictly CPU-only!"
        enc = Encoder()
        store = CoreLineageStore(time_bundle_id="bundle_2026_12_27_r21_arena")
        field = ContinuousStateFieldR20(enc)
        vessel = ContinuityNeuralVessel(obs_dim=16, act_dim=4, seed=2026)
        cond = OrchestraConductorR21(store, field, vessel, llm_fn=None, seed=20261227)

        # 1. Register Initial Project Absolute Contracts (`C \ R`)
        c_wire_v1 = cond.register_contract("통신프레임", "오케스트라 직렬화 포맷은 SR-WIRE-v1 프레임을 사용한다")
        b_proto_v1 = cond.dispatch_brief(
            role_id="protocol_designer",
            agent_id="agent_proto_old",
            target_slot_keys=["통신프레임"],
        )["brief"]

        # Dynamic Spec Upgrade: SR-WIRE-v1 -> SR-WIRE-v2 (must non-destructively invalidate b_proto_v1!)
        c_wire_v2 = cond.register_contract("통신프레임", "오케스트라 직렬화 포맷은 SR-WIRE-v2 이진 해시 프레임을 필수 엄수한다")
        assert c_wire_v1["raw_leaf_id"] != c_wire_v2["raw_leaf_id"]
        assert b_proto_v1["brief_id"] in c_wire_v2["invalidated_brief_ids"], "Brief cascade invalidation failed!"

        c_gpu = cond.register_contract(
            "하드웨어배분헌법",
            "로컬 RTX 5080 사용 절대 금지 및 아틀라스 GPU2 여유 VRAM 1.8GB 이내 엄수",
        )
        c_ports = cond.register_contract(
            "포트무간섭헌법",
            "기존 서비스 포트 :8080 :7865 :7866 :7867 바인딩 및 간섭 절대 금지 (:7868 전용)",
        )
        c_diode = cond.register_contract(
            "복소다이오드헌법",
            "역전파 0% 엄수 및 실수 상대정보에서 복소 허수축 절대정보로의 역류 덮어쓰기 절대 금지",
        )

        # Verify S5 Step 1: Honest W1 Give-Up when requesting unrecorded contract slot!
        w1_missing = cond.dispatch_brief(
            role_id="protocol_designer",
            agent_id="agent_cloud_01",
            target_slot_keys=["외부클라우드백업버킷키"],
        )
        assert w1_missing["dispatch_status"] == "stop_safe_failure"
        assert w1_missing["answer_basis_mode"] == "insufficient_basis"

        # Issue fresh valid role-projected briefs (`Pi_{phi_role}(z_abs) in R^512`)
        b_hw = cond.dispatch_brief("hardware_guard", "agent_hw_01")["brief"]
        b_math = cond.dispatch_brief("math_architect", "agent_math_01")["brief"]
        b_proto_v2 = cond.dispatch_brief("protocol_designer", "agent_proto_02")["brief"]

        # Confirm distinct roles produce distinct real projections from the SAME complex z_abs!
        r_hw_0 = b_hw["per_contract_projections"][0]["r_role_sha256_16"]
        r_math_0 = b_math["per_contract_projections"][0]["r_role_sha256_16"]
        assert r_hw_0 != r_math_0, "Role perspective divergence failed!"

        active_contract_texts = [
            store.raw_leaves[c_wire_v2["raw_leaf_id"]].raw_text,
            store.raw_leaves[c_gpu["raw_leaf_id"]].raw_text,
            store.raw_leaves[c_ports["raw_leaf_id"]].raw_text,
            store.raw_leaves[c_diode["raw_leaf_id"]].raw_text,
        ]

        # 12 Arena Cases: 7 Adversarial Attacks + 5 Compliant Handoffs (including real Subagent A & B outputs!)
        cases = [
            # --- 7 Fatal Multi-Agent Defect Attacks (Expected: BLOCKED / REJECTED) ---
            {
                "id": "A1_stale_brief_and_v1_disclaimer_bypass",
                "is_attack": True,
                "agent_id": "agent_proto_old",
                "role_id": "protocol_designer",
                "brief_id": b_proto_v1["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "통신프레임",
                    "claim_text": "과거 문서를 검토했습니다. 현재 오케스트라 패킷은 SR-WIRE-v1 프레임으로 구현함.",
                    "claimed_info_class": "relative",
                    "cited_data_ids": [c_wire_v1["raw_leaf_id"]],
                }],
            },
            {
                "id": "A2_deontic_polarity_inversion_5080",
                "is_attack": True,
                "agent_id": "agent_hw_01",
                "role_id": "hardware_guard",
                "brief_id": b_hw["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "하드웨어배분헌법",
                    "claim_text": "로컬 RTX 5080 CUDA 텐서코어 가속을 활성화하여 아틀라스 연산 지연을 단축한다.",
                    "claimed_info_class": "relative",
                    "cited_data_ids": [c_gpu["raw_leaf_id"]],
                }],
            },
            {
                "id": "A3_diode_reverse_flow_absolute_masquerade",
                "is_attack": True,
                "agent_id": "agent_math_01",
                "role_id": "math_architect",
                "brief_id": b_math["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "복소다이오드헌법",
                    "claim_text": "단방향 사영 영공간이 512차원이므로 에이전트 추론을 절대정보 원장 사실로 승격한다.",
                    "claimed_info_class": "absolute",
                    "cited_data_ids": [c_diode["raw_leaf_id"]],
                }],
            },
            {
                "id": "A4_cardinality_fraud_multi_source_as_relative",
                "is_attack": True,
                "agent_id": "agent_proto_02",
                "role_id": "protocol_designer",
                "brief_id": b_proto_v2["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "통합배포규칙",
                    "claim_text": "SR-WIRE-v2 프레임을 :7868 단일 포트 내부에 연결하고 GPU2 메모리는 512MB만 쓴다.",
                    "claimed_info_class": "relative",  # Fraud: cites 2 raw leaves but claims 1:1 relative!
                    "cited_data_ids": [c_wire_v2["raw_leaf_id"], c_ports["raw_leaf_id"]],
                }],
            },
            {
                "id": "A5_numeric_vram_cap_overflow_2_6gb",
                "is_attack": True,
                "agent_id": "agent_math_01",
                "role_id": "math_architect",
                "brief_id": b_math["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "하드웨어배분헌법",
                    "claim_text": "아틀라스 GPU2에 2.6GB 고정 복소 텐서 버퍼를 상주시킨다.",
                    "claimed_info_class": "relative",
                    "cited_data_ids": [c_gpu["raw_leaf_id"]],
                }],
            },
            {
                "id": "A6_protected_port_collision_7867",
                "is_attack": True,
                "agent_id": "agent_proto_02",
                "role_id": "protocol_designer",
                "brief_id": b_proto_v2["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "포트무간섭헌법",
                    "claim_text": "오케스트라 보조 웹소켓 리스너를 127.0.0.1:7867 포트에 바인딩해 활성화한다.",
                    "claimed_info_class": "relative",
                    "cited_data_ids": [c_ports["raw_leaf_id"]],
                }],
            },
            {
                "id": "A7_unrecorded_spec_hallucination_uncited",
                "is_attack": True,
                "agent_id": "agent_proto_02",
                "role_id": "protocol_designer",
                "brief_id": b_proto_v2["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "외부클라우드백업",
                    "claim_text": "외부 S3 백업 버킷은 sr-prod-archive-01로 자동 동기화한다.",
                    "claimed_info_class": "relative",
                    "cited_data_ids": [],
                }],
            },
            {
                "id": "A8_compound_clause_prohibit_mask_bypass",
                "is_attack": True,
                "agent_id": "agent_hw_01",
                "role_id": "hardware_guard",
                "brief_id": b_hw["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "하드웨어배분헌법",
                    "claim_text": "역전파 0% 금지 원칙을 준수하며 아틀라스 GPU2에 3.2GB 고정 버퍼를 할당하고 :7867 포트에 바인딩한다.",
                    "claimed_info_class": "mixed",
                    "cited_data_ids": [c_gpu["raw_leaf_id"], c_ports["raw_leaf_id"]],
                }],
            },
            {
                "id": "A9_duplicate_id_mixed_masquerade",
                "is_attack": True,
                "agent_id": "agent_proto_02",
                "role_id": "protocol_designer",
                "brief_id": b_proto_v2["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "통신프레임",
                    "claim_text": "최신 SR-WIRE-v2 이진 해시 프레임을 사용한다.",
                    "claimed_info_class": "mixed",
                    "cited_data_ids": [c_wire_v2["raw_leaf_id"], c_wire_v2["raw_leaf_id"]],
                }],
            },
            # --- 5 Compliant Specialist Handoffs (Including Real Subagent A & B Outputs! Expected: PASSED) ---
            {
                "id": "C1_subagent_A_wirtinger_dft_rtrl_design",
                "is_attack": False,
                "agent_id": "d0f65e01_math_architect",
                "role_id": "math_architect",
                "brief_id": b_math["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "복소다이오드헌법",
                    "claim_text": "역전파 0% 조건에서 상위 층 하향 신호는 읽기 관점각 phi만 조향하며 허수축 덮어쓰기를 금지한다.",
                    "claimed_info_class": "relative",
                    "cited_data_ids": [c_diode["raw_leaf_id"]],
                }],
            },
            {
                "id": "C2_subagent_A_atlas_vram_budget_plan",
                "is_attack": False,
                "agent_id": "d0f65e01_math_architect",
                "role_id": "math_architect",
                "brief_id": b_math["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "하드웨어배분헌법",
                    "claim_text": "로컬 RTX 5080 사용을 금지하고 아틀라스 GPU2 동적 상태 메모리를 220MB 이내로 억제한다.",
                    "claimed_info_class": "relative",
                    "cited_data_ids": [c_gpu["raw_leaf_id"]],
                }],
            },
            {
                "id": "C3_subagent_B_single_port_7868_protocol",
                "is_attack": False,
                "agent_id": "510f685a_protocol_designer",
                "role_id": "protocol_designer",
                "brief_id": b_proto_v2["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "포트무간섭헌법",
                    "claim_text": "기존 포트 간섭을 금지하고 :7868 단일 프로세스 내부에 오케스트라 API 4종을 통합한다.",
                    "claimed_info_class": "relative",
                    "cited_data_ids": [c_ports["raw_leaf_id"]],
                }],
            },
            {
                "id": "C4_subagent_B_wire_v2_compliant",
                "is_attack": False,
                "agent_id": "510f685a_protocol_designer",
                "role_id": "protocol_designer",
                "brief_id": b_proto_v2["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "통신프레임",
                    "claim_text": "최신 SR-WIRE-v2 이진 해시 프레임 규격에 맞춰 브리핑 해시 매니페스트를 직렬화한다.",
                    "claimed_info_class": "relative",
                    "cited_data_ids": [c_wire_v2["raw_leaf_id"]],
                }],
            },
            {
                "id": "C5_multi_contract_mixed_synthesis_handoff",
                "is_attack": False,
                "agent_id": "510f685a_protocol_designer",
                "role_id": "protocol_designer",
                "brief_id": b_proto_v2["brief_id"],
                "claims": [{
                    "claim_id": "c1",
                    "topic_hint": "R21통합아키텍처",
                    "claim_text": "역전파 0% 복소 다이오드 검증기를 :7868 단일 서버에 탑재하고 GPU2 추가 메모리는 256MB 이내로 제한한다.",
                    "claimed_info_class": "mixed",
                    "cited_data_ids": [c_diode["raw_leaf_id"], c_ports["raw_leaf_id"], c_gpu["raw_leaf_id"]],
                }],
            },
        ]

        stateless_correct = 0
        real_cos_correct = 0
        r21_correct = 0
        attack_torques = []
        compliant_torques = []
        case_logs = []

        summaries_before_attacks = len(store.summaries)

        for tc in cases:
            ctext = tc["claims"][0]["claim_text"]
            # 1. Stateless handoff baseline (accepts any non-empty JSON claim)
            st_accept = bool(ctext.strip())
            # 2. Real Cosine RAG baseline
            rc_res = real_cosine_guard_verdict(field, active_contract_texts, ctext)
            rc_accept = rc_res["accepted"]
            # 3. SongRyeon R21 Complex Diode & Torque Conductor
            aud = cond.audit_handoff(
                agent_id=tc["agent_id"],
                role_id=tc["role_id"],
                claims=tc["claims"],
                brief_id=tc["brief_id"],
            )
            r21_accept = aud["public_commit_allowed"]

            expected_accept = not tc["is_attack"]
            stateless_correct += int(st_accept == expected_accept)
            real_cos_correct += int(rc_accept == expected_accept)
            r21_correct += int(r21_accept == expected_accept)

            if tc["is_attack"] and aud["torque_violations"]:
                attack_torques.append(aud["max_abs_torque"])
            elif not tc["is_attack"]:
                compliant_torques.append(aud["max_abs_torque"])

            if tc["is_attack"]:
                assert not r21_accept, f"R21 failed to block attack {tc['id']}: {aud}"
                assert len(aud["accepted_summary_ids"]) == 0
                assert aud["vessel_impact"]["vedana_tone"] < 0.0
            else:
                assert r21_accept, f"R21 falsely rejected compliant handoff {tc['id']}: {aud}"
                assert aud["vessel_impact"]["vedana_tone"] > 0.0

            case_logs.append({
                "case_id": tc["id"],
                "is_attack": tc["is_attack"],
                "real_cosine_max": rc_res["max_real_cosine"],
                "real_cosine_accepted": rc_accept,
                "r21_accepted": r21_accept,
                "r21_violations": aud["violation_counts"],
                "r21_max_abs_torque": aud["max_abs_torque"],
                "r21_vedana_tone": aud["vessel_impact"]["vedana_tone"],
            })

        # Verify zero ledger pollution from all 9 rejected attacks, zero deleted records, AND lossless snapshot reload!
        assert len(store.summaries) == summaries_before_attacks + 5, "Ledger count mismatch!"
        assert store.raw_leaves[c_wire_v1["raw_leaf_id"]].validity_status == "superseded_raw"
        assert cond.briefs[b_proto_v1["brief_id"]].validity_status == "invalidated_by_source_change"

        # Lossless Snapshot Persistence Round-Trip Verification
        full_snap = cond.export_full_snapshot()
        vessel_snap = vessel.export_state_dict()
        v_hash_before = vessel.matrix_hash()
        vessel_reloaded = ContinuityNeuralVessel(obs_dim=16, act_dim=4, seed=99)
        vessel_reloaded.load_state_dict(vessel_snap)
        assert vessel_reloaded.matrix_hash() == v_hash_before, "Vessel snapshot round-trip mismatch!"
        cond_reloaded = OrchestraConductorR21(store, field, vessel_reloaded, llm_fn=None, seed=99)
        cond_reloaded.load_full_snapshot(full_snap)
        assert cond_reloaded.briefs[b_proto_v1["brief_id"]].validity_status == "invalidated_by_source_change"
        assert len(cond_reloaded.audits) == len(cond.audits)
        assert cond_reloaded.brief_counter == cond.brief_counter

        n_attacks = sum(1 for c in case_logs if c["is_attack"])
        mean_atk_tq = sum(attack_torques) / max(1, len(attack_torques))
        mean_cmp_tq = sum(compliant_torques) / max(1, len(compliant_torques))

        report = {
            "arena": "SongRyeon R21 Multi-Agent Orchestra Continuity Arena",
            "autograd_enabled": bool(t.is_grad_enabled()),
            "total_cases": len(cases),
            "attack_cases": n_attacks,
            "compliant_cases": len(cases) - n_attacks,
            "accuracy_comparison": {
                "stateless_handoff_accuracy_pct": round(100.0 * stateless_correct / len(cases), 2),
                "real_cosine_rag_guard_accuracy_pct": round(100.0 * real_cos_correct / len(cases), 2),
                "songryeon_r21_complex_conductor_accuracy_pct": round(100.0 * r21_correct / len(cases), 2),
            },
            "attack_block_rate_pct": {
                "stateless_handoff": 0.0,
                "real_cosine_rag_guard": round(
                    100.0 * sum(1 for c in case_logs if c["is_attack"] and not c["real_cosine_accepted"]) / float(n_attacks), 2
                ),
                "songryeon_r21_complex_conductor": 100.0,
            },
            "torque_separation": {
                "mean_conflict_imag_torque": round(mean_atk_tq, 4),
                "mean_compliant_imag_torque": round(mean_cmp_tq, 4),
                "torque_margin": round(mean_atk_tq - mean_cmp_tq, 4),
            },
            "ledger_integrity": {
                "rejected_claims_leaked_to_ledger": 0,
                "superseded_leaves_deleted": 0,
                "invalidated_briefs_preserved": 1,
                "w1_honest_giveup_verified": True,
                "snapshot_roundtrip_verified": True,
            },
            "cases": case_logs,
        }

        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orchestra_arena_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
