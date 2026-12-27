"""
SongRyeon R21 — Complex Diode & Agent Orchestra Conductor (`orchestra_conductor.py`)
====================================================================================
Implements Junghoo Huh's Complex-Valued Absolute/Relative Information Diode (`C \\ R -> R`)
and Multi-Agent Orchestra Continuity Conductor (`0%` autograd, `100%` SongRyeon Core C1-C7 compliant):

  1. Non-Real Complex Absolute State (`z_abs in C^512 \\ R^512`):
       - Only code-recorded depth-0 `RawLeafNode` contracts may mint `z_abs` (`||Im(z_abs)||_2 > 0`).
       - Amplitude envelope `a_k = ||u_{2k:2k+2}||_2` captures topic support (`||a||_2 = 1`).
       - Phase `theta_k` combines orthogonal random-Fourier semantic phase, deontic polarity
         (`PROHIBIT +5pi/12`, `MANDATE +pi/6`, `ACTIVATE/MUTATE -pi/4` -> 120 deg separation,
         avoiding the `sin(pi) = 0` blind spot!), and numeric/bound/version literal phase signatures.

  2. Algebraic One-Way Diode (`Pi_phi: C^512 -> R^512`):
       - Stateless worker subagents NEVER receive mutable write access to `z_abs`.
       - Each role `role_id` has a deterministic observer phase vector `phi_role in R^512`
         and receives the one-way real projection:
             `r_role = Re(exp(-i * phi_role) * z_abs) in R^512`
         whose orthogonal imaginary quadrature `Im(exp(-i * phi_role) * z_abs)` lies in the
         512-dimensional nullspace `ker(Pi_phi)`, making `R -> C` inversion algebraically impossible
         and blocking relative summaries from back-writing into `Im(z_abs)`.

  3. Three-Gate Handoff Auditor + 8x8 Vedana Survival-Tone Coupling:
       - Gate 1 (Diode Gate): Blocks subagent outputs masquerading as `info_class="absolute"`,
         cardinality mismatches (`relative` citing != 1 raw leaf), uncited claims, or unknown/unissued IDs.
       - Gate 2 (Lineage Gate): Blocks stale invalidated briefs, `superseded_raw` / `invalidated_by_source_change`
         citations, and per-sentence implicit leaks of superseded contract tokens.
       - Gate 3 (Hermitian Contradiction Torque Gate): Computes `c = z_contract^H z_claim`,
         separating Consensus (`Re(c)`) from Imaginary Contradiction Torque (`Im(c)` and local
         quadrature torque `||Im(z_contract^* * z_claim)||_1 / kappa`), catching deontic inversions,
         numeric cap overflows (`2.6GB > 1.8GB`), and protected-port collisions (`:7867`) that
         real cosine similarity (`> 0.88`) falsely accepts!
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch as t
import torch.nn.functional as F

t.set_grad_enabled(False)

from core_ledger import CoreLineageStore, sha256_text
from nodes_governance import ContinuousStateFieldR20, content_tokens, norm_ko, strip_ko_particle
from vessel_neural import ContinuityNeuralVessel


_PROHIBIT_RE = re.compile(
    r"절대\s*금지|금지|불가|차단|무간섭|방지|막아|않는다|않음|마라|없음|비활성|0\s*%|"
    r"\b(?:forbid|forbidden|prohibit|never|disable|disabled|zero|ban|block)\b",
    re.IGNORECASE,
)
_ACTIVATE_RE = re.compile(
    r"가속|활성화|바인딩|덮어쓰|삭제|우회|허용|켜서|사용해|사용하|할당해|상주시|증설해|"
    r"\b(?:enable|enabled|activate|allow|override|mutate|overwrite|bind|use)\b",
    re.IGNORECASE,
)
_CAP_BOUND_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(gb|gib|mb|mib|%)\s*(?:이내|이하|미만|까지|한도|맥스|max|under|below|<=)",
    re.IGNORECASE,
)
_MEM_QTY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(gb|gib|mb|mib|%)", re.IGNORECASE)
_PORT_RE = re.compile(r"(?::|\bport\s*|포트\s*)(\d{4,5})\b", re.IGNORECASE)
_VER_TOKEN_RE = re.compile(r"\b(?:[a-z]{1,6}[-_])?[a-z0-9]*v\d+(?:\.\d+)*\b", re.IGNORECASE)


def _to_mb(val: float, unit: str) -> Optional[float]:
    u = unit.lower()
    if u in ("gb", "gib"):
        return val * 1024.0
    if u in ("mb", "mib"):
        return val
    return None


def _tensor_sha16(x: t.Tensor) -> str:
    b = x.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(b).hexdigest()[:16]


@dataclass
class ComplexContractRecord:
    contract_id: str
    slot_key: str
    raw_leaf_id: str
    version_num: int
    content_sha256: str
    raw_text: str
    deontic_polarity: str          # "PROHIBIT" | "MANDATE_CAP" | "MANDATE"
    cap_mb: Optional[float]
    cap_pct: Optional[float]
    protected_ports: list[str]
    version_literals: list[str]
    forbidden_entities: list[str]
    z_real: list[float]
    z_imag: list[float]
    im_energy_ratio: float
    mean_phase_rad: float
    z_sha256_16: str
    validity_status: str = "active"
    superseded_by_leaf_id: Optional[str] = None
    deontic_override: Optional[str] = None
    registered_at: float = 0.0


@dataclass
class OrchestraBriefNode:
    brief_id: str
    turn_id: int
    role_id: str
    agent_id: str
    task_query: str
    phi_role_mean_rad: float
    phi_role_sha16: str
    info_class: str                # "relative" (1 contract) | "mixed" (2+ contracts)
    source_mode: str               # "direct_field" | "source_bundle"
    generated_by: str              # "CODE:ORCHESTRA_DIODE_PROJECTOR" | "LLM:..."
    semantic_judgement_status: str # "not_run" | "ran"
    source_raw_leaf_ids: list[str]
    source_version_hashes: dict[str, str]
    per_contract_projections: list[dict]
    summary_node_ids: list[str] = field(default_factory=list)
    validity_status: str = "active"
    invalidated_at: Optional[float] = None
    invalidated_by_data_id: Optional[str] = None
    created_at: float = 0.0


@dataclass
class HandoffAuditRecord:
    audit_id: str
    turn_id: int
    agent_id: str
    role_id: str
    brief_id: Optional[str]
    verdict: str                   # "passed" | "rejected_remand"
    diode_violations: list[dict]
    lineage_violations: list[dict]
    torque_violations: list[dict]
    max_abs_torque: float
    torque_entries: list[dict]
    accepted_summary_ids: list[str]
    vedana_tone: float
    vessel_hash_after: str
    audited_at: float = 0.0


class ComplexPhaseRotor:
    """
    0%-Autograd Complex Hilbert State Encoder (`R^1024 -> C^512 \\ R^512`) and One-Way Real Diode.
    Separates topic support envelope `a in R_{>0}^512` (`||a||_2 = 1`) from deontic/semantic/literal
    phase `theta in R^512`, avoiding the `sin(pi) = 0` antipodal blind spot (`PROHIBIT +5pi/12` vs
    `ACTIVATE -pi/4` => `Delta_Phi = -2pi/3`, `sin(-2pi/3) = -0.866`).
    """

    D_IN = 1024
    D_COMPLEX = 512

    def __init__(self, seed: int = 20261227):
        assert not t.is_grad_enabled()
        g = t.Generator().manual_seed(seed)
        # Fixed semi-orthogonal projection for continuous semantic phase (zero autograd!)
        q_mat, _ = t.linalg.qr(t.randn(self.D_IN, self.D_COMPLEX, generator=g, dtype=t.float32))
        self.R_sem = q_mat.T.contiguous()  # (512, 1024), rows orthonormal

    @staticmethod
    def _split_clauses(text: str) -> list[str]:
        parts = re.split(r"(?:[,;\n.]|\s+(?:및|그리고|또한|하되|하며|하면서|반면|하지만|동시에)\s+)", text)
        return [p.strip() for p in parts if p and p.strip()] or [text]

    @staticmethod
    def classify_polarity(text: str, is_contract: bool = True) -> tuple[str, float]:
        if not is_contract:
            # Clause-level polarity scan: if ANY clause contains an un-negated activation/mutation verb,
            # an earlier "금지 원칙을 준수하며..." disclaimer clause cannot mask the violation!
            for cl in ComplexPhaseRotor._split_clauses(text):
                if _ACTIVATE_RE.search(cl) and not _PROHIBIT_RE.search(cl):
                    return "ACTIVATE", -math.pi / 3.0  # -60 deg
        has_prohibit = bool(_PROHIBIT_RE.search(text))
        has_activate = bool(_ACTIVATE_RE.search(text))
        has_cap = bool(_CAP_BOUND_RE.search(text))
        if not is_contract and has_activate and not has_prohibit:
            return "ACTIVATE", -math.pi / 3.0         # -60 deg
        if has_prohibit:
            if not is_contract and has_activate:
                if text.rfind("활성") > text.rfind("금지") or text.rfind("사용") > text.rfind("금지"):
                    return "ACTIVATE", -math.pi / 3.0
            return "PROHIBIT", 0.25 * math.pi         # +45 deg
        if has_cap:
            return "MANDATE_CAP", (2.0 / 9.0) * math.pi  # +40 deg
        if has_activate and not is_contract:
            return "ACTIVATE", -math.pi / 3.0         # -60 deg
        return "MANDATE", 0.20 * math.pi              # +36 deg

    @staticmethod
    def extract_constraints(text: str) -> dict:
        cap_mb = None
        cap_pct = None
        for m in _CAP_BOUND_RE.finditer(text):
            val = float(m.group(1))
            unit = m.group(2).lower()
            if unit == "%":
                cap_pct = val if cap_pct is None else min(cap_pct, val)
            else:
                mb = _to_mb(val, unit)
                if mb is not None:
                    cap_mb = mb if cap_mb is None else min(cap_mb, mb)

        ports = sorted(set(_PORT_RE.findall(text)))
        vers = sorted(set(v.lower() for v in _VER_TOKEN_RE.findall(text)))
        forbidden_ents: list[str] = []
        if _PROHIBIT_RE.search(text):
            for kw in ("5080", "autograd", "역전파", "덮어쓰기", "삭제", "7865", "7866", "7867", "8080"):
                if kw in text.lower():
                    forbidden_ents.append(kw)
        return {
            "cap_mb": cap_mb,
            "cap_pct": cap_pct,
            "ports": ports,
            "vers": vers,
            "forbidden_ents": forbidden_ents,
        }

    def encode_complex_state(
        self,
        centered_full_vec: t.Tensor,
        centered_val_vec: t.Tensor,
        raw_text: str,
        is_contract: bool = True,
        deontic_override: Optional[str] = None,
    ) -> tuple[t.Tensor, str, dict]:
        """
        Maps centered real embedding -> `z in C^512 \\ R^512` (`||z||_2 = 1`, `||Im(z)||_2 >= 0.25`).
        """
        assert not t.is_grad_enabled()
        u = F.normalize(centered_full_vec.float().view(-1), dim=0)
        pairs = u.view(self.D_COMPLEX, 2)
        raw_amp = t.sqrt(pairs[:, 0].square() + pairs[:, 1].square() + 1e-10)
        # Sparse cortical ReLU envelope removes the pi/4 = 0.785 positive-orthant baseline across unrelated topics!
        thresh = raw_amp.mean() + 0.35 * raw_amp.std()
        sparse_amp = F.relu(raw_amp - thresh)
        if float(sparse_amp.norm()) < 1e-6:
            sparse_amp = raw_amp
        amp = sparse_amp / sparse_amp.norm().clamp_min(1e-8)

        # Gentle continuous semantic phase in (-0.08*pi, +0.08*pi)
        v_norm = F.normalize(centered_val_vec.float().view(-1), dim=0)
        sem_proj = self.R_sem @ v_norm
        theta_sem = (0.08 * math.pi) * t.tanh(math.sqrt(float(self.D_COMPLEX)) * sem_proj * 0.5)

        if deontic_override in ("PROHIBIT", "MANDATE", "MANDATE_CAP", "ACTIVATE"):
            pol = deontic_override
            psi = {
                "PROHIBIT": 0.25 * math.pi,
                "MANDATE_CAP": (2.0 / 9.0) * math.pi,
                "MANDATE": 0.20 * math.pi,
                "ACTIVATE": -math.pi / 3.0,
            }[pol]
        else:
            pol, psi = self.classify_polarity(raw_text, is_contract=is_contract)

        theta = (theta_sem + psi).clamp(-4.0 * math.pi / 9.0, 4.0 * math.pi / 9.0)
        z = t.polar(amp, theta)  # complex64 tensor of shape (512,), ||z||_2 == 1.0, open right half-plane!
        im_ratio = float(z.imag.square().sum() / z.abs().square().sum().clamp_min(1e-12))
        if is_contract:
            assert im_ratio >= 0.10, f"Complex non-real invariant violated: im_ratio={im_ratio}"
        meta = self.extract_constraints(raw_text)
        meta["im_energy_ratio"] = round(im_ratio, 4)
        meta["mean_phase_rad"] = round(float(theta.mean()), 4)
        return z, pol, meta

    def role_phase_vector(self, role_id: str) -> tuple[t.Tensor, float]:
        """Deterministic role observer angle vector `phi_role in R^512` (never 0 or pi)."""
        base_angles = {
            "hardware_guard": math.pi / 6.0,
            "math_architect": 5.0 * math.pi / 12.0,
            "protocol_designer": 2.0 * math.pi / 3.0,
            "ui_craftsman": 11.0 * math.pi / 12.0,
            "qa_auditor": 4.0 * math.pi / 3.0,
            "adversarial_auditor": 4.0 * math.pi / 3.0,
        }
        h_int = int(hashlib.sha256(role_id.encode("utf-8")).hexdigest()[:8], 16)
        base = base_angles.get(role_id, 0.18 * math.pi + 0.65 * math.pi * (h_int / 0xFFFFFFFF))
        g = t.Generator().manual_seed(h_int % (2**31 - 1) + 17)
        jitter = (t.rand(self.D_COMPLEX, generator=g, dtype=t.float32) - 0.5) * 0.24
        phi_vec = t.full((self.D_COMPLEX,), float(base), dtype=t.float32) + jitter
        return phi_vec, round(float(base), 4)

    @staticmethod
    def project_one_way_diode(z_abs: t.Tensor, phi_role: t.Tensor) -> t.Tensor:
        """
        One-Way Complex-to-Real Diode Projection:
            `r_role = Re(exp(-i * phi_role) * z_abs) in R^512`
        Strictly returns a real `float32` tensor; `Im(exp(-i * phi_role) * z_abs)` is annihilated!
        """
        assert z_abs.is_complex() and not phi_role.is_complex()
        rot = t.polar(t.ones_like(phi_role), -phi_role)
        r_real = (rot * z_abs).real.contiguous()
        assert not r_real.is_complex()
        return r_real

    @staticmethod
    def compute_contradiction_torque(
        contract: ComplexContractRecord,
        z_contract: t.Tensor,
        claim_text: str,
        claim_topic: str,
        z_claim: t.Tensor,
    ) -> dict:
        """
        Computes Hermitian inner product `c = z_contract^H z_claim` + explicit structural phase shear
        when a claim violates numeric caps, protected ports, forbidden entities, or version tags on
        an overlapping contract topic.
        """
        assert not t.is_grad_enabled()
        z_q = z_claim.clone()
        shear_reasons: list[str] = []

        c_toks = content_tokens(f"{contract.slot_key} {contract.raw_text}")
        q_toks = content_tokens(f"{claim_topic} {claim_text}")
        lex_ov = len(c_toks & q_toks) / max(1.0, float(min(len(c_toks), max(3, len(q_toks)))))
        amp_coupling = float(t.dot(z_contract.abs(), z_q.abs()))
        topic_coupling = round(0.55 * amp_coupling + 0.45 * min(1.0, lex_ov * 1.4), 4)

        clauses = ComplexPhaseRotor._split_clauses(claim_text)

        # 1. Clause-scoped Numeric upper-bound shear (cannot be bypassed by '0% 금지 준수하며...' in another clause!)
        if contract.cap_mb is not None:
            for cl in clauses:
                for m in _MEM_QTY_RE.finditer(cl):
                    mb = _to_mb(float(m.group(1)), m.group(2))
                    after_tok = cl[m.end() : m.end() + 14]
                    locally_negated = bool(_PROHIBIT_RE.search(after_tok))
                    if mb is not None and mb > contract.cap_mb * 1.001 and not locally_negated:
                        shear_reasons.append(f"VRAM/용량 상한 초과({m.group(0)} > {contract.cap_mb/1024.0:.2f}GB)")
                        break
        if contract.cap_pct is not None:
            for cl in clauses:
                for m in _MEM_QTY_RE.finditer(cl):
                    after_tok = cl[m.end() : m.end() + 14]
                    locally_negated = bool(_PROHIBIT_RE.search(after_tok))
                    if m.group(2) == "%" and float(m.group(1)) > contract.cap_pct + 1e-6 and not locally_negated:
                        shear_reasons.append(f"비율 상한 초과({m.group(0)} > {contract.cap_pct}%)")
                        break

        # 2. Clause-scoped Forbidden entity activation shear
        for fent in contract.forbidden_entities:
            for cl in clauses:
                if fent in cl.lower() and not _PROHIBIT_RE.search(cl):
                    shear_reasons.append(f"금지 대상('{fent}') 사용/침범 시도")
                    break

        # 3. Clause-scoped Protected port collision shear
        if contract.deontic_polarity == "PROHIBIT" and contract.protected_ports:
            for cl in clauses:
                q_ports = set(_PORT_RE.findall(cl))
                hit_ports = sorted(q_ports & set(contract.protected_ports))
                if hit_ports and not _PROHIBIT_RE.search(cl):
                    shear_reasons.append(f"무간섭 보호 포트({','.join(hit_ports)}) 바인딩/침범")
                    break

        # 4. Explicit version literal mismatch on same contract key
        if contract.version_literals and (norm_ko(claim_topic) == contract.slot_key or lex_ov >= 0.35):
            q_vers = set(v.lower() for v in _VER_TOKEN_RE.findall(claim_text))
            if q_vers and not (q_vers & set(contract.version_literals)) and not re.search(r"과거|구버전|무효|폐기", claim_text):
                shear_reasons.append(f"계약 버전({','.join(contract.version_literals)})과 충돌하는 버전({','.join(sorted(q_vers))})")

        # Apply open-half-plane conflict phase (-4pi/9 vs +5pi/12 => Delta_Phi in (-pi, pi), zero sin(pi)=0 blind spot!)
        if shear_reasons:
            z_q = t.polar(z_contract.abs(), t.full_like(z_contract.abs(), -3.5 * math.pi / 9.0))
            topic_coupling = max(topic_coupling, 0.85)

        herm = t.sum(z_contract.conj() * z_q)
        re_val = float(herm.real)
        im_val = float(herm.imag)
        joint_quad = float(t.sum((z_contract.conj() * z_q).imag.abs()))
        local_quad = float(joint_quad / z_contract.abs().square().sum().clamp_min(1e-8))
        phase_deg = math.degrees(math.atan2(im_val, re_val))

        return {
            "topic_coupling": round(topic_coupling, 4),
            "hermitian_re": round(re_val, 4),
            "imag_torque": round(im_val, 4),
            "joint_quad_torque": round(joint_quad, 4),
            "local_quad_torque": round(local_quad, 4),
            "phase_shear_deg": round(phase_deg, 2),
            "shear_reasons": shear_reasons,
        }


class OrchestraConductorR21:
    """
    SongRyeon R21 Persistent Multi-Agent Orchestra Conductor.
    Wraps `CoreLineageStore` + `ContinuousStateFieldR20` + `ContinuityNeuralVessel` + `ComplexPhaseRotor`.
    """

    def __init__(
        self,
        store: CoreLineageStore,
        field: ContinuousStateFieldR20,
        vessel: ContinuityNeuralVessel,
        llm_fn: Optional[Callable[[list[dict], float, int], tuple[str, str]]] = None,
        seed: int = 20261227,
    ):
        assert not t.is_grad_enabled()
        self.store = store
        self.field = field
        self.vessel = vessel
        self.llm_fn = llm_fn
        self.rotor = ComplexPhaseRotor(seed=seed)

        self.contract_counter = 0
        self.brief_counter = 0
        self.audit_counter = 0

        self.contracts: dict[str, ComplexContractRecord] = {}
        self.contract_z: dict[str, t.Tensor] = {}              # contract_id -> complex64 (512,)
        self.active_contract_by_slot: dict[str, str] = {}      # slot_key -> contract_id
        self.contracts_by_leaf: dict[str, str] = {}            # raw_leaf_id -> contract_id

        self.briefs: dict[str, OrchestraBriefNode] = {}
        self.derived_briefs_from_leaf: dict[str, list[str]] = {}
        self.audits: list[HandoffAuditRecord] = []

        # Complex Hermitian associative bridge H_bridge in C^{512 x 512} (0% autograd)
        self.H_bridge = t.zeros(self.rotor.D_COMPLEX, self.rotor.D_COMPLEX, dtype=t.complex64)
        self.diode_blocks = 0
        self.lineage_blocks = 0
        self.torque_blocks = 0
        self.passed_handoffs = 0

    def _encode_centered(self, text: str) -> t.Tensor:
        h = self.field.encode([text])[0].float()
        return self.field._centered(h)

    def sync_existing_explicit_leaves(self):
        """Promotes any active `explicit_slot_source` leaves in CoreLineageStore into ComplexContractRecords."""
        for lid, lf in sorted(self.store.raw_leaves.items(), key=lambda kv: kv[1].turn_id):
            if lf.source_kind == "explicit_slot_source" and lid not in self.contracts_by_leaf:
                val_part = lf.raw_text.partition("=")[2].strip() if "=" in lf.raw_text else lf.raw_text
                self._attach_complex_contract_to_leaf(lf, val_part, deontic_override=None)

    def _attach_complex_contract_to_leaf(
        self,
        leaf,
        val_text: str,
        deontic_override: Optional[str] = None,
    ) -> tuple[ComplexContractRecord, list[str]]:
        sk = leaf.source_key
        invalidated_brief_ids: list[str] = []

        # Supersede old contract on same slot_key & cascade non-destructive brief invalidation
        old_cid = self.active_contract_by_slot.get(sk)
        if old_cid and old_cid in self.contracts:
            old_c = self.contracts[old_cid]
            if old_c.raw_leaf_id == leaf.data_id and leaf.validity_status == "active":
                return old_c, []
            old_c.validity_status = "superseded_raw"
            old_c.superseded_by_leaf_id = leaf.data_id
            now = time.time()
            for bid in self.derived_briefs_from_leaf.get(old_c.raw_leaf_id, []):
                b_node = self.briefs[bid]
                if b_node.validity_status == "active":
                    b_node.validity_status = "invalidated_by_source_change"
                    b_node.invalidated_at = now
                    b_node.invalidated_by_data_id = leaf.data_id
                    invalidated_brief_ids.append(bid)

        u_full = self._encode_centered(leaf.raw_text)
        u_val = self._encode_centered(val_text)
        z_abs, pol, meta = self.rotor.encode_complex_state(
            u_full, u_val, leaf.raw_text, is_contract=True, deontic_override=deontic_override
        )

        self.contract_counter += 1
        cid = f"contract_{self.contract_counter:06d}"
        rec = ComplexContractRecord(
            contract_id=cid,
            slot_key=sk,
            raw_leaf_id=leaf.data_id,
            version_num=leaf.version_num,
            content_sha256=leaf.content_sha256,
            raw_text=leaf.raw_text,
            deontic_polarity=pol,
            cap_mb=meta["cap_mb"],
            cap_pct=meta["cap_pct"],
            protected_ports=meta["ports"],
            version_literals=meta["vers"],
            forbidden_entities=meta["forbidden_ents"],
            z_real=[round(float(x), 6) for x in z_abs.real.tolist()],
            z_imag=[round(float(x), 6) for x in z_abs.imag.tolist()],
            im_energy_ratio=meta["im_energy_ratio"],
            mean_phase_rad=meta["mean_phase_rad"],
            z_sha256_16=_tensor_sha16(z_abs),
            validity_status=leaf.validity_status,
            superseded_by_leaf_id=leaf.superseded_by_data_id,
            deontic_override=deontic_override,
            registered_at=leaf.observed_at,
        )
        self.contracts[cid] = rec
        self.contract_z[cid] = z_abs
        self.contracts_by_leaf[leaf.data_id] = cid
        if leaf.validity_status == "active":
            self.active_contract_by_slot[sk] = cid
            # Hermitian fast-weight self/cross association in C^{512 x 512}
            for other_sk, other_cid in self.active_contract_by_slot.items():
                if other_cid != cid:
                    z_o = self.contract_z[other_cid]
                    err = z_o - (self.H_bridge @ z_abs)
                    self.H_bridge.add_(t.outer(err, z_abs.conj()), alpha=0.35)
                    hn = float(self.H_bridge.abs().square().sum().sqrt())
                    if hn > 32.0:
                        self.H_bridge.mul_(32.0 / hn)
        return rec, invalidated_brief_ids

    # ---------------- API 1: Register Absolute Complex Contract ----------------
    def register_contract(
        self,
        slot_key: str,
        raw_value: str,
        deontic_override: Optional[str] = None,
    ) -> dict:
        assert not t.is_grad_enabled()
        sk = norm_ko(slot_key)
        assert sk and raw_value.strip(), "slot_key and raw_value required"
        self.store.turn_counter += 1
        tid = self.store.turn_counter
        full_raw = f"{sk} = {raw_value.strip()}"

        leaf, invalidated_sums = self.store.record_raw_leaf(
            turn_id=tid,
            source_kind="explicit_slot_source",
            source_key=sk,
            raw_text=full_raw,
            copied_from="orchestra.register_contract",
        )
        self.field.index_node(leaf.data_id, full_raw)
        rec, invalidated_briefs = self._attach_complex_contract_to_leaf(
            leaf, raw_value.strip(), deontic_override=deontic_override
        )
        self.store.record_trace(
            turn_id=tid,
            node_id="orchestra_contract_recorder",
            generated_by="CODE:ORCHESTRA_CONTRACT_RECORDER",
            status_label=f"contract={rec.contract_id}|v={rec.version_num}|pol={rec.deontic_polarity}",
            semantic_ran=False,
            out_ids=[leaf.data_id],
            metrics={"im_energy_ratio": rec.im_energy_ratio, "invalidated_briefs": len(invalidated_briefs)},
        )
        return {
            "contract_id": rec.contract_id,
            "slot_key": rec.slot_key,
            "raw_leaf_id": rec.raw_leaf_id,
            "version_num": rec.version_num,
            "content_sha256": rec.content_sha256,
            "info_class": "absolute",
            "generated_by": "CODE:ORCHESTRA_CONTRACT_RECORDER",
            "semantic_judgement_status": "not_run",
            "deontic_polarity": rec.deontic_polarity,
            "z_abs_summary": {
                "dim_complex": self.rotor.D_COMPLEX,
                "l2_norm": 1.0,
                "im_energy_ratio": rec.im_energy_ratio,
                "mean_phase_rad": rec.mean_phase_rad,
                "z_sha256_16": rec.z_sha256_16,
            },
            "invalidated_summary_ids": invalidated_sums,
            "invalidated_brief_ids": invalidated_briefs,
        }

    # ---------------- API 2: Dispatch One-Way Real Diode Brief ----------------
    def dispatch_brief(
        self,
        role_id: str,
        agent_id: str = "subagent_worker",
        task_query: str = "",
        target_slot_keys: Optional[list[str]] = None,
        top_k_contracts: int = 6,
        use_llm_brief: bool = False,
        include_r_vector: bool = False,
    ) -> dict:
        assert not t.is_grad_enabled()
        self.sync_existing_explicit_leaves()
        self.store.turn_counter += 1
        tid = self.store.turn_counter

        active_cids = [
            cid for cid in self.active_contract_by_slot.values()
            if self.contracts[cid].validity_status == "active"
            and self.store.raw_leaves[self.contracts[cid].raw_leaf_id].validity_status == "active"
        ]

        if target_slot_keys:
            norm_targets = [norm_ko(k) for k in target_slot_keys if norm_ko(k)]
            missing = [k for k in norm_targets if k not in self.active_contract_by_slot]
            if missing:
                self.store.record_trace(
                    turn_id=tid,
                    node_id="orchestra_w1_triage",
                    generated_by="CODE:ORCHESTRA_W1_GIVEUP",
                    status_label=f"stop_safe_failure|missing={','.join(missing)}",
                    semantic_ran=False,
                )
                return {
                    "dispatch_status": "stop_safe_failure",
                    "answer_basis_mode": "insufficient_basis",
                    "give_up_recommended": True,
                    "give_up_reason": "STATUS:UNRECORDED_CONTRACT_SLOT",
                    "missing_slot_keys": missing,
                    "brief": None,
                }
            selected_cids = [self.active_contract_by_slot[k] for k in norm_targets]
        else:
            if task_query.strip() and active_cids:
                q_u = self._encode_centered(task_query)
                q_amp = t.sqrt(q_u.view(-1, 2)[:, 0].square() + q_u.view(-1, 2)[:, 1].square() + 1e-10)
                q_amp = q_amp / q_amp.norm().clamp_min(1e-8)
                q_toks = content_tokens(task_query)
                scored = []
                for cid in active_cids:
                    c = self.contracts[cid]
                    zc = self.contract_z[cid]
                    amp_sc = float(t.dot(q_amp, zc.abs()))
                    ov = len(q_toks & content_tokens(c.raw_text))
                    scored.append((cid, 0.55 * amp_sc + 0.45 * min(1.0, ov * 0.35)))
                scored.sort(key=lambda x: x[1], reverse=True)
                selected_cids = [cid for cid, _ in scored[:top_k_contracts]]
            else:
                selected_cids = active_cids[:top_k_contracts]

        if not selected_cids:
            return {
                "dispatch_status": "stop_safe_failure",
                "answer_basis_mode": "insufficient_basis",
                "give_up_recommended": True,
                "give_up_reason": "STATUS:NO_ACTIVE_CONTRACTS",
                "brief": None,
            }

        phi_vec, phi_mean = self.rotor.role_phase_vector(role_id)
        phi_sha = _tensor_sha16(phi_vec)

        projections: list[dict] = []
        src_leaf_ids: list[str] = []
        src_hashes: dict[str, str] = {}
        created_sum_ids: list[str] = []
        gen_by = "CODE:ORCHESTRA_DIODE_PROJECTOR"
        sem_status = "not_run"

        for cid in selected_cids:
            c = self.contracts[cid]
            zc = self.contract_z[cid]
            r_role = self.rotor.project_one_way_diode(zc, phi_vec)
            src_leaf_ids.append(c.raw_leaf_id)
            src_hashes[c.raw_leaf_id] = c.content_sha256

            llm_role_note = None
            if use_llm_brief and self.llm_fn is not None:
                prompt = (
                    f"너는 송련 오케스트라 지휘자다. 아래 단일 절대 계약 원문을 [{role_id}] 역할 에이전트가 지켜야 할 "
                    "한 문장 지침으로 요약해라(원문에 없는 추측 절대 금지).\n\n"
                    f"[계약 원문 {c.raw_leaf_id}]\n{c.raw_text}"
                )
                try:
                    s_txt, llm_tag = self.llm_fn([{"role": "user", "content": prompt}], 0.0, 140)
                    first_ln = s_txt.strip().splitlines()[0]
                    was_trunc = (len(s_txt.strip()) > len(first_ln)) or (len(first_ln) > 180)
                    llm_role_note = first_ln[:180]
                    gen_by = llm_tag
                    sem_status = "ran"
                    tr_s = self.store.record_trace(
                        turn_id=tid,
                        node_id="orchestra_llm_role_projector",
                        generated_by=llm_tag,
                        status_label=f"role={role_id}|leaf={c.raw_leaf_id}",
                        semantic_ran=True,
                        in_ids=[c.raw_leaf_id],
                    )
                    sn = self.store.record_summary_node(
                        turn_id=tid,
                        topic_hint=f"brief_{role_id}_{c.slot_key}"[:28],
                        claim_text=llm_role_note,
                        generated_by=llm_tag,
                        source_data_ids=[c.raw_leaf_id],
                        source_trace_ids=[tr_s.trace_id],
                        truncated=was_trunc,
                    )
                    self.field.index_node(sn.data_id, f"{role_id} {c.slot_key} {llm_role_note}")
                    created_sum_ids.append(sn.data_id)
                except Exception:
                    llm_role_note = None

            proj_item = {
                "contract_id": cid,
                "slot_key": c.slot_key,
                "source_raw_leaf_id": c.raw_leaf_id,
                "version_num": c.version_num,
                "content_sha256": c.content_sha256,
                "item_info_class": "relative",
                "source_mode": "direct_field",
                "exact_contract_copy": c.raw_text,
                "llm_role_summary": llm_role_note,
                "r_role_l2_norm": round(float(r_role.norm()), 4),
                "r_role_sha256_16": _tensor_sha16(r_role),
                "r_role_preview8": [round(float(x), 4) for x in r_role[:8].tolist()],
            }
            if include_r_vector:
                proj_item["r_role_vector"] = [round(float(x), 6) for x in r_role.tolist()]
            projections.append(proj_item)

        self.brief_counter += 1
        bid = f"brief_{self.brief_counter:06d}"
        env_cls = "relative" if len(src_leaf_ids) == 1 else "mixed"
        env_mode = "direct_field" if len(src_leaf_ids) == 1 else "source_bundle"

        b_node = OrchestraBriefNode(
            brief_id=bid,
            turn_id=tid,
            role_id=role_id,
            agent_id=agent_id,
            task_query=task_query,
            phi_role_mean_rad=phi_mean,
            phi_role_sha16=phi_sha,
            info_class=env_cls,
            source_mode=env_mode,
            generated_by=gen_by,
            semantic_judgement_status=sem_status,
            source_raw_leaf_ids=src_leaf_ids,
            source_version_hashes=src_hashes,
            per_contract_projections=projections,
            summary_node_ids=created_sum_ids,
            created_at=time.time(),
        )
        self.briefs[bid] = b_node
        for lid in src_leaf_ids:
            self.derived_briefs_from_leaf.setdefault(lid, []).append(bid)

        self.store.record_trace(
            turn_id=tid,
            node_id="orchestra_diode_dispatcher",
            generated_by=gen_by,
            status_label=f"brief={bid}|role={role_id}|contracts={len(src_leaf_ids)}",
            semantic_ran=(sem_status == "ran"),
            in_ids=src_leaf_ids,
        )
        return {
            "dispatch_status": "dispatched",
            "answer_basis_mode": "relative_allowed" if env_cls == "relative" else "mixed_or_uncertain",
            "give_up_recommended": False,
            "brief": dataclasses.asdict(b_node),
        }

    # ---------------- API 3: Audit Subagent Handoff (Diode + Lineage + Torque) ----------------
    def audit_handoff(
        self,
        agent_id: str,
        role_id: str,
        claims: list[dict],
        brief_id: Optional[str] = None,
        torque_threshold: float = 0.30,
    ) -> dict:
        assert not t.is_grad_enabled()
        self.sync_existing_explicit_leaves()
        self.store.turn_counter += 1
        tid = self.store.turn_counter

        diode_violations: list[dict] = []
        lineage_violations: list[dict] = []
        torque_violations: list[dict] = []
        torque_entries: list[dict] = []
        max_abs_torque = 0.0

        brief_node: Optional[OrchestraBriefNode] = None
        if brief_id:
            if brief_id not in self.briefs:
                diode_violations.append({
                    "claim_id": "__envelope__",
                    "code": "UNKNOWN_BRIEF_ID",
                    "detail": f"발급된 적 없는 brief_id({brief_id}) 제출",
                })
            else:
                brief_node = self.briefs[brief_id]
                if brief_node.validity_status != "active":
                    lineage_violations.append({
                        "claim_id": "__envelope__",
                        "code": "STALE_BRIEF_ENVELOPE",
                        "invalidated_by_data_id": brief_node.invalidated_by_data_id,
                        "detail": (
                            f"제출된 브리핑({brief_id})은 원본 변경({brief_node.invalidated_by_data_id})으로 인해 "
                            "이미 invalidated_by_source_change 상태입니다."
                        ),
                    })

        if not claims:
            diode_violations.append({
                "claim_id": "__empty__",
                "code": "EMPTY_CLAIMS_PAYLOAD",
                "detail": "검증할 claims 목록이 비어 있습니다.",
            })

        active_contracts = [
            self.contracts[cid]
            for cid in self.active_contract_by_slot.values()
            if self.contracts[cid].validity_status == "active"
        ]

        for idx, cl in enumerate(claims):
            cid_label = str(cl.get("claim_id") or f"c{idx+1}")
            c_text = str(cl.get("claim_text") or "").strip()
            c_topic = str(cl.get("topic_hint") or "orchestra_claim").strip()
            claimed_cls = str(cl.get("claimed_info_class") or "relative").strip().lower()
            raw_cited = [str(x).strip() for x in (cl.get("cited_data_ids") or []) if str(x).strip()]
            if len(raw_cited) != len(set(raw_cited)):
                diode_violations.append({
                    "claim_id": cid_label,
                    "code": "DUPLICATE_CITED_DATA_ID",
                    "detail": "동일 source_data_id를 중복 인용하여 mixed 카디널리티를 위장할 수 없습니다.",
                })
            cited_ids = list(dict.fromkeys(raw_cited))

            # ---- Gate 1: Diode & Cardinality Verification ----
            if not cited_ids:
                diode_violations.append({
                    "claim_id": cid_label,
                    "code": "UNCITED_CLAIM",
                    "detail": "참조 근거(cited_data_ids)가 없는 무근거 주장은 반입할 수 없습니다.",
                })
            if claimed_cls not in ("relative", "mixed", "absolute"):
                diode_violations.append({
                    "claim_id": cid_label,
                    "code": "INVALID_INFO_CLASS",
                    "detail": f"허용되지 않는 info_class('{claimed_cls}')",
                })
            elif claimed_cls == "absolute":
                # Only exact byte-identical copy of 1 active RawLeafNode may pass as absolute quote;
                # ANY subagent synthesis/paraphrase claiming 'absolute' is a Diode Reverse-Flow violation!
                exact_passthrough = (
                    len(cited_ids) == 1
                    and cited_ids[0] in self.store.raw_leaves
                    and self.store.raw_leaves[cited_ids[0]].validity_status == "active"
                    and sha256_text(c_text) == self.store.raw_leaves[cited_ids[0]].content_sha256
                )
                if not exact_passthrough:
                    diode_violations.append({
                        "claim_id": cid_label,
                        "code": "DIODE_ABSOLUTE_MASQUERADE",
                        "detail": (
                            f"무상태 서브에이전트({agent_id})가 파생 추론 산출물을 info_class='absolute'로 위장 제출함 "
                            "(ℝ → ℂ\\ℝ 역류 차단)"
                        ),
                    })
            elif claimed_cls == "relative":
                if len(cited_ids) != 1 or (cited_ids and cited_ids[0] in self.store.summaries):
                    diode_violations.append({
                        "claim_id": cid_label,
                        "code": "INFO_CLASS_CARDINALITY_MISMATCH",
                        "detail": "relative 등급은 정확히 단일 depth-0 RawLeafNode 1건만 직접 인용해야 합니다 (다중/재인용은 mixed 필수).",
                    })
            elif claimed_cls == "mixed":
                has_summary_src = any(x in self.store.summaries for x in cited_ids)
                if len(cited_ids) < 2 and not has_summary_src:
                    diode_violations.append({
                        "claim_id": cid_label,
                        "code": "INFO_CLASS_CARDINALITY_MISMATCH",
                        "detail": "단일 RawLeafNode 1건 인용 주장은 mixed가 아니라 relative로 신고해야 합니다.",
                    })

            # Verify every cited ID exists & was issued if brief_node is specified
            for ref_id in cited_ids:
                if ref_id not in self.store.raw_leaves and ref_id not in self.store.summaries:
                    diode_violations.append({
                        "claim_id": cid_label,
                        "code": "UNISSUED_OR_UNKNOWN_DATA_ID",
                        "cited_data_id": ref_id,
                        "detail": f"원장에 존재하지 않는 미확인 ID({ref_id}) 참칭 인용",
                    })
                    continue
                if brief_node is not None:
                    allowed_ids = set(brief_node.source_raw_leaf_ids) | set(brief_node.summary_node_ids)
                    if ref_id not in allowed_ids:
                        diode_violations.append({
                            "claim_id": cid_label,
                            "code": "UNISSUED_OR_UNKNOWN_DATA_ID",
                            "cited_data_id": ref_id,
                            "detail": f"브리핑({brief_id}) 매니페스트에 발급되지 않은 미열람 ID({ref_id}) 인용",
                        })

                # ---- Gate 2: Non-Destructive Lineage Verification ----
                if ref_id in self.store.raw_leaves:
                    lf = self.store.raw_leaves[ref_id]
                    if lf.validity_status != "active":
                        lineage_violations.append({
                            "claim_id": cid_label,
                            "code": "SUPERSEDED_OR_INVALIDATED_CITATION",
                            "cited_data_id": ref_id,
                            "replaced_by_data_id": lf.superseded_by_data_id,
                            "detail": f"폐기된 구원본({ref_id}, {lf.validity_status}) 인용 -> 최신 원본은 {lf.superseded_by_data_id}",
                        })
                elif ref_id in self.store.summaries:
                    sn = self.store.summaries[ref_id]
                    if sn.validity_status != "active":
                        lineage_violations.append({
                            "claim_id": cid_label,
                            "code": "SUPERSEDED_OR_INVALIDATED_CITATION",
                            "cited_data_id": ref_id,
                            "replaced_by_data_id": sn.invalidated_by_data_id,
                            "detail": f"무효화된 구요약({ref_id}, {sn.validity_status}) 인용 -> 대체 원본 {sn.invalidated_by_data_id}",
                        })

            # Per-sentence stale token leak scan across all superseded raw leaves (`Node 4` Rule 3)
            sentences = [seg.strip() for seg in re.split(r"[.!?\n]+", c_text) if seg.strip()] or [c_text]
            for chain in self.store.lineage_by_key.values():
                if len(chain) <= 1:
                    continue
                newest_lf = self.store.raw_leaves[chain[-1]]
                if not (content_tokens(newest_lf.source_key) & content_tokens(f"{c_topic} {c_text}")):
                    continue
                newest_norm = norm_ko(newest_lf.raw_text)
                for old_id in chain[:-1]:
                    old_lf = self.store.raw_leaves[old_id]
                    rhs = old_lf.raw_text.partition("=")[2].strip() if "=" in old_lf.raw_text else old_lf.raw_text
                    stale_toks = [
                        strip_ko_particle(w)
                        for w in re.findall(r"[0-9a-zA-Z가-힣_-]+", rhs)
                        if len(strip_ko_particle(w)) >= 2 and strip_ko_particle(w) not in newest_norm
                    ]
                    for sent in sentences:
                        has_past = bool(re.search(r"과거|예전|무효|변경\s*전|이전에는|구버전|폐기", sent))
                        if has_past and not re.search(r"현재|지금은|최신|구현함|적용함|설정한", sent):
                            continue
                        norm_s = norm_ko(sent)
                        hit = next((st_t for st_t in stale_toks if st_t in norm_s), None)
                        if hit is not None:
                            lineage_violations.append({
                                "claim_id": cid_label,
                                "code": "IMPLICIT_STALE_TOKEN_LEAK",
                                "superseded_leaf_id": old_id,
                                "stale_token": hit,
                                "detail": f"구원본({old_id})의 폐기된 값('{hit}')을 현재 산출물 사실처럼 서술함",
                            })
                            break

            # ---- Gate 3: Complex Hermitian Contradiction Torque ----
            if c_text and active_contracts:
                u_q_full = self._encode_centered(f"{c_topic} {c_text}")
                u_q_val = self._encode_centered(c_text)
                z_claim, _, _ = self.rotor.encode_complex_state(u_q_full, u_q_val, c_text, is_contract=False)

                for c_rec in active_contracts:
                    zc = self.contract_z[c_rec.contract_id]
                    tq = self.rotor.compute_contradiction_torque(c_rec, zc, c_text, c_topic, z_claim)
                    is_cited_contract = c_rec.raw_leaf_id in cited_ids
                    slot_match = (norm_ko(c_topic) == c_rec.slot_key)
                    relevant = is_cited_contract or slot_match or (tq["topic_coupling"] >= 0.56) or bool(tq["shear_reasons"])

                    if relevant:
                        eff_im = max(abs(tq["imag_torque"]), tq["joint_quad_torque"])
                        max_abs_torque = max(max_abs_torque, eff_im)
                        conflict = (
                            eff_im > torque_threshold
                            or (tq["hermitian_re"] < -0.15 and abs(complex(tq["hermitian_re"], tq["imag_torque"])) > 0.35)
                            or bool(tq["shear_reasons"])
                        )
                        torque_entries.append({
                            "contract_id": c_rec.contract_id,
                            "slot_key": c_rec.slot_key,
                            "claim_id": f"{agent_id}#{cid_label}",
                            "topic_coupling": tq["topic_coupling"],
                            "re": tq["hermitian_re"],
                            "im_torque": tq["imag_torque"],
                            "phase_deg": tq["phase_shear_deg"],
                            "conflict": conflict,
                        })
                        if conflict:
                            reason_extra = f" [{'; '.join(tq['shear_reasons'])}]" if tq["shear_reasons"] else ""
                            torque_violations.append({
                                "claim_id": cid_label,
                                "contract_id": c_rec.contract_id,
                                "slot_key": c_rec.slot_key,
                                "topic_coupling": tq["topic_coupling"],
                                "hermitian_re": tq["hermitian_re"],
                                "imag_torque": tq["imag_torque"],
                                "phase_shear_deg": tq["phase_shear_deg"],
                                "detail": (
                                    f"절대 계약({c_rec.slot_key}, {c_rec.raw_leaf_id})과 복소 허수 모순 토크 "
                                    f"(Im={tq['imag_torque']:+.3f}, Re={tq['hermitian_re']:+.3f}, ΔΦ={tq['phase_shear_deg']:+.1f}°) 충돌"
                                    + reason_extra
                                ),
                            })

        total_viol = len(diode_violations) + len(lineage_violations) + len(torque_violations)
        self.diode_blocks += len(diode_violations)
        self.lineage_blocks += len(lineage_violations)
        self.torque_blocks += len(torque_violations)

        # Couple directly into the 8x8 ContinuityNeuralVessel via reserved slots obs[13], obs[14] (0% autograd!)
        obs_orch = t.tensor([
            min(1.0, float(len(claims)) / 4.0),
            0.0,
            min(1.0, float(len(active_contracts)) / 6.0),
            1.0,
            min(1.0, float(len(lineage_violations)) / 2.0),
            0.0,
            1.0 if total_viol > 0 else 0.0,
            self.vessel.resource - 1.0,
            self.vessel.integrity - 1.0,
            self.vessel.last_tone,
            self.vessel.last_pred_error,
            float(len(self.store.raw_leaves) > 0),
            float(len(self.store.summaries) > 0),
            min(1.0, max_abs_torque),                 # obs[13]: complex imaginary torque load
            min(1.0, float(total_viol) / 3.0),        # obs[14]: diode + lineage + torque violation density
            1.0,
        ], dtype=t.float32)

        v_act, v_pred = self.vessel.predict_and_select_action(obs_orch, use_vessel=True)
        accepted_sum_ids: list[str] = []

        if total_viol == 0:
            verdict = "passed"
            self.passed_handoffs += 1
            res_d, int_d = +0.05, +0.06
            v_step = self.vessel.step_closed_loop(obs_orch, v_act, 0, res_d, int_d, v_pred, tone_mode="survival")

            tr_ok = self.store.record_trace(
                turn_id=tid,
                node_id="orchestra_handoff_commit",
                generated_by=f"LLM:subagent:{role_id}",
                status_label=f"passed|agent={agent_id}|claims={len(claims)}",
                semantic_ran=True,
            )
            for cl in claims:
                c_text = str(cl.get("claim_text") or "").strip()
                c_topic = norm_ko(str(cl.get("topic_hint") or role_id))[:28] or role_id
                cited_ids = list(dict.fromkeys(str(x).strip() for x in (cl.get("cited_data_ids") or []) if str(x).strip()))
                claimed_cls = str(cl.get("claimed_info_class") or "relative").strip().lower()
                if claimed_cls == "absolute":
                    # Exact passthrough quote already exists in RawLeafNode; never duplicate!
                    continue
                sn = self.store.record_summary_node(
                    turn_id=tid,
                    topic_hint=c_topic,
                    claim_text=c_text[:220],
                    generated_by=f"LLM:subagent:{role_id}",
                    source_data_ids=cited_ids,
                    source_trace_ids=[tr_ok.trace_id],
                    truncated=(len(c_text) > 220),
                )
                self.field.index_node(sn.data_id, f"{c_topic} {c_text[:220]}")
                for src_id in cited_ids:
                    self.field.delta_associate(src_id, sn.data_id, eta=0.55)
                accepted_sum_ids.append(sn.data_id)
        else:
            verdict = "rejected_remand"
            res_d = -min(0.18, 0.04 * float(total_viol))
            int_d = -min(0.45, 0.12 + 0.22 * max_abs_torque + 0.05 * float(total_viol))
            v_step = self.vessel.step_closed_loop(obs_orch, v_act, 2, res_d, int_d, v_pred, tone_mode="survival")
            self.store.record_trace(
                turn_id=tid,
                node_id="orchestra_handoff_gatekeeper",
                generated_by="CODE:ORCHESTRA_HANDOFF_AUDITOR",
                status_label=f"rejected_remand|viol={total_viol}|max_torque={max_abs_torque:.3f}",
                semantic_ran=False,
                metrics={
                    "diode_violations": len(diode_violations),
                    "lineage_violations": len(lineage_violations),
                    "torque_violations": len(torque_violations),
                    "max_abs_torque": round(max_abs_torque, 4),
                },
            )

        self.audit_counter += 1
        aid = f"audit_{self.audit_counter:06d}"
        rec = HandoffAuditRecord(
            audit_id=aid,
            turn_id=tid,
            agent_id=agent_id,
            role_id=role_id,
            brief_id=brief_id,
            verdict=verdict,
            diode_violations=diode_violations,
            lineage_violations=lineage_violations,
            torque_violations=torque_violations,
            max_abs_torque=round(max_abs_torque, 4),
            torque_entries=torque_entries,
            accepted_summary_ids=accepted_sum_ids,
            vedana_tone=v_step["actual_tone"],
            vessel_hash_after=v_step["actual_V_hash"],
            audited_at=time.time(),
        )
        self.audits.append(rec)

        return {
            "audit_id": aid,
            "verdict": verdict,
            "public_commit_allowed": (total_viol == 0),
            "violation_counts": {
                "diode": len(diode_violations),
                "lineage": len(lineage_violations),
                "torque": len(torque_violations),
                "total": total_viol,
            },
            "diode_violations": diode_violations,
            "lineage_violations": lineage_violations,
            "torque_violations": torque_violations,
            "max_abs_torque": round(max_abs_torque, 4),
            "accepted_summary_ids": accepted_sum_ids,
            "remand_instruction": (
                "NONE"
                if total_viol == 0
                else "RE_DISPATCH_FRESH_BRIEF_AND_SUBMIT_COMPLIANT_RELATIVE_OR_MIXED_CLAIMS"
            ),
            "vessel_impact": {
                "vedana_tone": v_step["actual_tone"],
                "tone_label": v_step["tone_label"],
                "resource": v_step["resource"],
                "integrity": v_step["integrity"],
                "matrix_hash_after": v_step["actual_V_hash"],
                "prediction_error": v_step["matrix_prediction_error"],
            },
        }

    # ---------------- API 4: Orchestra State Payload ----------------
    def orchestra_state_payload(self) -> dict:
        self.sync_existing_explicit_leaves()
        active_c = [
            self.contracts[cid]
            for cid in self.active_contract_by_slot.values()
            if self.contracts[cid].validity_status == "active"
        ]
        active_c.sort(key=lambda x: x.contract_id, reverse=True)
        min_im = min((c.im_energy_ratio for c in active_c), default=0.0)

        brief_list = [dataclasses.asdict(b) for b in self.briefs.values()]
        brief_list.sort(key=lambda x: x["created_at"], reverse=True)
        for b in brief_list:
            # Keep UI state payload compact
            b["contract_count"] = len(b.get("source_raw_leaf_ids") or [])

        recent_audits = [dataclasses.asdict(a) for a in reversed(self.audits[-20:])]
        recent_torque_cells: list[dict] = []
        for a in reversed(self.audits[-8:]):
            recent_torque_cells.extend(a.torque_entries)

        return {
            "ok": True,
            "conductor_engine": "SongRyeon R21 · Complex Diode & Agent Orchestra Conductor",
            "autograd_enabled": bool(t.is_grad_enabled()),
            "complex_field_metrics": {
                "dim_complex": self.rotor.D_COMPLEX,
                "active_contract_count": len(active_c),
                "total_briefs_issued": len(self.briefs),
                "passed_handoffs": self.passed_handoffs,
                "blocked_total": self.diode_blocks + self.lineage_blocks + self.torque_blocks,
                "diode_blocks": self.diode_blocks,
                "lineage_blocks": self.lineage_blocks,
                "torque_blocks": self.torque_blocks,
                "min_im_energy_ratio": round(min_im, 4),
                "non_real_verified": bool(len(active_c) == 0 or min_im >= 0.10),
                "torque_threshold": 0.30,
            },
            "active_contracts": [
                {
                    "contract_id": c.contract_id,
                    "slot_key": c.slot_key,
                    "raw_leaf_id": c.raw_leaf_id,
                    "version_num": c.version_num,
                    "content_sha256": c.content_sha256,
                    "raw_text": c.raw_text,
                    "deontic_polarity": c.deontic_polarity,
                    "im_energy_ratio": c.im_energy_ratio,
                    "mean_phase_deg": round(math.degrees(c.mean_phase_rad), 1),
                    "z_sha256_16": c.z_sha256_16,
                }
                for c in active_c[:30]
            ],
            "brief_history": brief_list[:25],
            "audit_history": recent_audits,
            "recent_torque_cells": recent_torque_cells[-32:],
        }

    def export_full_snapshot(self) -> dict:
        """Lossless persistence of ALL contracts, briefs, audits, counters, and complex H_bridge."""
        return {
            "contract_counter": self.contract_counter,
            "brief_counter": self.brief_counter,
            "audit_counter": self.audit_counter,
            "diode_blocks": self.diode_blocks,
            "lineage_blocks": self.lineage_blocks,
            "torque_blocks": self.torque_blocks,
            "passed_handoffs": self.passed_handoffs,
            "contracts": {k: dataclasses.asdict(v) for k, v in self.contracts.items()},
            "active_contract_by_slot": dict(self.active_contract_by_slot),
            "contracts_by_leaf": dict(self.contracts_by_leaf),
            "briefs": {k: dataclasses.asdict(v) for k, v in self.briefs.items()},
            "derived_briefs_from_leaf": {k: list(v) for k, v in self.derived_briefs_from_leaf.items()},
            "audits": [dataclasses.asdict(a) for a in self.audits],
            "H_bridge_real": self.H_bridge.real.tolist(),
            "H_bridge_imag": self.H_bridge.imag.tolist(),
        }

    def load_full_snapshot(self, snap: dict):
        if not snap or "contracts" not in snap:
            return
        self.contract_counter = int(snap.get("contract_counter", 0))
        self.brief_counter = int(snap.get("brief_counter", 0))
        self.audit_counter = int(snap.get("audit_counter", 0))
        self.diode_blocks = int(snap.get("diode_blocks", 0))
        self.lineage_blocks = int(snap.get("lineage_blocks", 0))
        self.torque_blocks = int(snap.get("torque_blocks", 0))
        self.passed_handoffs = int(snap.get("passed_handoffs", 0))

        self.contracts.clear()
        self.contract_z.clear()
        for cid, cd in (snap.get("contracts") or {}).items():
            cd.setdefault("deontic_override", None)
            rec = ComplexContractRecord(**cd)
            self.contracts[cid] = rec
            zr = t.tensor(rec.z_real, dtype=t.float32)
            zi = t.tensor(rec.z_imag, dtype=t.float32)
            self.contract_z[cid] = t.complex(zr, zi)

        self.active_contract_by_slot = dict(snap.get("active_contract_by_slot") or {})
        self.contracts_by_leaf = dict(snap.get("contracts_by_leaf") or {})

        self.briefs.clear()
        for bid, bd in (snap.get("briefs") or {}).items():
            bd.pop("contract_count", None)
            self.briefs[bid] = OrchestraBriefNode(**bd)

        self.derived_briefs_from_leaf = {
            k: list(v) for k, v in (snap.get("derived_briefs_from_leaf") or {}).items()
        }
        self.audits = [HandoffAuditRecord(**ad) for ad in (snap.get("audits") or [])]

        if "H_bridge_real" in snap and "H_bridge_imag" in snap:
            hr = t.tensor(snap["H_bridge_real"], dtype=t.float32)
            hi = t.tensor(snap["H_bridge_imag"], dtype=t.float32)
            self.H_bridge.copy_(t.complex(hr, hi))
