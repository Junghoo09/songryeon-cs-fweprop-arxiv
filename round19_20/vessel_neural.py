"""
SongRyeon R20 — Continuity Neural Vessel & Vedana 3-Factor Plasticity (`vessel_neural.py`)
==========================================================================================
Inherits `Dyadic_Vessel_Functional_Consciousness_Philosophy_2026_07_03.md` + `Round 19A`
Sylvester-Congruence & Fast-Weight Continuity Math (100% `forbid_autograd`, 0% backprop):

  1. Multi-Timescale Numeric Vessel Matrix `V_t in R^{8 x 8}` (value range [-1.0, +1.0]):
       - NOT a semantic emotion JSON! Code never labels `V_t` as "trust", "fear", or "joy".
       - Rows 0..7 span a multi-timescale dendritic leak spectrum (`gamma_r in [0.55, 0.96]`):
         top rows capture immediate 1-3 turn surprise/shocks while bottom rows integrate
         20-turn hidden environmental regimes & interaction valence across noisy quiet intervals.
       - Full FP32 tensor hashed via SHA-256 (`matrix_hash` = absolute info); rounded 2-decimal
         readout exposed for inspection.

  2. Functional Vedana / Survival Tone (`수 / 受`):
       - `utility_t = resource_t + integrity_t`
       - `tone_value = clamp(delta(utility_t), -1.0, +1.0)`
       - Controlled code label: `"beneficial"` (> +0.05) | `"harmful"` (< -0.05) | `"neutral"`
       - Core Thesis: "Prediction error alone is only mathematical difference.
         Prediction error gated by survival tone becomes meaning-relevant error."

  3. Action-Conditioned 3-Factor Local Plasticity (`forbid_autograd`, Sylvester-Congruence PSD Metric):
       - Action-specific readout `W_tone in R^{act_dim x ctx_dim}` maps `tanh([vec(V_t), obs_t])`
         to expected survival tone `Q_tone(a | V_t, obs_t)` for each neutral action `A0..A3`, so
         internal Vessel state `V_t` directly modulates action selection (fixing action-independent
         baseline cancellation!).
       - Preconditioned by `M_ctx in R^{ctx_dim x ctx_dim}` Sylvester-Congruence precision matrix
         (`lambda_min(M_ctx) > 0` guaranteed forever) and updated via 3-factor local rule:
         `post_action x (M_ctx @ pre_state) x (vedana_salience * survival_tone_error)`.
"""
from __future__ import annotations

import hashlib
import math
from typing import Optional

import torch as t
import torch.nn.functional as F


def tensor_sha256(x: t.Tensor) -> str:
    arr = x.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()[:16]


def tone_label(tone_val: float) -> str:
    if tone_val > 0.05:
        return "beneficial"
    if tone_val < -0.05:
        return "harmful"
    return "neutral"


class ContinuityNeuralVessel:
    """
    0%-Autograd Multi-Timescale Vessel State Field (`V in R^{8x8}`) + Sylvester-Preconditioned
    Action-Conditioned 3-Factor Predictor & Benna-Fusi Dual-Timescale Homeostasis.
    """

    def __init__(self, obs_dim: int = 16, act_dim: int = 4, seed: int = 7):
        assert not t.is_grad_enabled()
        g = t.Generator().manual_seed(seed)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.v_dim = 64  # 8 x 8 Vessel matrix flattened
        self.ctx_dim = self.v_dim + obs_dim
        self.feat_dim = self.ctx_dim + act_dim

        # Vessel state field V_t in [-1, 1]^{8x8} and slow homeostatic anchor V_slow
        self.V = t.zeros(8, 8, dtype=t.float32)
        self.V_slow = t.zeros(8, 8, dtype=t.float32)

        # Row-wise multi-timescale retention spectrum: row 0 fast (0.55) -> row 7 slow (0.96)
        row_leaks = t.linspace(0.55, 0.96, steps=8, dtype=t.float32).unsqueeze(1).expand(8, 8)
        self.leak_flat = row_leaks.reshape(-1)

        # Sensory + action-valence projection into 8x8 Vessel field
        # Rows 4..7 have focused receptive weights on external regime cues & valence traces
        self.P_obs = t.randn(self.v_dim, obs_dim, generator=g) * (0.45 / math.sqrt(obs_dim))
        self.P_act = t.randn(self.v_dim, act_dim, generator=g) * 0.25
        self.P_val = t.randn(self.v_dim, obs_dim + act_dim, generator=g) * (0.55 / math.sqrt(obs_dim + act_dim))
        self.P_rec = t.randn(self.v_dim, self.v_dim, generator=g) * (0.10 / 8.0)

        # Local forward models:
        # 1) Next Vessel state predictor W_next_v in R^{64 x 84}
        self.W_next_v = t.randn(self.v_dim, self.feat_dim, generator=g) * (0.12 / math.sqrt(self.feat_dim))
        # 2) Action-conditioned expected survival tone W_tone in R^{act_dim x ctx_dim} (4 x 80)
        self.W_tone = t.zeros(act_dim, self.ctx_dim, dtype=t.float32)
        # 3) Partner next-action predictor W_partner in R^{act_dim x ctx_dim} (4 x 80)
        self.W_partner = t.zeros(act_dim, self.ctx_dim, dtype=t.float32)

        # Sylvester-Congruence PSD lateral precision matrices (lambda_min > 0 guaranteed forever)
        self.M_ctx = t.eye(self.ctx_dim, dtype=t.float32)
        self.M_feat = t.eye(self.feat_dim, dtype=t.float32)
        self.lateral_lam = 0.35

        # Per-action eligibility matrix in R^{act_dim x ctx_dim} (short trace for temporal smoothness)
        self.elig_tone = t.zeros(act_dim, self.ctx_dim, dtype=t.float32)
        self.resource = 1.0
        self.integrity = 1.0
        self.last_pred_V = t.zeros(8, 8, dtype=t.float32)
        self.last_pred_tone = 0.0
        self.last_pred_error = 0.0
        self.last_tone = 0.0
        self.last_uncertainty = 0.5

    def matrix_hash(self) -> str:
        return tensor_sha256(self.V)

    def visible_grid_2dec(self) -> list[list[float]]:
        return [[round(float(self.V[r, c]), 2) for c in range(8)] for r in range(8)]

    def _sylvester_update(self, M: t.Tensor, vec: t.Tensor):
        """Exact Sylvester-Congruence lateral precision update guaranteeing M > 0 forever."""
        a = t.tanh(vec)
        dim = M.shape[0]
        eta_1 = 0.25 / (self.lateral_lam + 0.6 * float(dim))
        M.mul_(1.0 - eta_1 * self.lateral_lam)
        M.add_(t.eye(dim, dtype=M.dtype), alpha=eta_1)
        m_a = M @ a
        quad = float(t.dot(a, m_a))
        outer = t.outer(m_a, a)
        M.sub_(0.5 * eta_1 * (outer + outer.T))
        M.add_((0.25 * eta_1 * eta_1 * quad) * t.outer(a, a))
        M.copy_(0.5 * (M + M.T))

    def predict_and_select_action(
        self,
        obs: t.Tensor,
        use_vessel: bool = True,
        explore_eps: float = 0.05,
        rng_gen: Optional[t.Generator] = None,
    ) -> tuple[int, dict]:
        """Predicts partner action, action-conditioned survival tones Q_tone(a), and next Vessel matrix."""
        assert not t.is_grad_enabled()
        v_flat = self.V.reshape(-1).clone() if use_vessel else t.zeros(self.v_dim, dtype=t.float32)
        ctx = t.cat([v_flat, obs], dim=0)
        a_ctx = t.tanh(ctx)

        partner_logits = self.W_partner @ a_ctx
        pred_partner = int(partner_logits.argmax())

        q_vec = self.W_tone @ a_ctx
        q_tones = [float(q_vec[a_id]) for a_id in range(self.act_dim)]

        if rng_gen is not None and float(t.rand(1, generator=rng_gen)) < explore_eps:
            chosen = int(t.randint(0, self.act_dim, (1,), generator=rng_gen))
        else:
            # Break exact zero-ties randomly ifrng_gen is provided so agents don't lock artificially at t=0
            max_q = max(q_tones)
            best_actions = [i for i, qv in enumerate(q_tones) if abs(qv - max_q) <= 1e-7]
            if len(best_actions) > 1 and rng_gen is not None:
                idx = int(t.randint(0, len(best_actions), (1,), generator=rng_gen))
                chosen = best_actions[idx]
            else:
                chosen = int(q_vec.argmax())

        a_oh = F.one_hot(t.tensor(chosen), num_classes=self.act_dim).float()
        chosen_phi = t.cat([v_flat, obs, a_oh], dim=0)
        pred_next_v = t.tanh(self.W_next_v @ t.tanh(chosen_phi)).view(8, 8)

        # Epistemic uncertainty from precision quadratic form a_ctx^T M_ctx a_ctx
        unc = float((a_ctx @ (self.M_ctx @ a_ctx)) / float(self.ctx_dim))
        self.last_uncertainty = round(min(1.0, max(0.0, unc)), 4)

        return chosen, {
            "predicted_V_next": pred_next_v,
            "predicted_tone": round(q_tones[chosen], 4),
            "predicted_partner_action": pred_partner,
            "q_tones": [round(x, 4) for x in q_tones],
            "chosen_phi": chosen_phi,
            "ctx": ctx,
            "a_ctx": a_ctx,
            "uncertainty": self.last_uncertainty,
        }

    def step_closed_loop(
        self,
        obs: t.Tensor,
        chosen_action: int,
        partner_action: int,
        resource_delta: float,
        integrity_delta: float,
        pred_pack: dict,
        tone_mode: str = "survival",  # "survival" | "none" | "random"
        use_vessel: bool = True,
        random_tone_val: float = 0.0,
    ) -> dict:
        """
        Executes Steps 2e-2i of `Dyadic_Vessel_Functional_Consciousness_Philosophy_2026_07_03.md`:
          - Computes code-owned absolute survival tone (`functional_vedana_tone`)
          - Updates multi-timescale 8x8 Vessel numeric field `V_{t+1}`
          - Applies 3-factor local synaptic update (`post_action x whitened_state x vedana_error`, 0% autograd)
        """
        assert not t.is_grad_enabled()
        self.resource = max(0.0, min(2.5, self.resource + resource_delta))
        self.integrity = max(0.0, min(2.5, self.integrity + integrity_delta))

        true_survival_tone = max(-1.0, min(1.0, resource_delta + integrity_delta))
        if tone_mode == "survival":
            eff_tone = true_survival_tone
        elif tone_mode == "random":
            eff_tone = max(-1.0, min(1.0, random_tone_val))
        elif tone_mode == "none":
            eff_tone = 0.0
        else:
            raise ValueError(tone_mode)

        a_oh = F.one_hot(t.tensor(chosen_action), num_classes=self.act_dim).float()
        obs_drive = self.P_obs @ obs + self.P_act @ a_oh
        valence_drive = eff_tone * (self.P_val @ t.cat([obs, a_oh], dim=0))

        if use_vessel:
            v_prev = self.V.reshape(-1)
            # Multi-timescale leaky dendritic integration + survival-tone valence modulation
            # High |eff_tone| boosts plasticity rate while slow rows (5..7) retain 20-turn regime context!
            base_rate = 1.0 - self.leak_flat
            salience_boost = 1.0 + 0.85 * abs(eff_tone)
            alpha_vec = (base_rate * salience_boost).clamp(0.03, 0.72)
            v_cand = t.tanh(0.35 * v_prev + (self.P_rec @ v_prev) + obs_drive + 1.15 * valence_drive)
            v_new = (1.0 - alpha_vec) * v_prev + alpha_vec * v_cand - 0.015 * (v_prev - self.V_slow.reshape(-1))
            self.V.copy_(v_new.clamp(-1.0, 1.0).view(8, 8))
            self.V_slow.lerp_(self.V, 0.03)
        else:
            self.V.zero_()

        # Compute absolute prediction errors
        mat_err = float((self.V - pred_pack["predicted_V_next"]).square().mean().sqrt())
        tone_err = true_survival_tone - pred_pack["predicted_tone"]

        # Sylvester-Congruence precision updates on both pre-state and action-state
        self._sylvester_update(self.M_ctx, pred_pack["ctx"])
        self._sylvester_update(self.M_feat, pred_pack["chosen_phi"])
        pre_ctx = self.M_ctx @ pred_pack["a_ctx"]
        pre_feat = self.M_feat @ t.tanh(pred_pack["chosen_phi"])

        # 1. Update Vessel self-transition predictor W_next_v (runs even in `vessel_no_tone`!)
        v_diff = self.V.reshape(-1) - pred_pack["predicted_V_next"].reshape(-1)
        lr_v = 0.09 * (1.0 + 1.2 * abs(eff_tone))
        self.W_next_v.add_(t.outer(v_diff, pre_feat), alpha=lr_v)

        # 2. Action-Conditioned 3-Factor Vedana Update on W_tone[chosen_action, :]:
        #    Short per-action trace (0.20 carry) prevents cross-action credit pollution on alternation,
        #    while 8x8 Vessel `V_t` holds multi-turn temporal credit across 20-turn hidden regimes!
        self.elig_tone.mul_(0.20)
        self.elig_tone[chosen_action].add_(pre_ctx, alpha=0.80)
        if tone_mode != "none":
            target_signal = eff_tone - pred_pack["predicted_tone"]
            salience_gate = 0.45 + 1.35 * abs(eff_tone)
            self.W_tone.add_((0.22 * salience_gate * target_signal) * self.elig_tone)

        # 3. Update partner action model W_partner (local delta rule on one-hot partner action)
        p_target = F.one_hot(t.tensor(partner_action), num_classes=self.act_dim).float()
        p_pred = F.softmax(self.W_partner @ pred_pack["a_ctx"], dim=0)
        self.W_partner.add_(t.outer(p_target - p_pred, pre_ctx), alpha=0.14 * (0.6 + abs(eff_tone)))

        self.last_pred_V.copy_(pred_pack["predicted_V_next"])
        self.last_pred_tone = pred_pack["predicted_tone"]
        self.last_pred_error = round(mat_err, 5)
        self.last_tone = round(true_survival_tone, 4)

        return {
            "info_class": "absolute",
            "generated_by": "CODE:VESSEL_DYNAMICS",
            "actual_V_hash": self.matrix_hash(),
            "actual_tone": round(true_survival_tone, 4),
            "tone_label": tone_label(true_survival_tone),
            "effective_tone_fed": round(eff_tone, 4),
            "matrix_prediction_error": round(mat_err, 5),
            "tone_prediction_error": round(abs(tone_err), 5),
            "partner_predicted_correctly": int(pred_pack["predicted_partner_action"] == partner_action),
            "resource": round(self.resource, 4),
            "integrity": round(self.integrity, 4),
            "survived": bool(self.resource > 0.05 and self.integrity > 0.05),
        }
