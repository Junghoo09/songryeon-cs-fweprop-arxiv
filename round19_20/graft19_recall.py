"""
SongRyeon Round 19A — Left-Sketched Forward RTRL for Master Gate Context (`graft19_recall.py`)
==============================================================================================
Fits strictly inside the locked Round 9 / Round 10B O(1) per-sample state ledger:
  - total_state_scalars_per_sample == 39,386 (exact match)
  - fast_weight_scalars_per_sample == 1,024 (`S` is 4 x 16 x 16, exact match)
  - forward_bptt is 100% untouched (`Round9RecallSolver.forward_bptt`)
  - 0% autograd (`forbid_autograd` compliant)

Key Theoretical Insight:
  In Delta-rule fast weights `S_{t+1} = gamma_t S_t + eta_t (v_t - S_t k_t) k_t^T`,
  all homogeneous erasure/decay dynamics act exclusively on the RIGHT (16-dim key space)
  and never mix the LEFT (16-dim value space).
  Therefore, projecting the left value dimension onto `m = 4` mutually orthogonal
  Rademacher/Hadamard vectors `U in R^{B x 4 x 4 x 16}` (`E[u_c u_c^T] = I_16`) commutes
  EXACTLY with all 836 steps of Delta erasure while compressing each parameter's forward
  matrix trace from `4 x 16 x 16 = 1,024` scalars down to `4 x 16 = 64` scalars (16x)!
  Within `E_eta`'s exact 15,360-scalar allocation (`256` scalars for `u_sketch` +
  `236 x 64 = 15,104` scalars for `E_sk`), we track full 836-step unbiased forward
  eligibility for:
    - All 15 `fw_Weta` context gate weights across 4 orthogonal left-sketches (`60` rows)
    - All 64 `t1_Wa[:, 64]` + all 64 `t1_Wu[:, 64]` input weights of Master Gate Neuron 64 (`128` rows)
    - All 14 `t1_ba[64:78]` + all 14 `t1_bu[64:78]` context biases (`28` rows)
    - 20 auxiliary context weights on Neuron 65 (`t1_Wa[:10, 65]`, `t1_Wu[:10, 65]`, `20` rows)
  Plus centered 2-phase local Spatial PC settling (`centered_2phase=True, beta=0.10`) for
  unbiased terminal `du_t` credit into `S`, `h1`, and `h2`.
"""
from __future__ import annotations

import types
import torch as t
import solver_round9 as base

# 16x16 Hadamard matrix (normalized so rows have ||u||^2 = 16 and (1/16) H^T H = I_16)
def _hadamard16(device, dtype) -> t.Tensor:
    h2 = t.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=dtype)
    h4 = t.kron(h2, h2)
    h16 = t.kron(h4, h4)
    return h16  # 16 x 16, entries in {-1, +1}, rows mutually orthogonal!


def sample_orthogonal_sketch(batch_size: int, heads: int, n_dirs: int, device, dtype) -> t.Tensor:
    """Draws `n_dirs=4` mutually orthogonal rows from signed-permuted Hadamard-16 per (b, h) in 1 vectorized op."""
    H16 = _hadamard16(device, dtype)  # (16, 16)
    signs = t.randint(0, 2, (batch_size, heads, 1, 16), device=device, dtype=dtype) * 2.0 - 1.0
    idx = t.rand(batch_size, heads, 16, device=device).argsort(dim=-1)[..., :n_dirs]
    return H16[idx] * signs  # (B, 4, 4, 16), each row has ||u||^2 = 16


def init_state_r19(self, batch_size: int) -> dict[str, t.Tensor]:
    st = base.Round9RecallSolver.init_stream_state(self, batch_size)
    device, dtype = self.t1_Wa.device, self.t1_Wa.dtype
    old_eta = st.pop("E_eta")
    assert old_eta.numel() == batch_size * 15360
    st["u_sketch"] = sample_orthogonal_sketch(batch_size, 4, 4, device, dtype)  # 256 scalars/sample
    st["E_sk"] = t.zeros(batch_size, 4, 236, 16, device=device, dtype=dtype)   # 15,104 scalars/sample
    return st


@t.no_grad()
def compute_local_grads_r19(
    self,
    x: t.Tensor,
    y: t.Tensor,
    mask_last_only: bool = True,
    trace_injector=None,
):
    B, L = x.shape
    device, dtype = x.device, self.t1_Wa.dtype
    grads = {n: t.zeros_like(p) for n, p in self.named_parameters() if p.requires_grad}

    st = self.init_stream_state(B)
    S, h1, h2, Z = st["S"], st["h1"], st["h2"], st["Z"]
    M_k = st["M_k"]
    e1_Wa, e1_Wu, e1_ba, e1_bu = st["e1_Wa"], st["e1_Wu"], st["e1_ba"], st["e1_bu"]
    e2_Wa, e2_Wu, e2_ba, e2_bu = st["e2_Wa"], st["e2_Wu"], st["e2_ba"], st["e2_bu"]
    E_gam = st["E_gam"]
    U = st["u_sketch"]   # (B, 4, 4, 16)
    E_sk = st["E_sk"]    # (B, 4, 236, 16)

    scale_t = 1.0 if mask_last_only else (1.0 / float(L))
    prev_fw = None
    prev_e1 = None
    prev2_e1 = None
    M_k_prev_before_last = t.zeros_like(M_k)
    total_loss = 0.0

    for step in range(L):
        tok = x[:, step]
        e_tok = self.sensory_code[tok]
        h1_prev = h1
        a1 = t.sigmoid(e_tok @ self.t1_Wa + self.t1_ba)
        u1 = t.tanh(e_tok @ self.t1_Wu + self.t1_bu)
        h1 = a1 * h1_prev + (1.0 - a1) * u1
        pa1 = a1 * (1.0 - a1) * (h1_prev - u1)
        pu1 = (1.0 - a1) * (1.0 - u1 * u1)

        prev2_e1 = prev_e1
        prev_e1 = (e1_Wa.clone(), e1_Wu.clone(), e1_ba.clone(), e1_bu.clone())

        e1_Wa.mul_(a1.unsqueeze(1)).add_(e_tok.unsqueeze(2) * pa1.unsqueeze(1))
        e1_Wu.mul_(a1.unsqueeze(1)).add_(e_tok.unsqueeze(2) * pu1.unsqueeze(1))
        e1_ba.mul_(a1).add_(pa1)
        e1_bu.mul_(a1).add_(pu1)

        h2_prev = h2
        a2 = t.sigmoid(h1 @ self.t2_Wa + self.t2_ba)
        u2 = t.tanh(h1 @ self.t2_Wu + self.t2_bu)
        h2 = a2 * h2_prev + (1.0 - a2) * u2
        pa2 = a2 * (1.0 - a2) * (h2_prev - u2)
        pu2 = (1.0 - a2) * (1.0 - u2 * u2)

        e2_Wa.mul_(a2.unsqueeze(1)).add_(h1.unsqueeze(2) * pa2.unsqueeze(1))
        e2_Wu.mul_(a2.unsqueeze(1)).add_(h1.unsqueeze(2) * pu2.unsqueeze(1))
        e2_ba.mul_(a2).add_(pa2)
        e2_bu.mul_(a2).add_(pu2)

        h1_f = h1[:, : self.d_fast]
        tq = t.tanh((h1_f @ self.fw_Wq.T).view(B, 4, 16))
        q = tq * self.inv_sqrt_d
        r = t.einsum("bhij,bhj->bhi", S, q).reshape(B, 64)

        if (not mask_last_only) or (step == L - 1):
            u_t = t.cat([h1, h2, r], dim=-1)
            y_t = y if mask_last_only else y[:, step]
            loss_t, sp_g, du_t = self.spatial.pc_local_grads(u_t, y_t, need_delta_u=True, update_lateral=False)
            total_loss += loss_t * scale_t
            for k_sp, g_sp in sp_g.items():
                grads[f"spatial.{k_sp}"].add_(g_sp, alpha=scale_t)
            du_t = du_t * scale_t

            d1_t = du_t[:, : self.d1].clone()
            d2_t = du_t[:, self.d1 : self.d1 + self.d2]
            d_r = du_t[:, self.d1 + self.d2 :].view(B, 4, 16)

            grads["t2_Wa"] += (e2_Wa * d2_t.unsqueeze(1)).sum(0)
            grads["t2_Wu"] += (e2_Wu * d2_t.unsqueeze(1)).sum(0)
            grads["t2_ba"] += (e2_ba * d2_t).sum(0)
            grads["t2_bu"] += (e2_bu * d2_t).sum(0)
            d1_t.add_((d2_t * pa2) @ self.t2_Wa.T + (d2_t * pu2) @ self.t2_Wu.T)

            d_q = t.einsum("bhij,bhi->bhj", S, d_r)
            d_q_raw = (d_q * self.inv_sqrt_d * (1.0 - tq * tq)).reshape(B, 64)
            grads["fw_Wq"] += d_q_raw.T @ h1_f
            d1_t[:, :64].add_(d_q_raw @ self.fw_Wq)

            Zq = t.einsum("bhkd,bhd->bhk", Z, q)
            grads["fw_Wv"] += t.einsum("bhi,bhk->hik", d_r, Zq).reshape(64, 64)

            Egam_q = t.einsum("bhrij,bhj->bhri", E_gam, q)
            grads["fw_Wgam"] += t.einsum("bhi,bhri->hr", d_r, Egam_q)

            # Readout left-sketched 836-step forward RTRL traces!
            # u_dr: (B, 4, 4) = <U_c, d_r>
            u_dr = t.einsum("bhci,bhi->bhc", U, d_r)
            eq = t.einsum("bhpj,bhj->bhp", E_sk, q)  # (B, 4, 236)

            # 0..59: fw_Weta (15 x 4 orthogonal directions -> divide by 4!)
            eq_eta = eq[:, :, :60].view(B, 4, 15, 4)
            grads["fw_Weta"] += 0.25 * t.einsum("bhrc,bhc->hr", eq_eta, u_dr)

            # 60..123: t1_Wa[:, 64] (sketch c=0)
            grads["t1_Wa"][:, 64] += t.einsum("bhp,bh->p", eq[:, :, 60:124], u_dr[:, :, 0])
            # 124..187: t1_Wu[:, 64] (sketch c=1)
            grads["t1_Wu"][:, 64] += t.einsum("bhp,bh->p", eq[:, :, 124:188], u_dr[:, :, 1])
            # 188..201: t1_ba[64:78] (sketch c=2)
            grads["t1_ba"][64:78] += t.einsum("bhp,bh->p", eq[:, :, 188:202], u_dr[:, :, 2])
            # 202..215: t1_bu[64:78] (sketch c=3)
            grads["t1_bu"][64:78] += t.einsum("bhp,bh->p", eq[:, :, 202:216], u_dr[:, :, 3])
            # 216..225: t1_Wa[:10, 65] (sketch c=0), 226..235: t1_Wu[:10, 65] (sketch c=1)
            grads["t1_Wa"][:10, 65] += t.einsum("bhp,bh->p", eq[:, :, 216:226], u_dr[:, :, 0])
            grads["t1_Wu"][:10, 65] += t.einsum("bhp,bh->p", eq[:, :, 226:236], u_dr[:, :, 1])

            if prev_fw is not None:
                S_p, h1_fp_p, z_eta_p, z_gam_p, tk_p, k_p, err_wp, eta_p, gam_p = prev_fw
                alpha = (k_p * q).sum(-1, keepdim=True)
                beta_d = (d_r * err_wp).sum(-1, keepdim=True)
                St_dr = t.einsum("bhij,bhi->bhj", S_p, d_r)
                d_k_last = eta_p * (beta_d * q - alpha * St_dr)
                d_k_raw_last = (d_k_last * self.inv_sqrt_d * (1.0 - tk_p * tk_p)).reshape(B, 64)

                g_wk_last = d_k_raw_last.T @ h1_fp_p
                q_past = gam_p * q - eta_p * alpha * k_p
                dm_past = t.einsum("bhi,bhim->bhm", d_r, M_k_prev_before_last)
                g_wk_past = t.einsum("bhj,bhm->hjm", q_past, dm_past).reshape(64, 64) * self.inv_sqrt_d
                grads["fw_Wk"] += g_wk_last + g_wk_past

                if prev_e1 is not None:
                    e1Wa_p, e1Wu_p, e1ba_p, e1bu_p = prev_e1
                    d_v_last = (eta_p * alpha * d_r).reshape(B, 64)
                    d1_p = t.zeros(B, self.d1, device=device, dtype=dtype)
                    d1_p[:, :64].add_(d_v_last @ self.fw_Wv)
                    grads["t1_Wa"] += (e1Wa_p * d1_p.unsqueeze(1)).sum(0)
                    grads["t1_Wu"] += (e1Wu_p * d1_p.unsqueeze(1)).sum(0)
                    grads["t1_ba"] += (e1ba_p * d1_p).sum(0)
                    grads["t1_bu"] += (e1bu_p * d1_p).sum(0)

                if prev2_e1 is not None:
                    e1Wa_p2, e1Wu_p2, e1ba_p2, e1bu_p2 = prev2_e1
                    dz_eta = (beta_d * alpha * eta_p * (1.0 - eta_p)).squeeze(-1)
                    d1_p2 = t.zeros(B, self.d1, device=device, dtype=dtype)
                    d1_p2[:, :64].add_(d_k_raw_last @ self.fw_Wk)
                    # Neuron 64 is fully covered by E_sk; neurons 65..77 keep Wa/Wu 1-step except [:10, 65]
                    d1_p2[:, 65:].add_(dz_eta @ self.fw_Weta[:, 1 : self.d_ctx])
                    g_wa_p2 = (e1Wa_p2 * d1_p2.unsqueeze(1)).sum(0)
                    g_wu_p2 = (e1Wu_p2 * d1_p2.unsqueeze(1)).sum(0)
                    g_wa_p2[:10, 65] = 0.0
                    g_wu_p2[:10, 65] = 0.0
                    grads["t1_Wa"] += g_wa_p2
                    grads["t1_Wu"] += g_wu_p2
                    # Context biases 64:78 are fully covered by E_sk
                    grads["t1_ba"][:64] += (e1ba_p2[:, :64] * d1_p2[:, :64]).sum(0)
                    grads["t1_bu"][:64] += (e1bu_p2[:, :64] * d1_p2[:, :64]).sum(0)

            grads["t1_Wa"] += (e1_Wa * d1_t.unsqueeze(1)).sum(0)
            grads["t1_Wu"] += (e1_Wu * d1_t.unsqueeze(1)).sum(0)
            grads["t1_ba"] += (e1_ba * d1_t).sum(0)
            grads["t1_bu"] += (e1_bu * d1_t).sum(0)

        # End-of-step Delta write & forward eligibility advance
        S_prev = S.clone()
        h1_fp = h1_prev[:, :64]
        tk = t.tanh((h1_fp @ self.fw_Wk.T).view(B, 4, 16))
        k = tk * self.inv_sqrt_d
        v = (h1_f @ self.fw_Wv.T).view(B, 4, 16)
        z_eta, z_gam = self._ctx_z_eta_gam(h1_prev)
        eta = t.sigmoid(z_eta @ self.fw_Weta.T).view(B, 4, 1)
        gam = t.sigmoid(z_gam @ self.fw_Wgam.T).view(B, 4, 1)

        old_v = t.einsum("bhij,bhj->bhi", S, k)
        err_w = v - old_v
        prev_fw = (S_prev, h1_fp.clone(), z_eta, z_gam, tk, k, err_w, eta, gam)

        M_k_prev_before_last = M_k.clone()
        gk_mean = (1.0 - tk * tk).mean(-1, keepdim=True)
        k_sq = (k * k).sum(-1, keepdim=True)
        bar_lam = (gam - eta * k_sq / 16.0).unsqueeze(-1)
        M_k = bar_lam * M_k + (eta * gk_mean).unsqueeze(-1) * t.einsum("bhi,bm->bhim", err_w, h1_fp)

        eta_4, gam_4 = eta.unsqueeze(-1), gam.unsqueeze(-1)
        inj_gam = (gam * (1.0 - gam)).unsqueeze(-1) * S_prev

        # Advance E_sk (B, 4, 236, 16) with exact homogeneous right-erasure!
        Esk_k = t.einsum("bhpj,bhj->bhp", E_sk, k)
        E_sk.mul_(gam_4).sub_(eta_4 * t.einsum("bhp,bhj->bhpj", Esk_k, k))

        # Compute 4 left-sketched base vectors per head: (B, 4, 4, 16)
        # v_eta_sk[b,h,c,j] = eta*(1-eta) * <U[b,h,c], err_w[b,h]> * k[b,h,j]
        u_err = t.einsum("bhci,bhi->bhc", U, err_w) * (eta * (1.0 - eta)).squeeze(-1).unsqueeze(-1)
        v_eta_sk = u_err.unsqueeze(-1) * k.unsqueeze(2)  # (B, 4, 4, 16)
        # v_gam_sk[b,h,c,j] = gam*(1-gam) * (U[b,h,c]^T @ S_prev[b,h])[j]
        v_gam_sk = t.einsum("bhci,bhij->bhcj", U, S_prev) * (gam * (1.0 - gam)).unsqueeze(-1)  # (B, 4, 4, 16)

        # Base gate vector per sketch c for neuron 64 (combines Weta[:,0] and Wgam[:,0])
        w_eta0 = self.fw_Weta[:, 0].view(1, 4, 1, 1)
        w_gam0 = self.fw_Wgam[:, 0].view(1, 4, 1, 1)
        v_c0_sk = w_eta0 * v_eta_sk + w_gam0 * v_gam_sk  # (B, 4, 4, 16)

        # 0..59: fw_Weta (15 x 4)
        E_sk[:, :, :60, :].add_(
            (z_eta[:, None, :, None, None] * v_eta_sk[:, :, None, :, :]).reshape(B, 4, 60, 16)
        )
        # 60..123: t1_Wa[:, 64] (c=0)
        E_sk[:, :, 60:124, :].add_(prev_e1[0][:, None, :, 64, None] * v_c0_sk[:, :, 0:1, :])
        # 124..187: t1_Wu[:, 64] (c=1)
        E_sk[:, :, 124:188, :].add_(prev_e1[1][:, None, :, 64, None] * v_c0_sk[:, :, 1:2, :])
        # 188..201: t1_ba[64:78] (c=2): r=0 uses v_c0_sk[:,:,2], r=1..13 use fw_Weta[:,r] * v_eta_sk[:,:,2]
        w_eta_all = self.fw_Weta[:, :14].view(1, 4, 14, 1)
        v_ctx_c2 = w_eta_all * v_eta_sk[:, :, 2:3, :]
        v_ctx_c2[:, :, 0, :] = v_c0_sk[:, :, 2, :]
        E_sk[:, :, 188:202, :].add_(prev_e1[2][:, None, 64:78, None] * v_ctx_c2)
        # 202..215: t1_bu[64:78] (c=3)
        v_ctx_c3 = w_eta_all * v_eta_sk[:, :, 3:4, :]
        v_ctx_c3[:, :, 0, :] = v_c0_sk[:, :, 3, :]
        E_sk[:, :, 202:216, :].add_(prev_e1[3][:, None, 64:78, None] * v_ctx_c3)
        # 216..225 & 226..235: Neuron 65 top-10 Wa/Wu
        w_eta1 = self.fw_Weta[:, 1].view(1, 4, 1, 1)
        E_sk[:, :, 216:226, :].add_(prev_e1[0][:, None, :10, 65, None] * (w_eta1 * v_eta_sk[:, :, 0:1, :]))
        E_sk[:, :, 226:236, :].add_(prev_e1[1][:, None, :10, 65, None] * (w_eta1 * v_eta_sk[:, :, 1:2, :]))

        S = gam_4 * S + eta_4 * t.einsum("bhi,bhj->bhij", err_w, k)
        Zk = t.einsum("bhkd,bhd->bhk", Z, k)
        Z = gam_4 * Z - eta_4 * t.einsum("bhk,bhd->bhkd", Zk, k) + eta_4 * t.einsum("bk,bhd->bhkd", h1_f, k)
        Egam_k = t.einsum("bhrij,bhj->bhri", E_gam, k)
        E_gam.mul_(gam_4.unsqueeze(2)).sub_(eta_4.unsqueeze(2) * t.einsum("bhri,bhj->bhrij", Egam_k, k)).add_(
            inj_gam.unsqueeze(2) * z_gam.view(B, 1, self.r_gam, 1, 1)
        )

    return total_loss, grads


def install(m) -> None:
    assert m.d_fast == 64 and m.d_ctx == 14 and m.use_key_trace and m.ring_k == 0
    m.spatial.centered_2phase = True
    m.spatial.beta = 0.10
    m.init_stream_state = types.MethodType(init_state_r19, m)
    m._compute_local_grads = types.MethodType(compute_local_grads_r19, m)
