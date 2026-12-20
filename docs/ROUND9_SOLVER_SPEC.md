# ROUND 9 SOLVER SPECIFICATION (`solver_round9.py`)

This specification defines the strict referee-solver contract between `round9_why_locked.py` (SHA-256 locked referee harness owned by `먹빛`) and `solver_round9.py` (implemented by `연서`).

## 0. Non-Negotiable Physical & Algorithmic Rules
1. **Zero Autograd in Local Paths**: Every `local_*` method (`local_train_step`, `local_grads_for_verify`, `local_lm_step`, `local_stream_step_b1`) runs inside `forbid_autograd()` and must leave `.grad is None` on all `nn.Parameter`s.
2. **Zero Undisclosed State**: Every persistent per-sample state tensor (including circular ring buffers for `"recent_4"` and `"recent_16"`) MUST be allocated and returned inside `init_stream_state(batch_size)` so the referee's state ledger measures 100% of true state scalars and bytes.
3. **Zero Hook Bypass / Zero Noise Discounting**:
   - In `Round9RecallSolver`, when `trace_injector is not None`, EVERY eligibility trace accumulator (`e1_Wa, e1_Wu, e1_ba, e1_bu, e2_Wa, e2_Wu, e2_ba, e2_bu, Z`, and when enabled `E_eta, E_gam, M_k`) MUST pass through `trace_injector` at every token `t`.
   - In `Round9UnifiedLMSolver`, when `noise_injector is not None`, EVERY temporal step (`h1, h2, S`), EVERY spatial settling tick (`xs[k]`), and EVERY feedback weight (`t2_Wa, t2_Wu, fw_Wq, spatial.W.*, spatial.W_out`) MUST pass through `noise_injector` with 0% discounting.

---

## 1. Required Factory 1: `build_recall_solver(...)`

```python
def build_recall_solver(
    vocab: int = 512,
    outputs: int = 16,
    fast_weight_budget: int = 1024,
    mode: str = "full",               # "full" | "no_gate_trace" | "onehot_gate"
    for_f64_verify: bool = False,
    gate_rank: Optional[int] = None,
    key_mode: str = "key_trace",      # "key_trace" | "1step" | "frozen_ortho" | "recent_4" | "recent_16"
    spatial_beta: Optional[float] = None,
    spatial_ticks: Optional[int] = None,
    seed: int = 7,
    device=None,
) -> nn.Module
```

### Mandatory Requirements on `Round9RecallSolver`:
1. **Identical Core Architecture & Initialization Across `key_mode`s**:
   - When seeded with `seed`, `sensory_code`, `t1_*`, `t2_*`, `fw_Wq`, `fw_Wk`, `fw_Wv`, `fw_Weta`, `fw_Wgam`, and `spatial.*` MUST receive the exact same initial tensors regardless of `key_mode` in `{"key_trace", "1step", "frozen_ortho", "recent_4", "recent_16"}` (use dedicated deterministic RNG seeding so optional buffer creation does not shift parameter initialization!).
2. **`key_mode` Implementations**:
   - `"frozen_ortho"`: `fw_Wk.requires_grad = False`; no `M_k` or ring buffer in `init_stream_state`.
   - `"1step"`: `fw_Wk` updated using only the `t = L - 2` write (`g_wk_last`); no `M_k` or ring buffer in `init_stream_state`.
   - `"key_trace"` (or `"default"`): Round 8.5 `M_k` (`(B, H, D, d_fast) = 4,096` scalars/sample) + `g_wk_last`.
   - `"recent_4"` / `"recent_16"`: Exact truncated `K`-write local key gradient (`K = 4` or `16`, no `M_k`).
     - Must allocate circular ring buffers in `init_stream_state(B)` storing the last `K` write steps (`rb_S`: `(B, K, H, D, D)`, `rb_h1fp`: `(B, K, d_fast)`, `rb_tk`: `(B, K, H, D)`, `rb_k`: `(B, K, H, D)`, `rb_errw`: `(B, K, H, D)`, `rb_eta`: `(B, K, H, 1)`, `rb_gam`: `(B, K, H, 1)`).
     - At query step `t = L - 1`, propagate `q_adj` (initialized to `q_{L-1}`) backward across the `min(K, L-1)` stored writes from most recent (`t-1`) to oldest (`t-K`):
       - `alpha = (k_tau * q_adj).sum(dim=-1, keepdim=True)`
       - `beta_d = (d_r * err_w_tau).sum(dim=-1, keepdim=True)`
       - `St_dr = einsum("bhij,bhi->bhj", S_prev_tau, d_r)`
       - `d_k = eta_tau * (beta_d * q_adj - alpha * St_dr)`
       - `d_k_raw = (d_k * inv_sqrt_d * (1 - tk_tau^2)).reshape(B, d_fw)`
       - `grads["fw_Wk"] += d_k_raw.T @ h1_fp_tau`
       - `q_adj = gam_tau * q_adj - eta_tau * alpha * k_tau`
3. **`spatial_beta` & `spatial_ticks` Overrides**:
   - If `spatial_beta is not None`, use `float(spatial_beta)` instead of default `1e-3 / 0.02`.
   - If `spatial_ticks is not None`, use `int(spatial_ticks)` instead of default `140 / 28`.
   - Also expose helper `set_spatial_ infer_params(beta: float, t_inf: int)` (or direct attributes `self.spatial.beta`, `self.spatial.t_inf`) so the referee can inspect gradients on a live trained model under both `(beta=0.001, t_inf=140)` and `(beta=0.02, t_inf=28)`.
4. **Analog Trace-Cell Error & Waveform Hook (`trace_injector`)**:
   - Both `local_train_step(x, y, trace_injector=None)` and `local_grads_for_verify(x, y, mask_last_only=True, trace_injector=None)` MUST accept optional `trace_injector=None`.
   - At each token `t`, every trace update of the form `E_new = decay * E_prev + inj` MUST route through `trace_injector` when `trace_injector is not None`:
     ```python
     # For 1st-order scalar/broadcast decay traces (e1_Wa, e1_Wu, e1_ba, e1_bu, e2_Wa, e2_Wu, e2_ba, e2_bu, M_k):
     e1_Wa = trace_injector.apply_accumulator("e1_Wa", e1_Wa_prev, decay_tensor, inj_tensor)
     ```
     And for rank-1 Household-contracted matrix traces (`Z`, `E_eta`, `E_gam`) where the ideal noiseless update is `E_ideal = gam * E_prev - eta * (E_prev @ k) @ k^T + inj`:
     ```python
     Z = trace_injector.apply_matrix_trace("Z", Z_prev, Z_ideal, gam_tensor, inj_tensor)
     ```
     (When `trace_injector is None`, zero overhead: execute ideal tensor updates in-place as before.)

---

## 2. Required Factory 2: `build_unified_lm_solver(...)`

```python
def build_unified_lm_solver(
    vocab: int = 256,
    outputs: int = 256,
    scale: str = "1.91M",
    variant: str = "full_online",     # "full_online" | "no_lateral_online" | "no_fw_online"
    analog_cfg: Optional[dict] = None,
    seed: int = 7,
    device=None,
) -> nn.Module
```

### Mandatory Orthogonal `analog_cfg` Keys on `Round9UnifiedLMSolver`:
In addition to legacy presets (`analog_mode="baseline_1phase"` and `analog_mode="frontier"`), `Round9UnifiedLMSolver` MUST honor explicit orthogonal keys in `analog_cfg` whenever provided (overriding preset defaults):
- `"use_bregman"`: `bool` (`False` -> Standard PC, `True` -> Activation-Derivative-Free Bregman PC)
- `"centered_2phase"`: `bool` (`False` -> 1-Phase `+beta`, `True` -> 2-Phase `+beta` and `-beta` with independent noise draws per phase)
- `"beta"`: `float` (e.g. `0.02` or `0.20`)
- `"optimizer"`: `str` (`"adam"` -> `LocalSynapseAdam(lr=lr or 0.001, elem_clip=0.05)` vs `"lion"` -> `LocalAnalogLion(lr=lr or 5.5e-4, beta1=0.9, beta2=0.99, wd=wd if wd is not None else 0.005)`)
- `"t_inf"`: `int` (settling ticks **per phase**: e.g., `1-Phase` with `t_inf=48` executes `48` total ticks; `2-Phase` with `t_inf=24` executes `2 × 24 = 48` total ticks; `1-Phase` with `t_inf=24` executes `24` total ticks!)
- `"rc_avg_window"`: `int` (default `12` when `noise_injector` is active or when specified)
- `"lr"`: `Optional[float]` (explicit base learning rate override, preserving `mup_scale` on `spatial.W.*` and `spatial.W_out`)
- `"wd"`: `Optional[float]` (optional weight decay override)

### Diagnostic Inspection Helper on `Round9UnifiedLMSolver`:
- Expose `get_hidden_decorrelation_stats(x: torch.Tensor) -> dict` (`@torch.no_grad()`): runs clean `forward_exact` on `x` (`(B, L)`) and returns per-spatial-layer `tanh(xs[k])` **participation ratio / effective rank** (`eff_rank_k`) and **mean off-diagonal absolute cosine similarity** (`mean_abs_cos_k`) so the referee can track representation collapse in `batch=1` streaming (`With Lateral` vs `No Lateral`).
