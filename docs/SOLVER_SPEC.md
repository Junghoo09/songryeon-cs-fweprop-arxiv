# SongRyeon Round 8 — Locked Solver Specification (`SOLVER_SPEC.md`)

- **Referee Harness**: `benchmark_locked.py` (READ-ONLY, SHA-256 verified against `benchmark_locked.sha256` and external referee backup).
- **Solver File**: You MUST implement `solver_round8.py` ONLY.
- **Forbidden Actions**:
  1. Editing, copying-with-modifications, or monkey-patching `benchmark_locked.py` or `benchmark_locked.sha256`.
  2. Calling `backward()`, `torch.autograd.grad()`, or populating `.grad` inside any `local_*` method (enforced by `forbid_autograd()` + `.grad is None` checks).
  3. Exceeding `1,024` fast-weight scalars per sample in Gate 0/1 or exceeding `±5%` parameter budget of `1,907,584` (`1.91M`) / `6,641,808` (`6.65M`) in Gate 2/3.
  4. Cross-batch reductions in forward or lateral covariance (`verify_per_sample_stream_invariance` & Gate 2A `batch_size=1` continuous stream enforce per-sample online operation).
  5. Discounting or skipping `AnalogNoiseInjector` hooks in Gate 3.

---

## Required Factory Functions in `solver_round8.py`

### 1. `build_recall_solver(vocab: int, outputs: int, fast_weight_budget: int, mode: str, seed: int, device: torch.device, for_f64_verify: bool = False) -> nn.Module`
- Task vocabulary note (`V=512, outputs=16`): `<STORE>` (`508`) and `<NOISE>` (`509`) share the exact same 64-key pool (`0..63`) and 16-value pool (`64..79`); `<QUERY>` is `510`. (Because `64 > D=32`, unselective linear memory cannot partition `<STORE>` and `<NOISE>` into disjoint orthogonal subspaces without selective gating.)
- `mode` will be called by the harness with:
  - `"full"`: your full context-selective local model (`0% autograd`).
  - `"no_gate_trace"`: causal ablation with gate eligibility traces (`E_eta, E_gam`) disabled.
  - `"onehot_gate"`: token-ID gate ablation (no recurrent context bottleneck in gate).
- Required methods on the returned `nn.Module`:
  - `init_stream_state(batch_size: int) -> dict[str, torch.Tensor]`:
    Must return **ALL** persistent per-sample temporal tensors carried across time steps (`"S"` for the fast-weight matrix, `"h1"`, `"h2"`, plus every eligibility trace tensor). `"S"` per-sample numel MUST be `<= fast_weight_budget` (`1024`). All non-`S`, non-`h1/h2` tensors are counted toward `aux_trace_scalars_per_sample` (`trace_to_fastweight_area_ratio`).
  - `forward_bptt(x: torch.Tensor, mask_last_only: bool = True) -> torch.Tensor`:
    Exact differentiable forward pass returning logits `(B, outputs)` if `mask_last_only=True` else `(B, L, outputs)`. Used ONLY by the referee for Gate 0 `float64` autograd ground truth, `Solver_BPTT_Oracle` ceiling, and clean evaluation.
  - `local_grads_for_verify(x: torch.Tensor, y: torch.Tensor, mask_last_only: bool = True) -> dict[str, torch.Tensor]`:
    Runs under `forbid_autograd()`. Must return local gradient tensors for **100% of trainable parameters (`p.requires_grad=True`)** matching `dict(self.named_parameters())` keys with **ZERO omissions** (`fw_Wk`, `t1_*`, etc. included!).
  - `local_train_step(x: torch.Tensor, y: torch.Tensor) -> float`:
    Runs under `forbid_autograd()`. Computes local updates and steps synapse-local optimizer; returns scalar loss `float`.
  - `measure_gate_selectivity(x: torch.Tensor, store_val_mask: np.ndarray, noise_val_mask: np.ndarray) -> dict` *(optional diagnostic)*:
    Returns `{"eta_on_STORE_val": float, "eta_on_NOISE_val": float, "gam_on_NOISE_val": float}`.

---

### 2. `build_lm_solver(vocab: int, outputs: int, scale: str, variant: str, analog_cfg: dict, seed: int, device: torch.device) -> nn.Module`
- `scale`: `"1.91M"` (`1,907,584 ± 5%` params) or `"6.65M"` (`6,641,808 ± 5%` params).
- `variant`: `"full_online"` (with local lateral circuit) or `"no_lateral_online"` (lateral whitening disabled).
- `analog_cfg`: `{}` in Gate 2, or `{"analog_mode": "baseline_1phase"}` / `{"analog_mode": "frontier"}` in Gate 3.
- Required attributes & methods on the returned `nn.Module`:
  - `gate_traces_enabled: bool` — MUST be `True` (Gate 2B verifies time+space unification with context gate traces enabled!).
  - `init_stream_state(batch_size: int) -> dict[str, torch.Tensor]` — persistent online state for continuous streaming.
  - `forward_bptt(x: torch.Tensor, mask_last_only: bool = False) -> torch.Tensor` — clean logits `(B, L, outputs)`, strictly invariant across batch dimension (`verify_per_sample_stream_invariance`).
  - `forward_noisy(x: torch.Tensor, noise_injector: AnalogNoiseInjector) -> torch.Tensor` — live noisy forward evaluation routing temporal states through `noise_injector.corrupt_temporal_state(...)` and spatial hidden layers through `noise_injector.corrupt_spatial_tick_state(...)`.
  - `local_stream_step_b1(x1: torch.Tensor, y1: torch.Tensor, stream_state: dict) -> tuple[float, dict]`:
    Runs under `forbid_autograd()` in Gate 2A with `x1.shape == (1, 32)` (`batch_size == 1`), carrying `stream_state` continuously across 600 consecutive chunks (`19,200` tokens) and updating weights + lateral circuit purely online without divergence.
  - `local_lm_step(x: torch.Tensor, y: torch.Tensor, noise_injector: AnalogNoiseInjector | None = None) -> float`:
    Runs under `forbid_autograd()` in Gate 2B (`noise_injector=None`) and Gate 3 (`noise_injector` active).
    When `noise_injector is not None`:
      1. Call `noise_injector.corrupt_temporal_state(...)` on recurrent/fast-weight states at **every** token step `t = 0 .. L-1` (`>= 64` calls/step).
      2. Call `noise_injector.begin_settling_phase()` at the start of **each** spatial settling phase (`1` for single-phase, `2` for `+beta / -beta` symmetric settling).
      3. Call `noise_injector.corrupt_spatial_tick_state(...)` on every spatial layer state at **every** settling tick (`>= 10` calls/step).
      4. Obtain every feedback weight via `noise_injector.effective_feedback_weight(W, site_key)`.
