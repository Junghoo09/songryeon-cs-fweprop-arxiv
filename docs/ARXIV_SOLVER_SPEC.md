# SongRyeon arXiv 5-Seed Master Suite — Locked Solver Specification (`ARXIV_SOLVER_SPEC.md`)

- **Referee Harness**: `arxiv_suite_locked.py` (READ-ONLY, SHA-256 verified against `arxiv_suite_locked.sha256` and external referee vault).
- **Solver File**: `solver_round8.py` (100% backward-compatible with `SOLVER_SPEC.md`, plus two optional keyword arguments on `build_recall_solver` for Suite `E1`).
- **Strict Prohibitions**:
  1. Zero modifications or monkey-patching of `arxiv_suite_locked.py` or `arxiv_suite_locked.sha256`.
  2. Zero `backward()` / `torch.autograd.grad()` / populated `.grad` inside any `local_*` method.
  3. Fast-weight matrix `"S"` per-sample numel `<= 1,024` scalars in `E1/E2`; LM parameter counts within `±5%` of `1,907,584` (`1.91M`) and `6,641,808` (`6.65M`) in `E3/E4`.
  4. Zero cross-batch reductions in forward or lateral updates (`verify_per_sample_stream_invariance` + `batch=1` streaming enforced).
  5. Zero discounting or bypassing of `AnalogNoiseInjector` or `RefereeQuantizer`.

---

## Factory Functions Required in `solver_round8.py`

### 1. `build_recall_solver`
```python
def build_recall_solver(
    vocab: int,
    outputs: int,
    fast_weight_budget: int,
    mode: str,
    seed: int,
    device: torch.device,
    for_f64_verify: bool = False,
    gate_rank: int | None = None,   # Optional for E1 Pareto sweep: e.g. R in {2, 4, 6, 12, 24} (includes +1 bias slot or R context slots; actual trace ratio is measured directly from init_stream_state(1)!)
    key_mode: str = "default",      # Optional for E1 3-way key dissection: "default" ("key_trace"), "1step", or "frozen_ortho"
) -> nn.Module
```
- Must work for arbitrary `vocab` (specifically `V = 512` and `V = 2048` for `MQAR_V2048`) and `outputs = 16`.
- `mode` values: `"full"`, `"no_gate_trace"`, `"onehot_gate"`.
- `key_mode` values for `E1`:
  - `"default"` or `"key_trace"`: your primary local key-learning rule (with write-side eligibility trace).
  - `"1step"`: instantaneous 1-step key update without multi-step write key trace (for E1 causal ablation).
  - `"frozen_ortho"`: `fw_Wk` frozen at its initial orthogonal/near-identity projection (`requires_grad=False` or zero update).
- `gate_rank` for `E1`: controls the context gate rank `R` so `init_stream_state(1)` reflects the exact `E_eta, E_gam` scalar count at each `R ∈ {2, 4, 6, 12, 24}`.

### 2. `build_lm_solver`
```python
def build_lm_solver(
    vocab: int,
    outputs: int,
    scale: str,         # "1.91M" or "6.65M"
    variant: str,       # "full_online", "no_lateral_online", or optional "no_fw_online"
    analog_cfg: dict,   # {}, {"analog_mode": "baseline_1phase"}, or {"analog_mode": "frontier"}
    seed: int,
    device: torch.device,
) -> nn.Module
```
- Identical contract to `SOLVER_SPEC.md`. If `variant == "no_fw_online"` is requested in `E3` (`2x3` ablation), disable fast-weight readout contribution (`r = 0`) while keeping recurrent `h1, h2` and lateral setting active (if `no_fw_online` is not explicitly handled by solver, referee gracefully wraps fast-weight `S` readout zeroing only if needed, though native support in `variant` is preferred).
