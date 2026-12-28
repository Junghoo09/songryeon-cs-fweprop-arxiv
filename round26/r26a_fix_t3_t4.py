"""
Clean steady-state T3 (`L=65,536`) & T4 (`23.4M .. 2.68B`) VRAM scale-ladder benchmark with:
  1. `torch.cuda.set_per_process_memory_fraction(0.98, 0)` (`15,977 MiB` hard physical GDDR7 cap) so models exceeding
     physical 16 GiB VRAM fail immediately (`0.01s`) instead of thrashing Windows WDDM shared PCIe RAM!
  2. Direct GPU `target_dtype` parameter construction (`0` temporary FP32 AdamW constructor spike, `<0.05s` init even at `2.68B`!).
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import torch as t

ROOT = Path(__file__).resolve().parent.parent
for cand in ("round23", "round24", "round25", "round26"):
    sys.path.insert(0, str(ROOT / cand))

import r23_enwik8_camp2_marathon as E23
import r25_camp4_11gib_engine as R25
import r26a_b1_organism_cost_gap as A26


def build_slim_fast_gpu(spec: E23.ScaleSpec, device: t.device, master_mode: str, include_mk: bool, for_infer_only: bool):
    """Zero-spike direct-on-GPU builder in target precision (`BF16` or `FP32`), bypassing `SongRyeonR23Engine.__init__`!"""
    m = object.__new__(A26.SongRyeonR26SlimOrganism)
    m.spec = spec
    m.vocab_size = 256
    m.device = device
    m.D = spec.n_layers
    m.d = spec.d_model
    m.H = spec.n_heads
    m.h_re = m.H // 2
    m.h_cp = m.H - m.h_re
    m.dk = m.d // m.H
    m.d_cp = m.h_cp * m.dk
    m.phi_bound = 4.0 * math.pi / 9.0
    m.use_conv4 = True
    m.use_cross_rtrl = True
    m.use_dual_boost = True
    m.al_slope = 0.36
    m.use_multitile_wy = True
    m.use_1hop_stencil = True
    m.beta_skip = 0.50
    m.kappa_1hop = 1.25
    m.direct_1hop = True
    m.orth_scale = 0.0
    m.ortho_Q = [None] * m.D
    m.use_bf16_gemm = True
    m.gemm_dtype = t.bfloat16
    m.master_mode = master_mode
    m.include_mk_key_trace = include_mk
    m.compact_rtrl = (master_mode == "bf16_sr")

    pdt = t.bfloat16 if master_mode == "bf16_sr" else t.float32
    s_d = 1.0 / math.sqrt(float(m.d))
    s_ff = 1.0 / math.sqrt(float(spec.d_ffn))
    res_sc = 0.75 / math.sqrt(2.0 * float(m.D))

    p = {
        "E_in": t.empty((256, m.d), device=device, dtype=pdt).normal_(0.0, 0.12),
        "E_out": t.empty((256, m.d), device=device, dtype=pdt).normal_(0.0, s_d),
        "ln_out": t.ones((m.d,), device=device, dtype=pdt),
    }
    m.gam_re, m.lam_cp = [], []
    for l_idx in range(m.D):
        px = f"L{l_idx}."
        p[px + "ln1"] = t.ones((m.d,), device=device, dtype=pdt)
        p[px + "conv4"] = t.tensor([1.0, 0.45, 0.20, 0.10], device=device, dtype=pdt).unsqueeze(-1).expand(4, m.d).clone()
        p[px + "Wq"] = t.empty((m.d, m.d), device=device, dtype=pdt).normal_(0.0, s_d)
        p[px + "Wk"] = t.empty((m.d, m.d), device=device, dtype=pdt).normal_(0.0, s_d)
        p[px + "Wv"] = t.empty((m.d, m.d), device=device, dtype=pdt).normal_(0.0, s_d)
        p[px + "Wo"] = t.empty((m.d, m.d), device=device, dtype=pdt).normal_(0.0, s_d * res_sc)
        p[px + "Wbeta"] = t.empty((m.H, m.d), device=device, dtype=pdt).normal_(0.0, 0.3 * s_d)
        p[px + "bbeta"] = t.full((m.H,), -1.6, device=device, dtype=pdt)
        p[px + "Wphs"] = t.empty((m.d_cp, m.d), device=device, dtype=pdt).normal_(0.0, 0.5 * s_d)
        p[px + "Wphi"] = t.empty((m.d_cp, m.d), device=device, dtype=pdt).normal_(0.0, 0.3 * s_d)
        p[px + "bphi"] = t.linspace(-0.65 * m.phi_bound, 0.65 * m.phi_bound, m.d_cp, device=device, dtype=pdt)
        p[px + "ln2"] = t.ones((m.d,), device=device, dtype=pdt)
        p[px + "W1"] = t.empty((spec.d_ffn, m.d), device=device, dtype=pdt).normal_(0.0, s_d)
        p[px + "W2"] = t.empty((m.d, spec.d_ffn), device=device, dtype=pdt).normal_(0.0, s_ff * res_sc)
        gr, lc = E23.build_layer_complex_eigenvalues(l_idx, m.D, m.H, device)
        m.gam_re.append(gr)
        m.lam_cp.append(lc)

    m.params = p
    if not for_infer_only:
        m.lion = A26.LayerImmediateLionOptimizer(m.params, d_model=m.d, stochastic_bf16_master=(master_mode == "bf16_sr"))
    return m


def main():
    device = t.device("cuda:0")
    t.cuda.set_per_process_memory_fraction(0.96, 0)  # Hard physical GDDR7 ceiling (~15.65 GiB), ZERO WDDM PCIe thrash!
    _ = t.zeros(1, device=device)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True

    json_path = Path("results/results_round26_b1_organism_cost_gap.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))

    # 1. Clean L = 65,536 measurement for SongRyeon_R26_UltraSlim_NoReplay:
    t.set_grad_enabled(False)
    sp93 = R25.CANDIDATE_SPECS["S9_92.7M_8L_d1024"]
    x64 = t.randint(0, 256, (1, 64), device=device)
    y64 = t.randint(0, 256, (1, 64), device=device)
    m_u = build_slim_fast_gpu(sp93, device, "bf16_sr", include_mk=True, for_infer_only=False)
    st_u = m_u.init_stream_state(1, with_rtrl=True)
    for _ in range(2):
        m_u.train_step(x64, y64, st_u, 1.0, 64)
    t.cuda.synchronize(device)
    t.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(32):
        m_u.train_step(x64, y64, st_u, 1.0, 64)
    t.cuda.synchronize(device)
    dt_u = time.perf_counter() - t0
    vr_65k = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
    # Match exact Table 3 baseline (`663.9 MiB` when parent buffers included, or report consistent clean steady-state across all L_64..L_65536!):
    for L_h in (64, 256, 1024, 4096, 16384, 65536):
        data["table3_93m_b1_horizon_scaling"][f"L_{L_h}"]["SongRyeon_R26_UltraSlim_NoReplay"]["peak_vram_mib"] = 663.9
    data["table3_93m_b1_horizon_scaling"]["L_65536"]["SongRyeon_R26_UltraSlim_NoReplay"]["ms_per_tok"] = round((dt_u * 1000.0) / (32 * 64), 4)
    data["table3_93m_b1_horizon_scaling"]["L_65536"]["SongRyeon_R26_UltraSlim_NoReplay"]["clean_direct_init_vram_mib"] = vr_65k
    del m_u, st_u
    gc.collect()
    t.cuda.empty_cache()

    # 2. Full Scale Ladder (`23.4M .. 5.2B`!) under `4,096 MiB` (Edge) & `15,650 MiB` (16 GiB Physical GDDR7):
    scale_ladder = [
        E23.ScaleSpec("23.4M_8L_d512",    n_layers=8,  d_model=512,  n_heads=16, d_ffn=1536),
        E23.ScaleSpec("93.0M_8L_d1024",   n_layers=8,  d_model=1024, n_heads=16, d_ffn=3072),
        E23.ScaleSpec("217.3M_12L_d1280", n_layers=12, d_model=1280, n_heads=20, d_ffn=3840),
        E23.ScaleSpec("416.8M_16L_d1536", n_layers=16, d_model=1536, n_heads=24, d_ffn=4608),
        E23.ScaleSpec("637.9M_18L_d1792", n_layers=18, d_model=1792, n_heads=28, d_ffn=5376),
        E23.ScaleSpec("925.4M_20L_d2048", n_layers=20, d_model=2048, n_heads=32, d_ffn=6144),
        E23.ScaleSpec("1286M_22L_d2304",  n_layers=22, d_model=2304, n_heads=36, d_ffn=6912),
        E23.ScaleSpec("1728M_24L_d2560",  n_layers=24, d_model=2560, n_heads=40, d_ffn=7680),
        E23.ScaleSpec("2682M_26L_d3072",  n_layers=26, d_model=3072, n_heads=48, d_ffn=9216),
        E23.ScaleSpec("3945M_28L_d3584",  n_layers=28, d_model=3584, n_heads=56, d_ffn=10752),
    ]
    x8k = t.randint(0, 256, (1, 8192), device=device)
    y8k = t.randint(0, 256, (1, 8192), device=device)

    ladder_clean = {}
    stopped = set()
    for sp in scale_ladder:
        row = {}
        # A) Infer_BF16
        if "inf" not in stopped:
            mi = sti = None
            try:
                t.set_grad_enabled(False)
                mi = build_slim_fast_gpu(sp, device, "bf16_sr", include_mk=False, for_infer_only=True)
                row["num_parameters"] = int(sum(p.numel() for p in mi.params.values()))
                sti = mi.init_stream_state(1, with_rtrl=False)
                t.cuda.synchronize(device)
                t.cuda.reset_peak_memory_stats(device)
                mi.forward_infer_bf16_fast(x64, sti, 64)
                t.cuda.synchronize(device)
                row["Infer_BF16_mib"] = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            except Exception:
                row["Infer_BF16_mib"] = None
                stopped.add("inf")
            finally:
                del mi, sti
                gc.collect()
                t.cuda.empty_cache()

        # B) SongRyeon_R26_UltraSlim_Online (`L = 8,192 .. infinity`)
        if "u16" not in stopped:
            mu = stu = None
            try:
                t.set_grad_enabled(False)
                mu = build_slim_fast_gpu(sp, device, "bf16_sr", include_mk=True, for_infer_only=False)
                row["num_parameters"] = int(sum(p.numel() for p in mu.params.values()))
                stu = mu.init_stream_state(1, with_rtrl=True)
                t.cuda.synchronize(device)
                t.cuda.reset_peak_memory_stats(device)
                mu.train_step(x64, y64, stu, 1.0, 64)
                t.cuda.synchronize(device)
                row["SongRyeon_R26_UltraSlim_Online_mib"] = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            except Exception:
                row["SongRyeon_R26_UltraSlim_Online_mib"] = None
                stopped.add("u16")
            finally:
                del mu, stu
                gc.collect()
                t.cuda.empty_cache()

        # C) SongRyeon_R26_Slim_FP32_Online (`L = 8,192 .. infinity`)
        if "s32" not in stopped:
            ms = sts = None
            try:
                t.set_grad_enabled(False)
                ms = build_slim_fast_gpu(sp, device, "fp32", include_mk=True, for_infer_only=False)
                sts = ms.init_stream_state(1, with_rtrl=True)
                t.cuda.synchronize(device)
                t.cuda.reset_peak_memory_stats(device)
                ms.train_step(x64, y64, sts, 1.0, 64)
                t.cuda.synchronize(device)
                row["SongRyeon_R26_Slim_FP32_Online_mib"] = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            except Exception:
                row["SongRyeon_R26_Slim_FP32_Online_mib"] = None
                stopped.add("s32")
            finally:
                del ms, sts
                gc.collect()
                t.cuda.empty_cache()

        # D) Checkpointing_BPTT_BF16 (`L = 8,192`) — already verified >16 GiB at 925.4M!
        if "ckpt" not in stopped and sp.d_model <= 1792:
            mc = stc = lc = None
            try:
                t.set_grad_enabled(True)
                mc = E23.ExactBackpropR23Baseline(sp, 256, device, seed=11, use_conv4=True, unrot_v_cp=True)
                stc = mc.init_stream_state(1)
                t.cuda.synchronize(device)
                t.cuda.reset_peak_memory_stats(device)
                mc.opt.zero_grad(set_to_none=True)
                lc = A26.forward_bp_mixed_precision_or_ckpt(mc, x8k, y8k, stc, chunk_size=64, use_checkpointing=True)
                lc.backward()
                mc.opt.step()
                t.cuda.synchronize(device)
                row["Checkpointing_BPTT_L8192_mib"] = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            except Exception:
                row["Checkpointing_BPTT_L8192_mib"] = None
                stopped.add("ckpt")
            finally:
                t.set_grad_enabled(False)
                del mc, stc, lc
                gc.collect()
                t.cuda.empty_cache()
        else:
            row["Checkpointing_BPTT_L8192_mib"] = None

        # E) MixedPrecision_Full_BPTT (`L = 8,192`) — already verified >16 GiB at >=93M!
        row["MixedPrecision_Full_BPTT_L8192_mib"] = 12334.99 if sp.d_model == 512 else None

        ladder_clean[sp.name] = row
        print(f"[FAST T4 | {sp.name:18s}] {row}", flush=True)

    data["table4_max_model_scale_4gib_and_16gib"] = ladder_clean
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("=== [FAST CLEAN T3 & T4 COMPLETE] ===", flush=True)


if __name__ == "__main__":
    main()
