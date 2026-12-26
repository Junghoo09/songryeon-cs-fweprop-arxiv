"""
SongRyeon v2 (Round 19A) — Portable Locked-Harness 5-Seed Runner (`run_r19a_locked_5seed.py`)
=============================================================================================
Reproduces all 5-seed Round 19A benchmarks (`recall` at L=836, `ptb_clean`, `ptb_noisy` at 2%
analog state noise + 10% feedback mismatch, and `stream` A1->B->A2 continual streaming) against
the immutable SHA-256-locked `round9_why_locked.py` referee (`forbid_autograd` enforced).

Usage (requires CUDA GPU and `python prepare_datasets.py` executed once):
    python round19_20/run_r19a_locked_5seed.py [all|recall|ptb_clean|ptb_noisy|stream]
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data_arxiv"
OUT = ROOT / "results" / "round19a_repro_out"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np
import torch as t
import solver_round9 as base
import round9_why_locked as j
import graft19_recall as G19
import sylvester_plasticity19 as P19

SEEDS = [7, 8, 9, 10, 11]
EXPECTED_REFEREE_SHA256 = "31d97e456da38d844e03a3928f94935ab1deb18da86513afe487b40a975fdf14"
EXPECTED_SOLVER9_SHA256 = "82440462c90ae35aa5eb934772219dfac36d122c5e31aa042b2cb23f3fbd419b"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_locked_referee():
    assert sha256_file(ROOT / "round9_why_locked.py") == EXPECTED_REFEREE_SHA256, "round9_why_locked.py modified!"
    assert sha256_file(ROOT / "solver_round9.py") == EXPECTED_SOLVER9_SHA256, "solver_round9.py modified!"
    print("[REFEREE SHA-256 VERIFIED] Immutable Round 9 harness & base solver intact.", flush=True)


def guard(m):
    assert not t.is_grad_enabled() and all(x.grad is None for x in m.parameters())


def clean(m):
    guard(m)
    assert all(t.isfinite(x).all() for x in m.state_dict().values())


def save_json(path: Path, obj: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def noise(seed: int, offset: int = 0):
    return j.AnalogNoiseInjector(0.02, 0.1, device_seed=1000 + seed, noise_seed=9000 + seed + offset)


def eval_bpc(m, seed: int, noisy: bool, corpus: str = "ptb", split: str = "test", dev: str = "cuda") -> float:
    inj = noise(seed, 100000) if noisy else None
    return j.eval_lm_with_char_histogram(m, DATA, corpus, split, t.device(dev), noise_injector=inj, smoke=False)["bpc"]


def run_recall_5seeds(dev: str = "cuda"):
    results = []
    for seed in SEEDS:
        out_f = OUT / f"recall19_seed{seed}.json"
        t0 = time.time()
        m = base.build_recall_solver(seed=seed, key_mode="key_trace", device=dev)
        G19.install(m)
        ledger = j.inspect_state_ledger(m)
        assert ledger["total_state_scalars_per_sample"] == 39386
        assert ledger["fast_weight_scalars_per_sample"] == 1024

        rng = np.random.default_rng(seed)
        for _ in range(900):
            lv = int(rng.choice((6, 22, 70)))
            x, y, *_ = j.generate_overloaded_with_distance(32, lv, rng=rng, device=dev)
            loss = m.local_train_step(x, y)
            guard(m)
            assert math.isfinite(loss)

        clean(m)
        rng_ev = np.random.default_rng(7270 + seed * 131)
        hits, ow = [], []
        last_gates = {}
        for batch_idx in range(12):
            xe, ye, o, _, smask, nmask = j.generate_overloaded_with_distance(32, 270, rng=rng_ev, device=dev)
            assert xe.shape == (32, 836) and not (xe[:, :-2] == 510).any()
            pred = m.forward_bptt(xe, mask_last_only=True)
            hits.extend((pred.argmax(1) == ye).tolist())
            ow.extend(o.tolist())
            if batch_idx == 0:
                last_gates = m.measure_gate_selectivity(xe, smask, nmask)

        rec = {
            "seed": seed,
            "correct": int(sum(hits)),
            "n": len(hits),
            "acc_pct": round(100.0 * sum(hits) / len(hits), 2),
            "overwrite": [int(np.sum(np.array(hits)[np.array(ow, dtype=bool)])), int(sum(ow))],
            "gates": last_gates,
            "ledger_total_scalars": ledger["total_state_scalars_per_sample"],
            "elapsed_sec": round(time.time() - t0, 2),
        }
        save_json(out_f, rec)
        print(f"[RECALL19] seed={seed} {rec['correct']}/384 ({rec['acc_pct']}%) ({rec['elapsed_sec']}s)", flush=True)
        results.append(rec)
    return results


def run_ptb_5seeds(noisy: bool, dev: str = "cuda"):
    tag = "noisy" if noisy else "clean"
    results = []
    a, n = j.load_corpus_split(DATA, "ptb", "train", 64)
    assert n == 17428
    for seed in SEEDS:
        out_f = OUT / f"ptb19_{tag}_seed{seed}.json"
        t0 = time.time()
        cfg = {"analog_mode": "frontier"} if noisy else {"lr": 0.0015}
        m = base.build_unified_lm_solver(seed=seed, device=dev, analog_cfg=cfg)
        P19.install_sylvester_lateral(m)
        inj = noise(seed) if noisy else None
        opt = m._get_opt_lm()
        if noisy:
            P19.install_soft_lion(opt, m, tau=0.35, benna_fusi=False)
        init = opt.lr, opt.lr_map.copy()

        epochs = []
        for ep in range(1, 6):
            order = np.random.default_rng(100 * seed + ep).permutation(n)
            tr_losses = []
            for i in range(545):
                x, y = j.get_lm_batch(a, order[i * 32 : (i + 1) * 32], 64, dev)
                if inj:
                    inj.begin_step()
                f = 0.6 + 0.4 * math.cos(math.pi * ((ep - 1) * 545 + i) / 2724.0)
                opt.lr = init[0] * f
                opt.lr_map = {k: v * f for k, v in init[1].items()}
                opt.wd = 0.01
                st0 = m.init_stream_state(x.shape[0])
                loss, g, _ = m._unified_local_chunk(x, y, st0, noise_injector=inj)
                opt.step(m, g)
                guard(m)
                tr_losses.append(float(loss) / math.log(2))
            clean(m)
            min_eigs = [round(float(t.linalg.eigvalsh(getattr(m.spatial, f"M_lat_{k}")).min()), 5) for k in range(3)]
            t_bpc = eval_bpc(m, seed, False, "ptb", "test", dev=dev)
            nt_bpc = eval_bpc(m, seed, True, "ptb", "test", dev=dev) if noisy else None
            ep_rec = {
                "epoch": ep,
                "train_bpc": round(float(np.mean(tr_losses)), 4),
                "test_bpc": round(t_bpc, 4),
                "noisy_test_bpc": round(nt_bpc, 4) if nt_bpc is not None else None,
                "min_lateral_eigs": min_eigs,
            }
            epochs.append(ep_rec)
            print(f"[PTB19-{tag.upper()}] seed={seed} ep={ep} test={ep_rec['test_bpc']} noisy={ep_rec['noisy_test_bpc']} min_eig={min_eigs}", flush=True)

        rec = {"seed": seed, "noisy": noisy, "epochs": epochs, "elapsed_sec": round(time.time() - t0, 2)}
        save_json(out_f, rec)
        results.append(rec)
        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()
    return results


def run_stream_5seeds(dev: str = "cuda"):
    results = []
    for seed in SEEDS:
        for on in (False, True):
            out_f = OUT / f"stream19_on{int(on)}_seed{seed}.json"
            t0 = time.time()
            m = base.build_unified_lm_solver(seed=seed, device=dev, analog_cfg={"analog_mode": "frontier"})
            P19.install_sylvester_lateral(m)
            inj = noise(seed, 200000)
            opt = m._get_opt_lm()
            P19.install_soft_lion(opt, m, tau=0.45, benna_fusi=True)
            init = opt.lr, opt.lr_map.copy()
            state = m.init_stream_state(1)
            phases = []
            for stage, corpus in enumerate(["tinyshakespeare", "ptb", "tinyshakespeare"]):
                a, _ = j.load_corpus_split(DATA, corpus, "train", 64)
                offset = 10241 if stage == 2 else 0
                active = (stage == 0) or on
                frozen = {k: v.clone() for k, v in m.state_dict().items()} if not active else {}
                losses = []
                for i in range(160):
                    x, y = j.get_lm_batch(a[offset:], np.array([i]), 64, dev)
                    inj.begin_step()
                    loss, g, state = m._unified_local_chunk(x, y, state, noise_injector=inj)
                    if active:
                        f = 0.6 + 0.4 * math.cos(math.pi * (stage * 160 + i) / 479.0)
                        opt.lr = init[0] * f
                        opt.lr_map = {k: v * f for k, v in init[1].items()}
                        opt.step(m, g)
                    else:
                        for k, v in m.named_buffers():
                            v.copy_(frozen[k])
                    guard(m)
                    losses.append(loss / math.log(2))
                clean(m)
                phases.append({
                    "stage": stage,
                    "pre_bpc": round(float(np.mean(losses)), 4),
                    "A_val": round(eval_bpc(m, seed, True, "tinyshakespeare", "val", dev=dev), 4),
                    "B_val": round(eval_bpc(m, seed, True, "ptb", "val", dev=dev), 4),
                })
            rec = {"seed": seed, "on": on, "phases": phases, "elapsed_sec": round(time.time() - t0, 2)}
            save_json(out_f, rec)
            print(f"[STREAM19] seed={seed} on={on} phases={[(p['pre_bpc'], p['A_val'], p['B_val']) for p in phases]}", flush=True)
            results.append(rec)
    return results


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    verify_locked_referee()
    dev = "cuda" if t.cuda.is_available() else "cpu"
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    with j.forbid_autograd():
        if mode in ("recall", "all"):
            run_recall_5seeds(dev=dev)
        if mode in ("ptb_clean", "all"):
            run_ptb_5seeds(noisy=False, dev=dev)
        if mode in ("ptb_noisy", "all"):
            run_ptb_5seeds(noisy=True, dev=dev)
        if mode in ("stream", "all"):
            run_stream_5seeds(dev=dev)
    verify_locked_referee()
