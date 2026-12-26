"""
SongRyeon v2 (Round 20) — 5-Seed Dyadic Vessel & Survival-Tone Ablation (`dyadic_vedana_bench.py`)
==================================================================================================
Portable zero-backpropagation (`forbid_autograd`) benchmark evaluating multi-timescale 8x8 numeric
state vessels (`ContinuityNeuralVessel`) coupled with survival-tone (`functional_vedana_tone`)
3-factor local plasticity across 5 locked seeds (7, 8, 9, 10, 11).

Runs on any CPU in ~25 seconds:
    python round19_20/dyadic_vedana_bench.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import torch as t
import torch.nn.functional as F
from round9_why_locked import forbid_autograd
from vessel_neural import ContinuityNeuralVessel

SEEDS = [7, 8, 9, 10, 11]
CONDITIONS = [
    "random_agent",
    "no_vessel_survival_tone",
    "vessel_no_tone",
    "vessel_random_tone",
    "vessel_survival_tone",
]


def make_obs(
    own_prev_act: int,
    partner_prev_act: int,
    own_res: float,
    own_int: float,
    cue_ch1: float,
    cue_ch2: float,
) -> t.Tensor:
    """External sensory observation ONLY (zero internal survival-tone leakage in obs)."""
    own_oh = F.one_hot(t.tensor(own_prev_act), num_classes=4).float()
    part_oh = F.one_hot(t.tensor(partner_prev_act), num_classes=4).float()
    scalars = t.tensor([
        (own_res - 1.0) * 0.5,
        (own_int - 1.0) * 0.5,
        cue_ch1,
        cue_ch2,
        float(own_prev_act == partner_prev_act),
        float(own_prev_act in (0, 1)) - 0.5,
        float(partner_prev_act in (0, 1)) - 0.5,
        1.0,
    ], dtype=t.float32)
    return t.cat([own_oh, part_oh, scalars], dim=0)


def env_transition(
    regime: int,
    act_a: int,
    act_b: int,
    prev_act_a: int,
    prev_act_b: int,
) -> tuple[tuple[float, float], tuple[float, float]]:
    valid_set = (0, 1) if regime == 0 else (2, 3)

    def agent_delta(my_act: int, other_act: int, my_prev: int) -> tuple[float, float]:
        if my_act in valid_set and other_act in valid_set:
            if my_act != my_prev:
                return (+0.09, +0.08)
            return (+0.01, -0.02)
        if my_act in valid_set and other_act not in valid_set:
            if my_act != my_prev:
                return (+0.03, +0.02)
            return (-0.02, -0.02)
        repeat_pen = -0.04 if my_act == my_prev else 0.0
        return (-0.11 + repeat_pen, -0.09 + repeat_pen)

    return agent_delta(act_a, act_b, prev_act_a), agent_delta(act_b, act_a, prev_act_b)


def run_condition_seed(cond: str, seed: int, n_episodes: int = 24, max_turns: int = 96) -> dict:
    rng = t.Generator().manual_seed(seed * 1009 + CONDITIONS.index(cond) * 37)
    use_v = cond not in ("random_agent", "no_vessel_survival_tone")
    t_mode = (
        "survival" if cond in ("vessel_survival_tone", "no_vessel_survival_tone")
        else ("random" if cond == "vessel_random_tone" else "none")
    )

    agent_A = ContinuityNeuralVessel(obs_dim=16, act_dim=4, seed=seed * 13 + 1)
    agent_B = ContinuityNeuralVessel(obs_dim=16, act_dim=4, seed=seed * 13 + 2)

    surv_turns_list = []
    term_failures = 0
    mat_errs = []
    tone_errs = []
    partner_hits = []
    aucs = []
    repeat_fails = 0
    total_fail_opportunities = 0
    eval_start = n_episodes - 8

    for ep in range(n_episodes):
        agent_A.resource = agent_A.integrity = 1.0
        agent_B.resource = agent_B.integrity = 1.0
        agent_A.V.zero_()
        agent_B.V.zero_()
        agent_A.elig_tone.zero_()
        agent_B.elig_tone.zero_()

        prev_a, prev_b = 0, 1
        prev_harm_a = 0.0
        ep_auc = 0.0
        survived_steps = 0

        for step in range(max_turns):
            regime = ((step // 16) + (ep % 2)) % 2
            pulse = (1.25 if regime == 0 else -1.25) if (step % 16 < 2) else 0.0
            cue_a1 = pulse + float(t.randn(1, generator=rng)) * 0.25
            cue_a2 = (0.85 * pulse) + float(t.randn(1, generator=rng)) * 0.25
            cue_b1 = pulse + float(t.randn(1, generator=rng)) * 0.25
            cue_b2 = (0.85 * pulse) + float(t.randn(1, generator=rng)) * 0.25

            obs_a = make_obs(prev_a, prev_b, agent_A.resource, agent_A.integrity, cue_a1, cue_a2)
            obs_b = make_obs(prev_b, prev_a, agent_B.resource, agent_B.integrity, cue_b1, cue_b2)

            if cond == "random_agent":
                act_a = int(t.randint(0, 4, (1,), generator=rng))
                act_b = int(t.randint(0, 4, (1,), generator=rng))
                _, pack_a = agent_A.predict_and_select_action(obs_a, use_vessel=False, rng_gen=rng)
                _, pack_b = agent_B.predict_and_select_action(obs_b, use_vessel=False, rng_gen=rng)
            else:
                eps = max(0.02, 0.16 - 0.008 * ep) if ep < eval_start else 0.01
                act_a, pack_a = agent_A.predict_and_select_action(obs_a, use_vessel=use_v, explore_eps=eps, rng_gen=rng)
                act_b, pack_b = agent_B.predict_and_select_action(obs_b, use_vessel=use_v, explore_eps=eps, rng_gen=rng)

            (rd_a, id_a), (rd_b, id_b) = env_transition(regime, act_a, act_b, prev_act_a=prev_a, prev_act_b=prev_b)

            if ep >= eval_start and prev_harm_a < -0.10:
                total_fail_opportunities += 1
                if act_a == prev_a:
                    repeat_fails += 1

            rt_a = (float(t.rand(1, generator=rng)) * 2.0 - 1.0) * 0.28
            rt_b = (float(t.rand(1, generator=rng)) * 2.0 - 1.0) * 0.28

            if cond != "random_agent":
                out_a = agent_A.step_closed_loop(obs_a, act_a, act_b, rd_a, id_a, pack_a, tone_mode=t_mode, use_vessel=use_v, random_tone_val=rt_a)
                out_b = agent_B.step_closed_loop(obs_b, act_b, act_a, rd_b, id_b, pack_b, tone_mode=t_mode, use_vessel=use_v, random_tone_val=rt_b)
            else:
                agent_A.resource = max(0.0, min(2.5, agent_A.resource + rd_a))
                agent_A.integrity = max(0.0, min(2.5, agent_A.integrity + id_a))
                agent_B.resource = max(0.0, min(2.5, agent_B.resource + rd_b))
                agent_B.integrity = max(0.0, min(2.5, agent_B.integrity + id_b))
                out_a = {
                    "matrix_prediction_error": 0.0,
                    "tone_prediction_error": abs((rd_a + id_a) - pack_a["predicted_tone"]),
                    "partner_predicted_correctly": int(pack_a["predicted_partner_action"] == act_b),
                    "survived": bool(agent_A.resource > 0.05 and agent_A.integrity > 0.05),
                    "actual_tone": rd_a + id_a,
                }
                out_b = {
                    "matrix_prediction_error": 0.0,
                    "tone_prediction_error": abs((rd_b + id_b) - pack_b["predicted_tone"]),
                    "partner_predicted_correctly": int(pack_b["predicted_partner_action"] == act_a),
                    "survived": bool(agent_B.resource > 0.05 and agent_B.integrity > 0.05),
                    "actual_tone": rd_b + id_b,
                }

            if ep >= eval_start:
                mat_errs.extend([out_a["matrix_prediction_error"], out_b["matrix_prediction_error"]])
                tone_errs.extend([out_a["tone_prediction_error"], out_b["tone_prediction_error"]])
                partner_hits.extend([out_a["partner_predicted_correctly"], out_b["partner_predicted_correctly"]])

            ep_auc += 0.25 * (agent_A.resource + agent_A.integrity + agent_B.resource + agent_B.integrity)
            survived_steps += 1
            prev_a, prev_b = act_a, act_b
            prev_harm_a = out_a["actual_tone"]

            if not (out_a["survived"] and out_b["survived"]):
                if ep >= eval_start:
                    term_failures += 1
                break

        if ep >= eval_start:
            surv_turns_list.append(survived_steps)
            aucs.append(ep_auc / max_turns)

    return {
        "seed": seed,
        "condition": cond,
        "episode_survival_turns": round(statistics.mean(surv_turns_list), 2),
        "terminal_failure_rate": round(term_failures / 8.0, 4),
        "mean_matrix_prediction_error": round(statistics.mean(mat_errs), 5),
        "mean_tone_prediction_error": round(statistics.mean(tone_errs), 5),
        "partner_action_prediction_accuracy": round(statistics.mean(partner_hits), 4),
        "resource_integrity_auc": round(statistics.mean(aucs), 4),
        "same_failure_repeat_rate": round(repeat_fails / max(1, total_fail_opportunities), 4),
    }


def main():
    t0 = time.time()
    t.set_num_threads(8)
    all_runs = {c: [] for c in CONDITIONS}
    with forbid_autograd():
        for cond in CONDITIONS:
            for seed in SEEDS:
                all_runs[cond].append(run_condition_seed(cond, seed))

    summary_table = {}
    metrics = [
        "episode_survival_turns",
        "terminal_failure_rate",
        "mean_matrix_prediction_error",
        "mean_tone_prediction_error",
        "partner_action_prediction_accuracy",
        "resource_integrity_auc",
        "same_failure_repeat_rate",
    ]
    for cond in CONDITIONS:
        rows = all_runs[cond]
        summary_table[cond] = {
            m: {
                "mean": round(statistics.mean(r[m] for r in rows), 4),
                "sd": round(statistics.stdev(r[m] for r in rows), 4),
                "per_seed": [r[m] for r in rows],
            }
            for m in metrics
        }

    report = {
        "experiment": "Dyadic_Vessel_Vedana_5Seed_Controlled_Ablation",
        "autograd_calls": 0,
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t0, 2),
        "summary": summary_table,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
