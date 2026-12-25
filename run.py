#!/usr/bin/env python3
"""
CLI entrypoint for LoopNest-Xe2 (Vulkan / Mesa ANV / Intel Arc B580).

Commands:
  probe     - Probe Intel Arc B580 Vulkan caps & cooperative matrix shapes
  verify    - Compile and numerically verify all Llama-3 kernels on B580
  explore   - Run automated LoopNest schedule exploration
  agent     - Run expert-guided DeepSeek V4.1 Flash 1214 optimization loop
  report    - Print full benchmark & OpenRouter spend summary table
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from llama3_kernels import build_llama3_suite
from openrouter_agent import ALLOWED_MODEL, HARD_BUDGET_USD, load_budget
from optimizer import evaluate_schedule, explore_kernel, load_kernel_result, run_agent_optimization
from vulkan_backend import probe_gpu


def cmd_probe(_args: argparse.Namespace) -> None:
    info = probe_gpu()
    print(json.dumps(info, indent=2))
    b = load_budget()
    print(f"\nOpenRouter lock: model={ALLOWED_MODEL} | spent=${b['spent_usd']:.6f} / ${HARD_BUDGET_USD:.2f} | calls={b['calls']}")


def cmd_verify(args: argparse.Namespace) -> None:
    suite = build_llama3_suite(args.kernels)
    ok_cnt = 0
    for name, tc in suite.items():
        res = evaluate_schedule(tc, tc.kernel.default_schedule, warmup=2, iters=5, tag="verify")
        if res["ok"] and res["verified"]:
            ok_cnt += 1
            print(f"[PASS] {name:18s} | {res['metrics'].summary()} | max_abs={res['max_abs_err']:.2e}")
        else:
            print(f"[FAIL] {name:18s} | {res.get('error')}")
    print(f"\nVerified {ok_cnt}/{len(suite)} Llama-3 kernels on Intel Arc B580 (Xe2 Mesa ANV).")
    if ok_cnt != len(suite):
        sys.exit(1)


def cmd_explore(args: argparse.Namespace) -> None:
    suite = build_llama3_suite(args.kernels)
    for _name, tc in suite.items():
        explore_kernel(tc, warmup=args.warmup, iters=args.iters)
    cmd_report(args)


def cmd_agent(args: argparse.Namespace) -> None:
    suite = build_llama3_suite(args.kernels)
    for _name, tc in suite.items():
        run_agent_optimization(tc, rounds=args.rounds, warmup=args.warmup, iters=args.iters)
    cmd_report(args)


def cmd_report(_args: argparse.Namespace) -> None:
    suite = build_llama3_suite(["all"])
    print("\n" + "=" * 108)
    print(f"{'Kernel':18s} | {'Base (us)':>10s} | {'Auto (us)':>10s} | {'Best (us)':>10s} | {'Speedup':>7s} | {'GB/s':>7s} | {'GFLOP/s':>8s} | {'SOL %':>6s} | {'Winner'}")
    print("-" * 108)
    total_base = 0.0
    total_best = 0.0
    for name in suite:
        d = load_kernel_result(name)
        if not d:
            print(f"{name:18s} | {'-':>10s} | {'-':>10s} | {'-':>10s} | {'-':>7s} | {'-':>7s} | {'-':>8s} | {'-':>6s} | (not run)")
            continue
        b_us = (d.get("baseline") or {}).get("time_us")
        a_us = (d.get("best_auto") or {}).get("time_us")
        best = d.get("best") or {}
        best_us = best.get("time_us")
        gbs = best.get("gb_s") or 0.0
        gflops = best.get("gflops") or 0.0
        sol = best.get("sol_pct") or 0.0
        stage = best.get("stage", "-")
        sp = (b_us / best_us) if (b_us and best_us) else 0.0
        if b_us and best_us:
            total_base += b_us
            total_best += best_us
        b_s = f"{b_us:10.2f}" if b_us else f"{'-':>10s}"
        a_s = f"{a_us:10.2f}" if a_us else f"{'-':>10s}"
        best_s = f"{best_us:10.2f}" if best_us else f"{'-':>10s}"
        print(f"{name:18s} | {b_s} | {a_s} | {best_s} | {sp:6.2f}x | {gbs:7.1f} | {gflops:8.1f} | {sol:5.1f}% | {stage}")
    print("-" * 108)
    if total_base and total_best:
        print(f"{'TOTAL (sum)':18s} | {total_base:10.2f} | {'':>10s} | {total_best:10.2f} | {total_base/total_best:6.2f}x |")
    b = load_budget()
    print(f"OpenRouter Spend ({ALLOWED_MODEL}): ${b['spent_usd']:.6f} / ${HARD_BUDGET_USD:.2f} USD across {b['calls']} calls "
          f"({b['prompt_tokens']} prompt, {b['completion_tokens']} completion, {b['cached_tokens']} cached tokens)")
    print("=" * 108)


def main() -> None:
    p = argparse.ArgumentParser(description="LoopNest-Xe2 Vulkan Llama-3 Optimizer")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_probe = sub.add_parser("probe")
    sp_probe.set_defaults(func=cmd_probe)

    sp_ver = sub.add_parser("verify")
    sp_ver.add_argument("--kernels", nargs="+", default=["all"])
    sp_ver.set_defaults(func=cmd_verify)

    sp_exp = sub.add_parser("explore")
    sp_exp.add_argument("--kernels", nargs="+", default=["all"])
    sp_exp.add_argument("--warmup", type=int, default=4)
    sp_exp.add_argument("--iters", type=int, default=15)
    sp_exp.set_defaults(func=cmd_explore)

    sp_ag = sub.add_parser("agent")
    sp_ag.add_argument("--kernels", nargs="+", default=["all"])
    sp_ag.add_argument("--rounds", type=int, default=3)
    sp_ag.add_argument("--warmup", type=int, default=5)
    sp_ag.add_argument("--iters", type=int, default=20)
    sp_ag.set_defaults(func=cmd_agent)

    sp_rep = sub.add_parser("report")
    sp_rep.set_defaults(func=cmd_report)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
