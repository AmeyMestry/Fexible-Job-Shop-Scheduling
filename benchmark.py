"""
benchmark.py

Compare the MILP (Pyomo/HiGHS), GA and SA solvers across FJSP benchmark
instances (Brandimarte + Kacem): makespan, solver status, and wall-clock
time for each, plus each metaheuristic's gap relative to the MILP result.

Usage
-----
    python benchmark.py
        Run all Brandimarte + Kacem instances with default settings.

    python benchmark.py --instances mk01.txt kacem1.txt
        Run only the named instances (dataset is inferred automatically).

    python benchmark.py --milp-time 30 --ga-gen 100
        Shorten both solvers' budgets, e.g. for a quick smoke test.

Results are printed as a table and saved to --out (default
results/benchmark_results.csv).
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import pyomo.environ as pyo

from models.instance import make_instance
from models.fjsp import build_model
from metaheuristics.ga import run_ga
from metaheuristics.sa import run_sa

DATA_ROOT = Path(__file__).resolve().parent / "data"

DEFAULT_INSTANCES = (
    [("brandimarte", f"mk{n:02d}.txt") for n in range(1, 11)]
    + [("kacem", f"kacem{n}.txt") for n in range(1, 5)]
)


def solve_milp(instance, time_limit, mip_gap):
    model = build_model(instance)
    solver = pyo.SolverFactory("appsi_highs")
    solver.highs_options["time_limit"] = time_limit
    solver.highs_options["mip_rel_gap"] = mip_gap

    # On large instances the MILP may hit the time limit without ANY feasible
    # solution. The appsi/HiGHS interface then raises inside solve() while
    # trying to load a (non-existent) solution, which would otherwise crash the
    # whole sweep. Catch that case and record it as "noFeasibleSolution" so the
    # benchmark can carry on to the next instance and the metaheuristics.
    t0 = time.time()
    try:
        result = solver.solve(model)
        elapsed = time.time() - t0
        status = str(result.solver.termination_condition)
        makespan = pyo.value(model.Cmax) if model.Cmax.value is not None else None
    except (RuntimeError, ValueError) as exc:
        elapsed = time.time() - t0
        makespan = None
        status = f"noFeasibleSolution ({type(exc).__name__})"

    return makespan, status, elapsed


def solve_ga(instance, pop_size, generations, seed):
    t0 = time.time()
    _, makespan, _ = run_ga(instance, pop_size=pop_size, generations=generations, seed=seed)
    elapsed = time.time() - t0
    return makespan, elapsed


def solve_sa(instance, alpha, restarts, seed):
    t0 = time.time()
    _, makespan, _ = run_sa(instance, alpha=alpha, restarts=restarts, seed=seed)
    elapsed = time.time() - t0
    return makespan, elapsed


def resolve_instance_list(names):
    """Given bare filenames, figure out which data/<dataset>/ folder each
    lives in, so the caller doesn't have to specify it."""
    resolved = []
    for name in names:
        if (DATA_ROOT / "brandimarte" / name).exists():
            resolved.append(("brandimarte", name))
        elif (DATA_ROOT / "kacem" / name).exists():
            resolved.append(("kacem", name))
        else:
            raise FileNotFoundError(
                f"'{name}' not found in data/brandimarte or data/kacem"
            )
    return resolved


def run_benchmark(instances, milp_time, mip_gap, ga_pop, ga_gen, sa_alpha, sa_restarts, seed):
    rows = []
    for dataset, filename in instances:
        label = f"{dataset}/{filename}"
        print(f"Running {label} ...", flush=True)

        instance = make_instance(filename, dataset=dataset)

        milp_makespan, milp_status, milp_elapsed = solve_milp(instance, milp_time, mip_gap)
        ga_makespan, ga_elapsed = solve_ga(instance, ga_pop, ga_gen, seed)
        sa_makespan, sa_elapsed = solve_sa(instance, sa_alpha, sa_restarts, seed)

        ga_gap_pct = None
        sa_gap_pct = None
        if milp_makespan and ga_makespan:
            ga_gap_pct = round(100 * (ga_makespan - milp_makespan) / milp_makespan, 1)
        if milp_makespan and sa_makespan:
            sa_gap_pct = round(100 * (sa_makespan - milp_makespan) / milp_makespan, 1)

        # Best heuristic makespan for a quick at-a-glance winner column
        best_heuristic = min(
            [v for v in (ga_makespan, sa_makespan) if v is not None],
            default=None,
        )

        rows.append({
            "instance": label,
            "num_jobs": instance["num_jobs"],
            "num_machines": instance["num_machines"],
            "milp_makespan": milp_makespan,
            "milp_status": milp_status,
            "milp_time_s": round(milp_elapsed, 2),
            "ga_makespan": ga_makespan,
            "ga_time_s": round(ga_elapsed, 2),
            "ga_vs_milp_gap_%": ga_gap_pct,
            "sa_makespan": sa_makespan,
            "sa_time_s": round(sa_elapsed, 2),
            "sa_vs_milp_gap_%": sa_gap_pct,
            "best_heuristic_makespan": best_heuristic,
        })

        print(
            f"  MILP: {milp_makespan} ({milp_status}, {milp_elapsed:.1f}s)   "
            f"GA: {ga_makespan} ({ga_elapsed:.1f}s)   "
            f"SA: {sa_makespan} ({sa_elapsed:.1f}s)"
        )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Benchmark MILP vs GA on FJSP instances.")
    parser.add_argument("--milp-time", type=float, default=300.0,
        help="MILP solver time limit in seconds, per instance (default: 60)")
    parser.add_argument("--mip-gap", type=float, default=0.01,
        help="MILP relative optimality gap target (default: 0.01 = 1%%)")
    parser.add_argument("--ga-pop", type=int, default=60, help="GA population size (default: 60)")
    parser.add_argument("--ga-gen", type=int, default=200, help="GA generations (default: 200)")
    parser.add_argument("--sa-alpha", type=float, default=0.95,
        help="SA geometric cooling factor (default: 0.95)")
    parser.add_argument("--sa-restarts", type=int, default=1,
        help="SA independent restarts, best kept (default: 1)")
    parser.add_argument("--seed", type=int, default=42, help="GA/SA random seed (default: 42)")
    parser.add_argument("--instances", nargs="*", default=None,
        help="Subset of instance filenames to run, e.g. mk01.txt kacem1.txt "
             "(default: all Brandimarte + Kacem instances)")
    parser.add_argument("--out", type=str, default="results/benchmark_results.csv",
        help="Where to save the results CSV (default: results/benchmark_results.csv)")
    args = parser.parse_args()

    instances = (
        resolve_instance_list(args.instances) if args.instances else DEFAULT_INSTANCES
    )

    df = run_benchmark(
        instances, args.milp_time, args.mip_gap, args.ga_pop, args.ga_gen,
        args.sa_alpha, args.sa_restarts, args.seed,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print("\n" + df.to_string(index=False))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
