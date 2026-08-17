"""
main.py

Single entry point for the project: pick a solver (MILP or GA) and an
instance, run it, and plot the resulting schedule.

Examples
--------
    python main.py                                       # MILP on mk01.txt (default)
    python main.py --method ga --instance mk01.txt
    python main.py --method sa --instance mk01.txt
    python main.py --method milp --instance kacem1.txt --dataset kacem --milp-time 30
    python main.py --method ga --instance kacem2.txt --dataset kacem --ga-gen 300
    python main.py --method sa --instance mk02.txt --sa-alpha 0.97

For a side-by-side comparison across many instances instead of one run,
use benchmark.py.
"""

import argparse

import pyomo.environ as pyo

from models.instance import make_instance
from models.fjsp import build_model
from metaheuristics.ga import run_ga
from metaheuristics.sa import run_sa
from visualization.gantt_chart import plot_gantt, plot_gantt_schedule


def run_milp(instance, time_limit, mip_gap):
    model = build_model(instance)

    solver = pyo.SolverFactory("appsi_highs")
    solver.highs_options["time_limit"] = time_limit
    solver.highs_options["mip_rel_gap"] = mip_gap

    print("Solving with MILP (Pyomo/HiGHS)...")
    result = solver.solve(model, tee=True)

    status = result.solver.termination_condition
    print("Termination Condition:", status)

    if status in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit) \
            and model.Cmax.value is not None:
        print("Makespan:", pyo.value(model.Cmax))
        plot_gantt(model)
    else:
        print("No usable solution found.")


def run_ga_solver(instance, pop_size, generations, seed):
    print("Solving with GA...")
    schedule, makespan, history = run_ga(
        instance, pop_size=pop_size, generations=generations, seed=seed, verbose=True
    )
    print("Best makespan found by GA:", makespan)
    plot_gantt_schedule(
        schedule, instance["num_machines"],
        title=f"Flexible Job Shop Schedule (GA) - makespan={makespan}",
    )


def run_sa_solver(instance, alpha, moves_per_temp, restarts, seed):
    print("Solving with SA...")
    schedule, makespan, history = run_sa(
        instance, alpha=alpha, moves_per_temp=moves_per_temp,
        restarts=restarts, seed=seed, verbose=True,
    )
    print("Best makespan found by SA:", makespan)
    plot_gantt_schedule(
        schedule, instance["num_machines"],
        title=f"Flexible Job Shop Schedule (SA) - makespan={makespan}",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run the FJSP MILP or GA solver on a benchmark instance."
    )
    parser.add_argument("--method", choices=["milp", "ga", "sa"], default="milp")
    parser.add_argument("--instance", default="mk01.txt",
        help="Instance filename (default: mk01.txt)")
    parser.add_argument("--dataset", choices=["brandimarte", "kacem"], default="brandimarte",
        help="Dataset folder the instance lives in (default: brandimarte)")

    # MILP-specific options
    parser.add_argument("--milp-time", type=float, default=600.0,
        help="MILP solver time limit in seconds (default: 600)")
    parser.add_argument("--mip-gap", type=float, default=0.01,
        help="MILP relative optimality gap target (default: 0.01 = 1%%)")

    # GA-specific options
    parser.add_argument("--ga-pop", type=int, default=60, help="GA population size (default: 60)")
    parser.add_argument("--ga-gen", type=int, default=200, help="GA generations (default: 200)")

    # SA-specific options
    parser.add_argument("--sa-alpha", type=float, default=0.95,
        help="SA geometric cooling factor (default: 0.95)")
    parser.add_argument("--sa-moves", type=int, default=None,
        help="SA candidate moves per temperature level (default: auto ~2x #ops)")
    parser.add_argument("--sa-restarts", type=int, default=1,
        help="SA independent restarts, best kept (default: 1)")

    parser.add_argument("--seed", type=int, default=42, help="Random seed for GA/SA (default: 42)")

    args = parser.parse_args()

    instance = make_instance(args.instance, dataset=args.dataset)

    if args.method == "milp":
        run_milp(instance, args.milp_time, args.mip_gap)
    elif args.method == "ga":
        run_ga_solver(instance, args.ga_pop, args.ga_gen, args.seed)
    else:
        run_sa_solver(instance, args.sa_alpha, args.sa_moves, args.sa_restarts, args.seed)


if __name__ == "__main__":
    main()
