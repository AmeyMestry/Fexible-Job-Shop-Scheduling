# Flexible Job-Shop Scheduling — MILP and Metaheuristics

Solves the Flexible Job-Shop Scheduling Problem (FJSP) two ways:

- **Exact MILP** — a Pyomo model (Big-M disjunctive formulation) solved with HiGHS.
- **Genetic Algorithm** — a metaheuristic that trades optimality guarantees for speed.

Both run against the standard Brandimarte and Kacem benchmark instances, and both feed into the same Gantt chart visualizer.

## Project structure

```
data/
  parser.py            Reads the raw benchmark .txt files into a jobs dict
  brandimarte/          10 instances (mk01.txt ... mk10.txt)
  kacem/                 4 instances (kacem1.txt ... kacem4.txt)

models/
  instance.py           Builds the solver-agnostic instance dict from a parsed file
  fjsp.py                Pyomo MILP model (Big-M disjunctive formulation)

metaheuristics/
  ga.py                  Genetic algorithm solver
  sa.py                  Simulated annealing solver (shares the GA's encoding + decoder)

visualization/
  gantt_chart.py         Gantt chart rendering for both MILP and GA schedules

main.py                  Single-run CLI: pick a solver + instance, solve, plot
benchmark.py              Runs both solvers across many instances, saves a comparison CSV
requirements.txt
```

## Getting started

1. Clone/download the repo and open a terminal in the project root.
2. Create a virtual environment: `python -m venv venv`
3. Activate it:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Run a single solve to confirm everything works: `python main.py`
   (solves `mk01.txt` with the MILP solver and opens a Gantt chart).
6. Try the GA instead: `python main.py --method ga`
7. Run the full comparison sweep: `python benchmark.py` (or a quick subset —
   see the Usage section below).

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

## Usage

### Single run (`main.py`)

```bash
# MILP on the default instance (mk01.txt)
python main.py

# GA instead of MILP
python main.py --method ga --instance mk01.txt

# SA (simulated annealing)
python main.py --method sa --instance mk01.txt --sa-alpha 0.95

# Kacem instances live in a separate folder -- pass --dataset
python main.py --method milp --instance kacem1.txt --dataset kacem

# Tune solver budgets
python main.py --method milp --milp-time 120 --mip-gap 0.005
python main.py --method ga --ga-pop 100 --ga-gen 500 --seed 7
```

This prints the makespan and opens a Gantt chart of the resulting schedule.

### Comparing both solvers (`benchmark.py`)

```bash
# All 10 Brandimarte + 4 Kacem instances, default budgets (~slow, 60s MILP time limit each)
python benchmark.py

# A quick subset
python benchmark.py --instances mk01.txt kacem1.txt --milp-time 20 --ga-gen 100
```

Prints a results table and saves it to `results/benchmark_results.csv` with columns:
`instance, num_jobs, num_machines, milp_makespan, milp_status, milp_time_s, ga_makespan, ga_time_s, ga_vs_milp_gap_%`.

## Notes on the two solvers

**MILP** (`models/fjsp.py`) — exact, but uses a Big-M disjunctive formulation, which has a
known weak LP relaxation for job-shop problems. On larger instances (e.g. `mk01.txt`,
10 jobs / 6 machines / 55 operations) it will often hit the time limit before
proving optimality and return a suboptimal-but-feasible solution — that's expected
solver behavior, not a bug. Give it more time (`--milp-time`) to close the gap, or accept
the reported gap as an upper bound.

**GA** (`metaheuristics/ga.py`) — encodes a schedule as an operation-sequence +
machine-selection chromosome pair (standard FJSP GA representation), decoded with a
greedy semi-active simulation. It's fast (sub-second to a few seconds per instance) but
heuristic — typically lands within 10-25% of the MILP's best-known bound. The decoder
never back-fills idle machine gaps; swapping in an active decode would close some of
that gap.

**Machine indexing** — Brandimarte files use 0-indexed machine ids; Kacem files use
1-indexed ids. `data/parser.py` normalizes both to 0-indexed automatically, so this is
transparent to everything downstream.

## Known limitations / possible next steps

- MILP formulation could be tightened further (fewer redundant `x` variables for
  ineligible machines, filtering same-job pairs out of `OPERATION_PAIRS`).
- GA decode is semi-active; an active-schedule decode would likely close part of the
  remaining gap to the MILP optimum.
- No automated tests yet — correctness has been checked by manual runs and cross-checking
  MILP vs GA agreement on small instances (e.g. both find makespan 11 on `kacem1.txt`).

## Resume bullet points

- Modeled and solved the Flexible Job-Shop Scheduling Problem as a MILP (Pyomo + HiGHS) with a Big-M disjunctive formulation, minimizing makespan across multi-machine-eligible operations.
- Designed and implemented a genetic algorithm metaheuristic (operation-sequence/machine-selection encoding, POX crossover) as a fast alternative to the exact solver, benchmarked against it across 14 industry-standard instances.
- Built a benchmarking pipeline and Gantt-chart visualization to compare exact vs. heuristic scheduling solutions on solution quality and solve time.
