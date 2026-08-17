"""
sa.py

Simulated Annealing (SA) for the Flexible Job-Shop Scheduling Problem (FJSP).

This solver deliberately reuses the *same* solution encoding and decoder as
the genetic algorithm in `metaheuristics/ga.py`, so the two metaheuristics are
directly comparable and share a single, already-validated schedule builder:

  - OS (Operation Sequence): permutation-with-repetition of job ids, length =
    total number of operations. Reading it left to right and taking each job's
    next un-scheduled operation yields a precedence-feasible operation order.

  - MS (Machine Selection): one integer per operation (aligned with
    instance["operations"]); the value is an *index into that operation's
    eligible-machine list*, so any value in [0, len(eligible)) is feasible.

An SA "state" is therefore just an Individual(os, ms) (imported from ga.py),
and its "energy" is the makespan produced by ga.decode(). Because the decoder
always returns a feasible schedule, every neighbour SA visits is feasible too
-- no repair step is ever needed.

Neighbourhood (a random local move applied to a copy of the current state):
  - OS swap  : exchange two positions in the OS vector.
  - OS insert: remove one gene and re-insert it at another position.
  - MS reset : reassign one operation to a different eligible machine.
Moves are chosen at random each step; MS moves are only possible for
operations that actually have more than one eligible machine.

Cooling schedule: classic geometric cooling, T_{k+1} = alpha * T_k, with a
fixed number of candidate moves evaluated at each temperature level. The
initial temperature is, by default, auto-calibrated from the average uphill
move size on a short random walk so that ~80% of worsening moves are accepted
at the start (a standard, instance-robust way to set T0).

Acceptance: Metropolis rule -- always accept an improving or equal move; accept
a worsening move of size dE with probability exp(-dE / T).

Usage
-----
    from models.instance import make_instance
    from metaheuristics.sa import run_sa

    instance = make_instance("mk01.txt")
    best_schedule, best_makespan, history = run_sa(instance, seed=42)
"""

import math
import random

from metaheuristics.ga import (
    Individual,
    decode,
    _build_op_index,
    _job_op_counts,
    random_os,
    random_ms,
)


# --------------------------------------------------------------------------
# Neighbourhood moves (each returns a NEW Individual; inputs are untouched)
# --------------------------------------------------------------------------

def _move_os_swap(state):
    os_new = list(state.os)
    if len(os_new) > 1:
        i, j = random.sample(range(len(os_new)), 2)
        os_new[i], os_new[j] = os_new[j], os_new[i]
    return Individual(os=os_new, ms=list(state.ms))


def _move_os_insert(state):
    os_new = list(state.os)
    if len(os_new) > 1:
        i = random.randrange(len(os_new))
        gene = os_new.pop(i)
        j = random.randrange(len(os_new) + 1)
        os_new.insert(j, gene)
    return Individual(os=os_new, ms=list(state.ms))


def _move_ms_reset(state, instance, multi_machine_ops):
    ms_new = list(state.ms)
    if multi_machine_ops:
        pos = random.choice(multi_machine_ops)
        j, o = instance["operations"][pos]
        n_eligible = len(instance["eligible_machines"][(j, o)])
        # pick a machine index different from the current one when possible
        choices = [k for k in range(n_eligible) if k != ms_new[pos]]
        ms_new[pos] = random.choice(choices) if choices else ms_new[pos]
    return Individual(os=list(state.os), ms=ms_new)


def _neighbour(state, instance, multi_machine_ops):
    """Return a random feasible neighbour of `state`."""
    r = random.random()
    if r < 0.40:
        return _move_os_swap(state)
    elif r < 0.70:
        return _move_os_insert(state)
    else:
        return _move_ms_reset(state, instance, multi_machine_ops)


# --------------------------------------------------------------------------
# Initial-temperature calibration
# --------------------------------------------------------------------------

def _auto_initial_temperature(instance, state, op_index, multi_machine_ops,
                              samples=50, target_accept=0.8):
    """
    Estimate T0 so that ~target_accept of *worsening* moves are accepted at the
    start, using the average uphill energy jump over a short random walk.

        accept = exp(-avg_dE / T0)  ->  T0 = -avg_dE / ln(target_accept)
    """
    uphill = []
    cur = state
    cur_e = decode(instance, cur, op_index)[1]
    for _ in range(samples):
        cand = _neighbour(cur, instance, multi_machine_ops)
        cand_e = decode(instance, cand, op_index)[1]
        if cand_e > cur_e:
            uphill.append(cand_e - cur_e)
        # random walk regardless, to explore a bit of the landscape
        cur, cur_e = cand, cand_e
    if not uphill:
        return 1.0
    avg_dE = sum(uphill) / len(uphill)
    return max(avg_dE / -math.log(target_accept), 1e-6)


# --------------------------------------------------------------------------
# Main SA loop
# --------------------------------------------------------------------------

def run_sa(
    instance,
    T0=None,
    alpha=0.95,
    moves_per_temp=None,
    min_temp=1e-3,
    max_iters=20000,
    restarts=1,
    seed=None,
    verbose=False,
):
    """
    Run Simulated Annealing on a single FJSP instance.

    Parameters
    ----------
    T0 : float or None
        Initial temperature. If None, auto-calibrated (see
        `_auto_initial_temperature`).
    alpha : float
        Geometric cooling factor (0 < alpha < 1); each temperature level is
        multiplied by alpha.
    moves_per_temp : int or None
        Candidate moves evaluated at each temperature level. If None, scales
        with instance size: max(50, 2 * number_of_operations).
    min_temp : float
        Stop cooling once temperature drops below this.
    max_iters : int
        Hard cap on total candidate evaluations (safety bound).
    restarts : int
        Number of independent SA runs; the best schedule across restarts is
        returned. Each restart starts from a fresh random state.
    seed : int or None
        Seed for reproducibility.
    verbose : bool
        Print progress.

    Returns
    -------
    best_schedule : list of dict  (job, op, machine, start, finish)
    best_makespan : float
    history : list of float       best-so-far makespan after each temperature
                                  level (concatenated across restarts)
    """
    if seed is not None:
        random.seed(seed)

    job_op_counts = _job_op_counts(instance)
    op_index = _build_op_index(instance)
    n_ops = len(instance["operations"])
    multi_machine_ops = [
        i for i, (j, o) in enumerate(instance["operations"])
        if len(instance["eligible_machines"][(j, o)]) > 1
    ]

    if moves_per_temp is None:
        moves_per_temp = max(50, 2 * n_ops)

    global_best = None
    global_best_e = math.inf
    history = []

    for r in range(restarts):
        # --- fresh random start ---
        current = Individual(
            os=random_os(instance, job_op_counts),
            ms=random_ms(instance),
        )
        current_e = decode(instance, current, op_index)[1]

        best = Individual(os=list(current.os), ms=list(current.ms))
        best.schedule, best.makespan = current.schedule, current.makespan
        best_e = current_e

        # --- initial temperature ---
        T = T0 if T0 is not None else _auto_initial_temperature(
            instance,
            Individual(os=list(current.os), ms=list(current.ms)),
            op_index, multi_machine_ops,
        )

        iters = 0
        while T > min_temp and iters < max_iters:
            for _ in range(moves_per_temp):
                iters += 1
                cand = _neighbour(current, instance, multi_machine_ops)
                cand_e = decode(instance, cand, op_index)[1]
                dE = cand_e - current_e

                if dE <= 0 or random.random() < math.exp(-dE / T):
                    current, current_e = cand, cand_e
                    if current_e < best_e:
                        best_e = current_e
                        best = Individual(os=list(current.os), ms=list(current.ms))
                        best.schedule, best.makespan = current.schedule, current.makespan

                if iters >= max_iters:
                    break

            history.append(best_e)
            T *= alpha

            if verbose and len(history) % 10 == 0:
                print(f"restart {r} | T={T:8.3f} | best makespan={best_e}")

        if best_e < global_best_e:
            global_best_e = best_e
            global_best = best

        if verbose:
            print(f"restart {r} finished: best makespan = {best_e}")

    return global_best.schedule, global_best.makespan, history


if __name__ == "__main__":
    # Allow `python metaheuristics/sa.py` from anywhere: add project root to
    # sys.path so the sibling `models` package resolves (same fix as ga.py).
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from models.instance import make_instance
    instance = make_instance("mk01.txt")
    schedule, makespan, history = run_sa(instance, verbose=True, seed=42)
    print("Best makespan found by SA:", makespan)
