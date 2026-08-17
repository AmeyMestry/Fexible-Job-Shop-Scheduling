"""
ga.py

Genetic Algorithm for the Flexible Job-Shop Scheduling Problem (FJSP).

Chromosome representation follows the standard two-vector encoding used in
FJSP GA literature (Gen & Cheng / Pezzella et al.):

  - OS (Operation Sequence): a permutation-with-repetition array of job ids,
    length = total number of operations. Job `j` appears exactly
    len(instance["jobs"][j]) times. Reading the array left to right and
    taking, for each occurrence of job j, its next not-yet-scheduled
    operation gives a valid operation order that automatically respects
    intra-job precedence (no separate precedence check needed).

  - MS (Machine Selection): one integer per operation (aligned with
    instance["operations"], i.e. MS[i] refers to operations[i] = (j, o)).
    The value is an *index into that operation's eligible-machine list*
    (not a machine id), so any integer in [0, len(eligible[j,o])) is valid
    -- this keeps crossover/mutation trivially feasible.

Decoding builds a schedule with a simple greedy (semi-active) simulation:
each operation, taken in OS order, is placed at
max(job's ready time, chosen machine's free time). This always yields a
feasible, precedence- and machine-conflict-respecting schedule, though not
necessarily an "active" schedule (an operation could sometimes be
inserted earlier into an idle gap on its machine). See the note on
`decode()` for a possible upgrade.

Usage:
    from data.parser import parse_txt
    from models.instance import make_instance
    from metaheuristics.ga import run_ga

    instance = make_instance("mk01.txt")
    best_schedule, best_makespan, history = run_ga(instance)
"""

import random
from dataclasses import dataclass, field


@dataclass
class Individual:
    os: list
    ms: list
    makespan: float = None
    schedule: list = field(default=None, repr=False)

# Instance helpers

def _build_op_index(instance):
    """Map (job, op) -> position in instance['operations'] (== MS index)."""
    return {jo: i for i, jo in enumerate(instance["operations"])}


def _job_op_counts(instance):
    """Number of operations per job, keyed by job id."""
    return {j: len(instance["jobs"][j]) for j in instance["jobs"]}

# Initialization

def random_os(instance, job_op_counts):
    os_chrom = []
    for j, count in job_op_counts.items():
        os_chrom.extend([j] * count)
    random.shuffle(os_chrom)
    return os_chrom


def random_ms(instance):
    ms_chrom = []
    for (j, o) in instance["operations"]:
        n_eligible = len(instance["eligible_machines"][(j, o)])
        ms_chrom.append(random.randrange(n_eligible))
    return ms_chrom


def init_population(instance, pop_size, job_op_counts):
    return [
        Individual(os=random_os(instance, job_op_counts), ms=random_ms(instance))
        for _ in range(pop_size)
    ]

# Decoding (chromosome -> schedule -> makespan)

def decode(instance, individual, op_index):
    """
    Simulate the OS/MS chromosome into a concrete schedule.

    Returns
    -------
    schedule : list of dict
        One entry per operation: {job, op, machine, start, finish}
    makespan : float
    """
    eligible = instance["eligible_machines"]
    processing_time = instance["processing_time"]

    machine_free_time = {m: 0 for m in range(instance["num_machines"])}
    job_ready_time = {j: 0 for j in instance["jobs"]}
    next_op = {j: 0 for j in instance["jobs"]}

    schedule = []

    for job in individual.os:
        o = next_op[job]
        pos = op_index[(job, o)]
        machine = eligible[(job, o)][individual.ms[pos]]
        duration = processing_time[(job, o, machine)]

        start = max(job_ready_time[job], machine_free_time[machine])
        finish = start + duration

        machine_free_time[machine] = finish
        job_ready_time[job] = finish
        next_op[job] += 1

        schedule.append({
            "job": job, "op": o, "machine": machine,
            "start": start, "finish": finish,
        })

    makespan = max(machine_free_time.values()) if machine_free_time else 0
    individual.schedule = schedule
    individual.makespan = makespan
    return schedule, makespan

    # NOTE (possible upgrade): this is a semi-active decode -- an operation
    # is only ever pushed to the end of its machine's timeline, never
    # slotted into an earlier idle gap. Swapping this for an "active"
    # decode (checking, for each candidate machine, whether the operation
    # fits in a gap before its current earliest free slot) usually tightens
    # the makespan by a further few percent without changing the GA logic.


def evaluate(instance, individual, op_index):
    if individual.makespan is None:
        decode(instance, individual, op_index)
    return individual.makespan


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def tournament_selection(population, k=3):
    contenders = random.sample(population, k)
    return min(contenders, key=lambda ind: ind.makespan)


# --------------------------------------------------------------------------
# Crossover
# --------------------------------------------------------------------------

def pox_crossover(parent1_os, parent2_os, job_ids):
    """
    Precedence-Preserving Order-based Crossover (POX) for the OS vector.

    Job ids are split into two random subsets J1 / J2. The child keeps
    parent1's genes (and their positions) for jobs in J1, and fills the
    remaining positions, left to right, with parent2's genes for jobs in
    J2 (in the order they appear in parent2). This preserves job
    precedence automatically since each job's operations stay in their
    original relative order.
    """
    jobs = list(job_ids)
    random.shuffle(jobs)
    split = random.randint(1, len(jobs) - 1) if len(jobs) > 1 else 1
    j1 = set(jobs[:split])

    child = [None] * len(parent1_os)
    for i, gene in enumerate(parent1_os):
        if gene in j1:
            child[i] = gene

    fill_values = [gene for gene in parent2_os if gene not in j1]
    fill_iter = iter(fill_values)
    for i in range(len(child)):
        if child[i] is None:
            child[i] = next(fill_iter)

    return child


def ms_uniform_crossover(parent1_ms, parent2_ms):
    """Uniform crossover: each gene independently taken from either parent."""
    child = [
        p1 if random.random() < 0.5 else p2
        for p1, p2 in zip(parent1_ms, parent2_ms)
    ]
    return child


def crossover(parent1, parent2, job_ids, crossover_rate):
    if random.random() > crossover_rate:
        return Individual(os=list(parent1.os), ms=list(parent1.ms)), \
               Individual(os=list(parent2.os), ms=list(parent2.ms))

    child1_os = pox_crossover(parent1.os, parent2.os, job_ids)
    child2_os = pox_crossover(parent2.os, parent1.os, job_ids)
    child1_ms = ms_uniform_crossover(parent1.ms, parent2.ms)
    child2_ms = ms_uniform_crossover(parent2.ms, parent1.ms)

    return Individual(os=child1_os, ms=child1_ms), Individual(os=child2_os, ms=child2_ms)


# --------------------------------------------------------------------------
# Mutation
# --------------------------------------------------------------------------

def mutate_os(os_chrom, mutation_rate):
    """Swap mutation: with prob mutation_rate, swap two random positions."""
    if random.random() < mutation_rate and len(os_chrom) > 1:
        i, j = random.sample(range(len(os_chrom)), 2)
        os_chrom[i], os_chrom[j] = os_chrom[j], os_chrom[i]
    return os_chrom


def mutate_ms(instance, ms_chrom, mutation_rate):
    """Reset mutation: with prob mutation_rate per gene, reassign to a
    random eligible machine index for that operation."""
    for i, (j, o) in enumerate(instance["operations"]):
        if random.random() < mutation_rate:
            n_eligible = len(instance["eligible_machines"][(j, o)])
            ms_chrom[i] = random.randrange(n_eligible)
    return ms_chrom


# --------------------------------------------------------------------------
# Main GA loop
# --------------------------------------------------------------------------

def run_ga(
    instance,
    pop_size=60,
    generations=200,
    crossover_rate=0.85,
    mutation_rate=0.15,
    tournament_size=3,
    elitism=2,
    seed=None,
    verbose=False,
):
    """
    Run the GA on a single FJSP instance.

    Returns
    -------
    best_schedule : list of dict  (job, op, machine, start, finish)
    best_makespan : float
    history : list of float       best makespan found up to each generation
    """
    if seed is not None:
        random.seed(seed)

    job_op_counts = _job_op_counts(instance)
    job_ids = list(instance["jobs"].keys())
    op_index = _build_op_index(instance)

    population = init_population(instance, pop_size, job_op_counts)
    for ind in population:
        evaluate(instance, ind, op_index)

    best = min(population, key=lambda ind: ind.makespan)
    history = [best.makespan]

    for gen in range(generations):
        population.sort(key=lambda ind: ind.makespan)
        next_population = population[:elitism]  # elitism

        while len(next_population) < pop_size:
            p1 = tournament_selection(population, tournament_size)
            p2 = tournament_selection(population, tournament_size)

            c1, c2 = crossover(p1, p2, job_ids, crossover_rate)

            c1.os = mutate_os(c1.os, mutation_rate)
            c2.os = mutate_os(c2.os, mutation_rate)
            c1.ms = mutate_ms(instance, c1.ms, mutation_rate)
            c2.ms = mutate_ms(instance, c2.ms, mutation_rate)

            evaluate(instance, c1, op_index)
            evaluate(instance, c2, op_index)

            next_population.append(c1)
            if len(next_population) < pop_size:
                next_population.append(c2)

        population = next_population
        gen_best = min(population, key=lambda ind: ind.makespan)
        if gen_best.makespan < best.makespan:
            best = gen_best
        history.append(best.makespan)

        if verbose and (gen % 10 == 0 or gen == generations - 1):
            print(f"gen {gen:4d}  best makespan = {best.makespan}")

    return best.schedule, best.makespan, history


if __name__ == "__main__":
    # FIX: when this file is run directly (e.g. `python metaheuristics/ga.py`
    # or VS Code's "Run Python File"), Python only adds this file's own
    # folder to sys.path, not the project root -- so the sibling `models`
    # package can't be found ("No module named 'models'"). Add the project
    # root (parent of this file's folder) to sys.path before importing it.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from models.instance import make_instance
    instance = make_instance("mk01.txt")
    schedule, makespan, history = run_ga(instance, verbose=True, seed=42)
    print("Best makespan found by GA:", makespan)
