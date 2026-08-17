from pathlib import Path

from data.parser import parse_txt

# FIX: this was `f"data/brandimarte/{filename}"`, a path relative to the
# current working directory. That only worked when a script was launched
# from the project root; running from any other cwd (e.g. VS Code running
# metaheuristics/ga.py directly) raised FileNotFoundError. Anchor the path
# to this file's location instead so it works regardless of cwd.
DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


def make_instance(filename, dataset="brandimarte"):
    """
    Load a benchmark instance by filename.

    dataset : "brandimarte" (default) or "kacem" -- selects which
    data/<dataset>/ folder to read `filename` from. Added so scripts like
    benchmark.py can load instances from both datasets without callers
    needing to know the folder layout.
    """
    file_path = DATA_ROOT / dataset / filename
    jobs, n_jobs, n_machines = parse_txt(file_path)

    operations = []
    for j in jobs:
        for o in range(len(jobs[j])):
            operations.append((j, o))

    eligible = {}
    for j in jobs:
        for o in range(len(jobs[j])):
            eligible[(j, o)] = list(jobs[j][o].keys())

    processing = {}
    for j in jobs:
        for o in range(len(jobs[j])):
            for m, p in jobs[j][o].items():
                processing[(j, o, m)] = p

    instance = {
        "jobs": jobs,
        "num_jobs": n_jobs,
        "num_machines": n_machines,
        "operations": operations,
        "eligible_machines": eligible,
        "processing_time": processing
        }

    return instance
