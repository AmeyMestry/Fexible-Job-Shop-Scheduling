import matplotlib.pyplot as plt
import pyomo.environ as pyo


def _draw_schedule(schedule, num_machines, title, show=True, save_path=None):
    """
    Core renderer, independent of where the schedule came from.

    Parameters
    ----------
    schedule : list of dict
        Each entry needs keys: job, op, machine, start, finish.
        This is exactly the format returned by metaheuristics.ga.run_ga's
        `schedule` output, and also what `_schedule_from_model` below
        extracts from a solved pyomo model.
    num_machines : int
    title : str
    show : bool
        Call plt.show() (interactive). Set False for headless/batch use
        (e.g. from benchmark.py), and use save_path instead.
    save_path : str or None
        If given, save the figure to this path (e.g. "results/mk01_ga.png").
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = plt.cm.tab20.colors

    machine_jobs = {}
    for entry in schedule:
        machine_jobs.setdefault(entry["machine"], []).append(entry)

    for machine in sorted(machine_jobs):
        for entry in machine_jobs[machine]:
            j, o = entry["job"], entry["op"]
            start, finish = entry["start"], entry["finish"]

            bar_color = colors[j % len(colors)]
            ax.barh(y=machine, width=finish - start, left=start, height=0.5,
                color=bar_color, edgecolor="black")

            ax.text(start + (finish - start) / 2, machine, f"J{j}-O{o}",
                ha="center", va="center", fontsize=8, color="white")

    ax.set_xlabel("Time")
    ax.set_ylabel("Machine")
    ax.set_title(title)

    ax.set_yticks(range(num_machines))
    ax.set_yticklabels([f"M{i}" for i in range(num_machines)])

    ax.grid(axis="x")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path)
    if show:
        plt.show()

    return fig, ax


def _schedule_from_model(model):
    """Extract a normalized schedule list from a solved pyomo FJSP model."""
    schedule = []
    for (j, o) in model.OPERATIONS:
        machine = None
        duration = None
        for m in model.ELIGIBLE[j, o]:
            if pyo.value(model.x[j, o, m]) > 0.5:
                machine = m
                duration = pyo.value(model.processing_time[j, o, m])
                break

        if machine is None:
            raise ValueError(
                f"No machine assignment found for operation (job={j}, op={o}); "
                "model.x may not be solved/loaded."
            )

        start = pyo.value(model.start[j, o])
        schedule.append({
            "job": j, "op": o, "machine": machine,
            "start": start, "finish": start + duration,
        })
    return schedule


def plot_gantt(model, show=True, save_path=None):
    """Plot a solved pyomo MILP model (models.fjsp.build_model output)."""
    schedule = _schedule_from_model(model)
    num_machines = len(model.MACHINES)
    return _draw_schedule(schedule, num_machines, "Flexible Job Shop Schedule (MILP)",
        show=show, save_path=save_path)


def plot_gantt_schedule(schedule, num_machines, title="Flexible Job Shop Schedule (GA)",
                         show=True, save_path=None):
    """
    Plot a raw schedule list directly -- e.g. the output of
    metaheuristics.ga.run_ga(instance), which returns
    (schedule, makespan, history) where `schedule` is already in the
    {job, op, machine, start, finish} format this function expects.
    """
    return _draw_schedule(schedule, num_machines, title, show=show, save_path=save_path)
