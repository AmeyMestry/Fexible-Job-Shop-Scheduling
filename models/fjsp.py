import pyomo.environ as pyo

def build_model(instance):

    model = pyo.ConcreteModel(name="Flexible Job Shop Scheduling")

    # SETS

    # Jobs
    model.JOBS = pyo.RangeSet(0, instance["num_jobs"] - 1)

    # Machines
    model.MACHINES = pyo.RangeSet(0, instance["num_machines"] - 1)

    # Operations
    model.OPERATIONS = pyo.Set(initialize=instance["operations"], dimen=2)

    # eligible[(job,operation)]
    model.ELIGIBLE = pyo.Set(model.OPERATIONS, initialize=instance["eligible_machines"])

    # processing[(j,o,m)]
    model.processing_time = pyo.Param(model.OPERATIONS, model.MACHINES, initialize=instance["processing_time"], default=99999)

    # BIG M
    # Tighter bound: sum of the worst-case (max) processing time per operation,
    # rather than summing every machine alternative for every operation.
    BIG_M = sum(
        max(instance["processing_time"][j, o, m] for m in instance["eligible_machines"][(j, o)])
        for (j, o) in instance["operations"]
    )

    model.BIG_M = pyo.Param(initialize=BIG_M)

    # addition
    op_pr = [(j1, o1, j2, o2) for (j1, o1) in instance["operations"] for (j2, o2) in instance["operations"] if (j1, o1) < (j2, o2)]
    # Operation Pairs (Unique pairs only)
    model.OPERATION_PAIRS = pyo.Set(dimen=4, initialize=op_pr)
    # DECISION VARIABLES

    # Assignment Variable
    model.x = pyo.Var(model.OPERATIONS, model.MACHINES, domain=pyo.Binary)

    # Start Time
    model.start = pyo.Var(model.OPERATIONS, domain=pyo.NonNegativeReals)

    # Makespan
    model.Cmax = pyo.Var(domain=pyo.NonNegativeReals)

    # Objective Function
    model.objective = pyo.Objective(expr=model.Cmax, sense=pyo.minimize)

    # Sequencing Variable
    # y[j1,o1,j2,o2,m] = 1 if (j1,o1) is processed before (j2,o2) on machine m
    model.y = pyo.Var(model.OPERATION_PAIRS, model.MACHINES, domain=pyo.Binary)

    # Constraint
    # Assignment Constraint
    def assignment_rule(model, j, o):
        return sum(model.x[j, o, m] for m in model.ELIGIBLE[j, o]) == 1

    model.assignment = pyo.Constraint(model.OPERATIONS, rule=assignment_rule)

    # Precedence Constraints
    def precedence_rule(model, j, o):
    # Last operation has no successor
        if o == len(instance["jobs"][j]) - 1:
            return pyo.Constraint.Skip
        return (model.start[j, o + 1] >= model.start[j, o] + sum(model.processing_time[j, o, m] * model.x[j, o, m] for m in model.ELIGIBLE[j, o]))

    model.precedence = pyo.Constraint(model.OPERATIONS,rule=precedence_rule)

    # Makespan Constraint
    def makespan_rule(model, j):
        last = len(instance["jobs"][j]) - 1
        return (model.Cmax >= model.start[j, last] + sum(model.processing_time[j, last, m] * model.x[j, last, m] for m in model.ELIGIBLE[j, last]))

    model.makespan = pyo.Constraint(model.JOBS, rule=makespan_rule)

    # Machine Non-Overlap Constraint 1
    def machine_conflict_1(model, j1, o1, j2, o2, m):
        if (m not in model.ELIGIBLE[j1, o1]) or (m not in model.ELIGIBLE[j2, o2]):
            return pyo.Constraint.Skip
        return (model.start[j1, o1] + model.processing_time[j1, o1, m] * model.x[j1, o1, m] <=
            model.start[j2, o2] + model.BIG_M * (3 - model.x[j1, o1, m] - model.x[j2, o2, m] - model.y[j1, o1, j2, o2, m]))

    model.machine_conflict_1 = pyo.Constraint(model.OPERATION_PAIRS, model.MACHINES, rule=machine_conflict_1)

    # Machine Non-Overlap Constraint 2
    def machine_conflict_2(model, j1, o1, j2, o2, m):
        if (m not in model.ELIGIBLE[j1, o1]) or (m not in model.ELIGIBLE[j2, o2]):
            return pyo.Constraint.Skip
        return (model.start[j2, o2] + model.processing_time[j2, o2, m] * model.x[j2, o2, m] <=
        model.start[j1, o1] + model.BIG_M * (2 - model.x[j1, o1, m] - model.x[j2, o2, m] + model.y[j1, o1, j2, o2, m]))

    model.machine_conflict_2 = pyo.Constraint(model.OPERATION_PAIRS, model.MACHINES, rule=machine_conflict_2)
    return model