"""
Optimization-based Developer Recommendation module.

Problem formulation (Generalized Assignment Problem):
    Maximize   sum( utility[i][d] * x[i][d] )
    subject to:
        sum_d( x[i][d] ) <= 1                       for each issue i  (each issue assigned to at most 1 dev)
        sum_i( cost[i] * x[i][d] ) <= capacity[d]    for each dev d   (respect developer workload capacity)
        x[i][d] in {0, 1}

Where:
    utility[i][d] = similarity(issue_i, dev_d's past work) combined with
                    other signals (skill/component match, recency, etc.)
    cost[i]       = story points of issue i (or 1 if you want pure count-based capacity)
    capacity[d]   = remaining sprint capacity for developer d
                    (e.g. sprint_velocity - current_workload)
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple
import numpy as np

try:
    from ortools.sat.python import cp_model
except ImportError as e:
    raise ImportError(
        "OR-Tools is required for optimizer.py. Install with: pip install ortools"
    ) from e


@dataclass
class Issue:
    id: str
    title: str
    cost: int  # story points / effort weight


@dataclass
class Developer:
    id: str
    capacity: int  # remaining sprint capacity (story points)


def build_utility_matrix(
    issue_embeddings: np.ndarray,
    dev_profile_embeddings: Dict[str, np.ndarray],
    dev_ids: List[str],
    skill_match_bonus: Dict[Tuple[int, str], float] = None,
    workload_penalty_weight: float = 0.0,
    dev_current_workload: Dict[str, float] = None,
) -> np.ndarray:
    """
    Build an (n_issues x n_devs) utility matrix from cosine similarity between
    each issue's SBERT embedding and each developer's "profile embedding"
    (e.g. mean embedding of their past completed issues).

    issue_embeddings:        (n_issues, dim) L2-normalized SBERT vectors
    dev_profile_embeddings:  dict dev_id -> (dim,) L2-normalized profile vector
    dev_ids:                 ordered list of developer ids (defines matrix columns)
    skill_match_bonus:       optional dict (issue_idx, dev_id) -> bonus added to utility
                              (e.g. +0.1 if dev has worked on the same Component_ID before)
    workload_penalty_weight: optional penalty subtracted proportional to current workload,
                              to discourage piling more work on already-busy developers
    dev_current_workload:    dict dev_id -> current workload (story points), used with
                              workload_penalty_weight
    """
    n_issues = issue_embeddings.shape[0]
    n_devs = len(dev_ids)
    utility = np.zeros((n_issues, n_devs), dtype=float)

    dev_matrix = np.stack([dev_profile_embeddings[d] for d in dev_ids])  # (n_devs, dim)

    # cosine similarity since embeddings are assumed L2-normalized
    sim = issue_embeddings @ dev_matrix.T  # (n_issues, n_devs)
    utility += sim

    if skill_match_bonus:
        for (i_idx, d_id), bonus in skill_match_bonus.items():
            d_idx = dev_ids.index(d_id)
            utility[i_idx, d_idx] += bonus

    if workload_penalty_weight and dev_current_workload:
        for d_idx, d_id in enumerate(dev_ids):
            wl = dev_current_workload.get(d_id, 0.0)
            utility[:, d_idx] -= workload_penalty_weight * wl

    return utility


def solve_assignment(
    issues: List[Issue],
    developers: List[Developer],
    utility: np.ndarray,
    value_scale: int = 1000,
    time_limit_seconds: float = 10.0,
) -> Dict:
    """
    Solve the Generalized Assignment Problem using CP-SAT.

    issues:     list of Issue(id, title, cost)
    developers: list of Developer(id, capacity)
    utility:    (n_issues x n_devs) float matrix, same order as `issues`/`developers`
    value_scale: utility floats are scaled to ints for the solver (CP-SAT requires int coeffs)

    Returns dict:
        {
          "assignments": [ {"issue_id":..., "dev_id":..., "utility": float}, ... ],
          "unassigned_issues": [issue_id, ...],
          "total_utility": float,
          "status": "OPTIMAL" | "FEASIBLE" | "INFEASIBLE" | ...
        }
    """
    n_issues = len(issues)
    n_devs = len(developers)
    assert utility.shape == (n_issues, n_devs), "utility matrix shape mismatch"

    model = cp_model.CpModel()

    # decision vars x[i][d] = 1 if issue i assigned to developer d
    x = {}
    for i in range(n_issues):
        for d in range(n_devs):
            x[i, d] = model.NewBoolVar(f"x_{i}_{d}")

    # each issue assigned to at most one developer
    for i in range(n_issues):
        model.Add(sum(x[i, d] for d in range(n_devs)) <= 1)

    # capacity constraint per developer
    for d, dev in enumerate(developers):
        model.Add(
            sum(issues[i].cost * x[i, d] for i in range(n_issues)) <= dev.capacity
        )

    # objective: maximize total utility (scaled to int)
    scaled_utility = (utility * value_scale).astype(int)
    objective_terms = [
        scaled_utility[i, d] * x[i, d]
        for i in range(n_issues)
        for d in range(n_devs)
    ]
    model.Maximize(sum(objective_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)

    status_name = solver.StatusName(status)
    assignments = []
    assigned_issue_ids = set()

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for i in range(n_issues):
            for d in range(n_devs):
                if solver.Value(x[i, d]) == 1:
                    assignments.append(
                        {
                            "issue_id": issues[i].id,
                            "issue_title": issues[i].title,
                            "dev_id": developers[d].id,
                            "utility": float(utility[i, d]),
                            "cost": issues[i].cost,
                        }
                    )
                    assigned_issue_ids.add(issues[i].id)

    unassigned = [iss.id for iss in issues if iss.id not in assigned_issue_ids]
    total_utility = sum(a["utility"] for a in assignments)

    return {
        "assignments": assignments,
        "unassigned_issues": unassigned,
        "total_utility": total_utility,
        "status": status_name,
    }


def solve_assignment_ga(
    issues: List[Issue],
    developers: List[Developer],
    utility: np.ndarray,
    population_size: int = 100,
    generations: int = 200,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.05,
    tournament_size: int = 5,
    random_seed: int = 42,
) -> Dict:
    """
    Genetic Algorithm solver for the Generalized Assignment Problem.

    Chromosome representation:
        A list of length n_issues where chromosome[i] = developer index (0..n_devs-1)
        or n_devs (meaning UNASSIGNED) if no feasible developer is available.

    Fitness function:
        sum of utility[i][chromosome[i]] for assigned issues
        minus a large penalty for every developer that exceeds capacity

    Parameters
    ----------
    population_size : number of candidate solutions per generation
    generations     : number of evolutionary cycles
    crossover_rate  : probability that two parents produce a child via crossover
    mutation_rate   : probability of randomly reassigning one issue per chromosome
    tournament_size : number of chromosomes that compete in each selection tournament
    """
    rng = np.random.default_rng(random_seed)

    n_issues = len(issues)
    n_devs = len(developers)
    UNASSIGNED = n_devs          # sentinel value meaning "not assigned"
    PENALTY = 1e6                # large penalty per unit of capacity violation

    costs  = np.array([iss.cost for iss in issues])        # story points per issue
    caps   = np.array([dev.capacity for dev in developers]) # capacity per developer

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def fitness(chrom: np.ndarray) -> float:
        score = 0.0
        dev_load = np.zeros(n_devs)
        for i, d in enumerate(chrom):
            if d == UNASSIGNED:
                continue
            score += utility[i, d]
            dev_load[d] += costs[i]
        # penalise capacity violations
        violations = np.maximum(0, dev_load - caps)
        score -= PENALTY * violations.sum()
        return score

    def random_chromosome() -> np.ndarray:
        """Greedy-random: assign each issue to a random feasible developer,
        or leave unassigned if all are over capacity."""
        chrom = np.full(n_issues, UNASSIGNED, dtype=int)
        dev_load = np.zeros(n_devs)
        order = rng.permutation(n_issues)
        for i in order:
            feasible = [d for d in range(n_devs) if dev_load[d] + costs[i] <= caps[d]]
            if feasible:
                d = rng.choice(feasible)
                chrom[i] = d
                dev_load[d] += costs[i]
        return chrom

    def tournament_select(pop: List[np.ndarray], fits: List[float]) -> np.ndarray:
        contestants = rng.choice(len(pop), size=tournament_size, replace=False)
        best = max(contestants, key=lambda idx: fits[idx])
        return pop[best].copy()

    def crossover(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """Single-point crossover."""
        if rng.random() > crossover_rate:
            return p1.copy()
        point = rng.integers(1, n_issues)
        child = np.concatenate([p1[:point], p2[point:]])
        return child

    def mutate(chrom: np.ndarray) -> np.ndarray:
        """Randomly reassign one issue to a different developer."""
        chrom = chrom.copy()
        for i in range(n_issues):
            if rng.random() < mutation_rate:
                chrom[i] = rng.integers(0, n_devs + 1)  # includes UNASSIGNED
        return chrom

    def repair(chrom: np.ndarray) -> np.ndarray:
        """
        Post-crossover/mutation repair: if a developer is over capacity,
        unassign their heaviest issues until feasible again.
        This avoids heavy penalty domination and keeps chromosomes meaningful.
        """
        chrom = chrom.copy()
        dev_load = np.zeros(n_devs)
        for i, d in enumerate(chrom):
            if d != UNASSIGNED:
                dev_load[d] += costs[i]

        for d in range(n_devs):
            if dev_load[d] > caps[d]:
                # find issues assigned to this developer, heaviest first
                assigned = [(i, costs[i]) for i in range(n_issues) if chrom[i] == d]
                assigned.sort(key=lambda x: -x[1])
                for i, c in assigned:
                    if dev_load[d] <= caps[d]:
                        break
                    chrom[i] = UNASSIGNED
                    dev_load[d] -= c
        return chrom

    # ------------------------------------------------------------------
    # initialise population
    # ------------------------------------------------------------------
    population = [repair(random_chromosome()) for _ in range(population_size)]
    fits = [fitness(c) for c in population]
    best_chrom = population[int(np.argmax(fits))].copy()
    best_fit = max(fits)
    history = []   # track best fitness per generation for the UI chart

    # ------------------------------------------------------------------
    # evolution loop
    # ------------------------------------------------------------------
    for gen in range(generations):
        new_pop = []

        # elitism: carry the single best solution forward unchanged
        new_pop.append(best_chrom.copy())

        while len(new_pop) < population_size:
            p1 = tournament_select(population, fits)
            p2 = tournament_select(population, fits)
            child = repair(mutate(crossover(p1, p2)))
            new_pop.append(child)

        population = new_pop
        fits = [fitness(c) for c in population]
        gen_best_idx = int(np.argmax(fits))
        if fits[gen_best_idx] > best_fit:
            best_fit = fits[gen_best_idx]
            best_chrom = population[gen_best_idx].copy()

        history.append(best_fit)

    # ------------------------------------------------------------------
    # decode best chromosome into assignment result
    # ------------------------------------------------------------------
    assignments = []
    assigned_ids = set()
    for i, d in enumerate(best_chrom):
        if d != UNASSIGNED:
            assignments.append({
                "issue_id":    issues[i].id,
                "issue_title": issues[i].title,
                "dev_id":      developers[d].id,
                "utility":     float(utility[i, d]),
                "cost":        issues[i].cost,
            })
            assigned_ids.add(issues[i].id)

    unassigned = [iss.id for iss in issues if iss.id not in assigned_ids]
    total_utility = sum(a["utility"] for a in assignments)

    return {
        "assignments":       assignments,
        "unassigned_issues": unassigned,
        "total_utility":     total_utility,
        "status":            f"GA completed ({generations} generations)",
        "history":           history,   # fitness curve — used for UI chart
    }


def recommend_developers_for_issue(
    issue_embedding: np.ndarray,
    dev_profile_embeddings: Dict[str, np.ndarray],
    dev_current_workload: Dict[str, float],
    dev_capacity: Dict[str, float],
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """
    Lightweight single-issue ranking (for the Streamlit "single issue" demo view,
    where you don't need a full batch optimization, just a ranked shortlist).

    This is NOT the optimizer — it's a simple, fast cosine-similarity ranking used
    for "explain why these developers were suggested" in the UI. The batch
    `solve_assignment` function above is the actual optimization-based
    recommender used for sprint-level assignment.
    """
    scores = []
    for dev_id, profile_emb in dev_profile_embeddings.items():
        sim = float(np.dot(issue_embedding, profile_emb))
        capacity_left = dev_capacity.get(dev_id, 0) - dev_current_workload.get(dev_id, 0)
        # small penalty if developer is near/over capacity
        penalty = 0.0 if capacity_left > 0 else 0.2
        scores.append((dev_id, sim - penalty))

    scores.sort(key=lambda t: t[1], reverse=True)
    return scores[:top_k]