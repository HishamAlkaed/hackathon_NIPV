"""
MIPSolver — Capacitated Facility Location via Mixed Integer Programming.

Uses highspy (HiGHS Python API) directly — runs in-process, no subprocess.
This avoids Windows Group Policy blocks on external executables.

Solves a two-phase MIP:
  Phase 1: Minimize total overflow (unserved residents)
  Phase 2: Minimize weighted distance with overflow fixed at Phase 1 optimum

Designed to be called per cluster by MIPOptimizedSelector.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _build_and_solve(
    I: List[int],
    J: List[int],
    c: Dict[int, int],
    w: Dict[int, int],
    d: Dict,
    u: Dict[int, int],
    N: Dict,
    P: int,
    Q: int,
    minimize_distance: bool,
    overflow_bound: Optional[float],
    time_limit: float,
    mip_gap: float,
    verbose: bool,
    use_precedence: bool,
):
    """Build and solve a single MIP phase using highspy in-process."""
    import highspy

    nI = len(I)
    nJ = len(J)

    # Column layout:
    #   x[i,j]: cols 0 .. nI*nJ-1         (binary)
    #   y[j]:   cols nI*nJ .. nI*nJ+nJ-1   (integer 0..u[j])
    #   z[j]:   cols nI*nJ+nJ .. nI*nJ+2*nJ-1 (binary)
    #   o[j]:   cols nI*nJ+2*nJ .. nI*nJ+3*nJ-1 (continuous >=0)
    n_cols = nI * nJ + 3 * nJ

    def x_col(i, j):
        return i * nJ + j

    def y_col(j):
        return nI * nJ + j

    def z_col(j):
        return nI * nJ + nJ + j

    def o_col(j):
        return nI * nJ + 2 * nJ + j

    h = highspy.Highs()
    h.setOptionValue("output_flag", verbose)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(mip_gap))

    inf = highspy.kHighsInf

    # --- Add columns ---
    col_lower = np.zeros(n_cols)
    col_upper = np.zeros(n_cols)
    col_cost = np.zeros(n_cols)
    col_type = np.full(n_cols, 0)  # 0=continuous, 1=integer

    # x[i,j] — binary
    for i in I:
        for j in J:
            idx = x_col(i, j)
            col_upper[idx] = 1.0
            col_type[idx] = 1
            if minimize_distance:
                col_cost[idx] = w[i] * c[i] * d[i, j]

    # y[j] — integer 0..u[j]
    for j in J:
        idx = y_col(j)
        col_upper[idx] = float(u[j])
        col_type[idx] = 1

    # z[j] — binary
    for j in J:
        idx = z_col(j)
        col_upper[idx] = 1.0
        col_type[idx] = 1

    # o[j] — continuous >= 0
    for j in J:
        idx = o_col(j)
        col_upper[idx] = inf
        if not minimize_distance:
            col_cost[idx] = 1.0

    h.addVars(n_cols, col_lower.tolist(), col_upper.tolist())

    idx_arr = np.arange(n_cols, dtype=np.int32)
    h.changeColsCost(n_cols, idx_arr, col_cost)
    h.changeColsIntegrality(
        n_cols,
        idx_arr,
        np.array(
            [highspy.HighsVarType.kInteger if col_type[k] else highspy.HighsVarType.kContinuous for k in range(n_cols)],
        ),
    )

    # --- Constraints ---

    # 1) Assignment: sum_j x[i,j] = 1 for each i
    for i in I:
        indices = [x_col(i, j) for j in J]
        values = [1.0] * nJ
        h.addRow(1.0, 1.0, len(indices), indices, values)

    # 2) Precedence: x[i,j] + z[k] <= 1
    if use_precedence:
        for i in I:
            for j in J:
                for k in N[i, j]:
                    h.addRow(-inf, 1.0, 2, [x_col(i, j), z_col(k)], [1.0, 1.0])

    # 3) Capacity: sum_i c[i]*x[i,j] - Q*y[j] - o[j] <= 0
    for j in J:
        indices = [x_col(i, j) for i in I] + [y_col(j), o_col(j)]
        values = [float(c[i]) for i in I] + [-float(Q), -1.0]
        h.addRow(-inf, 0.0, len(indices), indices, values)

    # 4) Total servers: sum_j y[j] <= P
    indices = [y_col(j) for j in J]
    values = [1.0] * nJ
    h.addRow(-inf, float(P), len(indices), indices, values)

    # 5) Linking1: z[j] - y[j] <= 0
    for j in J:
        h.addRow(-inf, 0.0, 2, [z_col(j), y_col(j)], [1.0, -1.0])

    # 6) Linking2: y[j] - u[j]*z[j] <= 0
    for j in J:
        h.addRow(-inf, 0.0, 2, [y_col(j), z_col(j)], [1.0, -float(u[j])])

    # 7) Overflow bound (Phase 2)
    if overflow_bound is not None:
        indices = [o_col(j) for j in J]
        values = [1.0] * nJ
        h.addRow(-inf, float(overflow_bound), len(indices), indices, values)

    # --- Solve ---
    h.run()

    status = h.getInfoValue("primal_solution_status")[1]
    # status: 0=none, 1=infeasible, 2=feasible
    model_status = h.getModelStatus()

    sol = h.getSolution()
    col_vals = sol.col_value
    obj_val = h.getInfoValue("objective_function_value")[1]

    return col_vals, obj_val, model_status, x_col, y_col, z_col, o_col


def solve_facility_location(
    resident_coords: np.ndarray,
    resident_counts: np.ndarray,
    lot_coords: np.ndarray,
    lot_capacities: np.ndarray,
    n_servers: int,
    capacity_per_server: int = 2500,
    time_limit: float = 300,
    mip_gap: float = 0.01,
    use_precedence: bool = True,
    verbose: bool = False,
) -> Dict:
    """
    Solve the capacitated facility location problem using HiGHS (in-process).

    Parameters
    ----------
    resident_coords : ndarray, shape (n_demand, 2)
        Unique resident location coordinates (projected, meters).
    resident_counts : ndarray, shape (n_demand,)
        Number of residents at each unique location.
    lot_coords : ndarray, shape (n_lots, 2)
        Candidate lot centroid coordinates (projected, meters).
    lot_capacities : ndarray, shape (n_lots,)
        Maximum number of servers at each lot.
    n_servers : int
        Total number of servers to place.
    capacity_per_server : int
        Maximum residents served per server.
    time_limit : float
        Solver time limit in seconds.
    mip_gap : float
        Acceptable MIP optimality gap.
    use_precedence : bool
        If True, enforce closest-assignment constraints.
    verbose : bool
        Print solver output.

    Returns
    -------
    dict with keys:
        selected_lots, servers_per_lot, assignments, distances,
        overflow_per_lot, total_overflow, weighted_distance, status
    """
    import highspy

    n_demand = len(resident_coords)
    n_lots = len(lot_coords)

    I = list(range(n_demand))
    J = list(range(n_lots))
    c = {i: int(resident_counts[i]) for i in I}
    w = {i: 1 for i in I}
    Q = capacity_per_server
    P = n_servers
    u = {j: int(lot_capacities[j]) for j in J}

    # Distance matrix in km
    d = {}
    for i in I:
        dx = resident_coords[i, 0] - lot_coords[:, 0]
        dy = resident_coords[i, 1] - lot_coords[:, 1]
        dists_m = np.sqrt(dx**2 + dy**2)
        for j in J:
            d[i, j] = float(dists_m[j]) / 1000.0

    # Precedence sets: N[i,j] = lots closer to i than j
    N = {}
    if use_precedence:
        for i in I:
            dists_i = [d[i, j] for j in J]
            for j in J:
                N[i, j] = [k for k in J if dists_i[k] < dists_i[j]]
    else:
        for i in I:
            for j in J:
                N[i, j] = []

    # Phase 1: minimize overflow
    logger.info("  HiGHS Phase 1: minimizing overflow (%d demand x %d lots)", n_demand, n_lots)
    col_vals1, obj1, status1, _, _, _, _ = _build_and_solve(
        I, J, c, w, d, u, N, P, Q,
        minimize_distance=False,
        overflow_bound=None,
        time_limit=time_limit,
        mip_gap=mip_gap,
        verbose=verbose,
        use_precedence=use_precedence,
    )

    if status1 == highspy.HighsModelStatus.kInfeasible:
        logger.warning("  Phase 1 infeasible")
        return {"status": "infeasible"}

    optimal_overflow = obj1
    logger.info("  Phase 1 overflow: %.0f residents unserved", optimal_overflow)

    # Phase 2: minimize distance with fixed overflow
    logger.info("  HiGHS Phase 2: minimizing distance")
    col_vals2, obj2, status2, x_col, y_col, z_col, o_col = _build_and_solve(
        I, J, c, w, d, u, N, P, Q,
        minimize_distance=True,
        overflow_bound=optimal_overflow,
        time_limit=time_limit,
        mip_gap=mip_gap,
        verbose=verbose,
        use_precedence=use_precedence,
    )

    if status2 == highspy.HighsModelStatus.kInfeasible:
        logger.warning("  Phase 2 infeasible")
        return {"status": "infeasible"}

    is_optimal = status2 == highspy.HighsModelStatus.kOptimal
    status = "optimal" if is_optimal else "feasible"

    # Extract results
    assignments = {}
    distances = {}
    for i in I:
        for j in J:
            if col_vals2[x_col(i, j)] > 0.5:
                assignments[i] = j
                distances[i] = d[i, j] * 1000.0
                break

    servers_per_lot = {
        j: round(col_vals2[y_col(j)]) for j in J if col_vals2[y_col(j)] > 0.5
    }
    overflow_per_lot = {
        j: col_vals2[o_col(j)] for j in J if col_vals2[o_col(j)] > 0.1
    }
    selected_lots = [j for j in J if col_vals2[y_col(j)] > 0.5]

    total_weighted_dist = sum(w[i] * c[i] * d[i, assignments[i]] for i in I if i in assignments)
    total_residents = sum(c[i] for i in I)

    logger.info(
        "  HiGHS result: %d lots selected, avg dist %.0f m, overflow %.0f",
        len(selected_lots),
        total_weighted_dist / max(total_residents, 1) * 1000,
        optimal_overflow,
    )

    return {
        "selected_lots": selected_lots,
        "servers_per_lot": servers_per_lot,
        "assignments": assignments,
        "distances": distances,
        "overflow_per_lot": overflow_per_lot,
        "total_overflow": optimal_overflow,
        "weighted_distance": total_weighted_dist,
        "status": status,
    }
