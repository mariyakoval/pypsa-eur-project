"""
grid_model.py - second-order Kuramoto model of the synchronous zone.

    M_i * theta_i'' = P_i - D_i * theta_i' + sum_j K_ij * sin(theta_j - theta_i)

Units: power MW | coupling K MW/rad | inertia M MW*s^2/rad | damping D MW*s/rad | H seconds.
Contents: assumptions, input loading, dispatch + inertia ("state"), steady state, simulation, metrics.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components

F0 = 50.0
W0 = 2 * np.pi * F0                                   # rad/s

# ---------------------------------------------------------------- assumptions
# Inertia constants H [s] on the unit's own MVA base. Typical textbook ranges (NOT measured values):
# replace/verify against cited literature before the final report. low/high drive the sensitivity analysis.
H_TABLE = pd.DataFrame(
    {"H":      [6.0, 4.0, 4.0, 3.5, 3.0, 4.0, 3.0, 3.5, 3.0, 3.0],
     "H_low":  [5.0, 3.0, 3.0, 2.5, 2.0, 3.0, 2.0, 2.5, 2.0, 2.0],
     "H_high": [7.0, 5.0, 5.0, 4.5, 4.0, 5.0, 4.0, 4.5, 4.0, 4.0]},
    index=["nuclear", "lignite", "coal", "biomass", "hydro", "CCGT", "OCGT", "oil", "PHS", "ror"])

MERIT_ORDER = ["nuclear", "lignite", "coal", "biomass", "hydro", "CCGT", "OCGT", "oil", "PHS"]
MUST_RUN = "ror"                                      # dispatched at its availability, not in merit order

DEFAULTS = dict(
    loading=0.8,            # committed capacity = dispatch / loading (units run at ~80% of rating)
    damping_k=3.0,          # D_i = damping_k * load_i / W0 : lumped load + generator/governor damping proxy
    min_inertia_frac=0.05,  # floor on M_i, as a fraction of the median node M (avoids M = 0)
    line_limit_scale=0.7,   # thermal limit used in dispatch = scale * s_nom (PyPSA-Eur's N-1 proxy s_max_pu)
    max_sin=0.6,            # ...and never above max_sin * K, i.e. keeps the angle on each line below ~37 deg
)


# ---------------------------------------------------------------- inputs
def load_inputs(n, nodes, edges):
    """Condense the PyPSA network into time-resolved node tables (snapshots x nodes). Run once, then cache."""
    zone = list(nodes.index)
    g = n.generators[n.generators.bus.isin(zone)]
    pmax = n.generators_t.p_max_pu.reindex(columns=g.index)
    pmax = pmax.fillna(g.p_max_pu)                    # constant availability for units without a time series

    def per_node(df, groups):
        return df.T.groupby(groups).sum().T.reindex(columns=zone, fill_value=0.0)

    vre = g[g.carrier.isin(["solar", "onwind", "offwind-ac", "offwind-dc"])]
    ror = g[g.carrier == "ror"]
    loads = n.loads[n.loads.bus.isin(zone)]
    return dict(
        zone=zone, edges=edges.reset_index(drop=True),
        cap=nodes.filter(like="cap_").rename(columns=lambda c: c[4:]),
        vre_MW=per_node(pmax[vre.index] * vre.p_nom, vre.bus),
        ror_MW=per_node(pmax[ror.index] * ror.p_nom, ror.bus),
        load_MW=per_node(n.loads_t.p_set[loads.index], loads.bus),
    )


# ---------------------------------------------------------------- graph operators
class Grid:
    """Incidence matrix A (edges x nodes): angle difference on edge e = (A @ theta)[e] = theta_u - theta_v."""
    def __init__(self, inp):
        zone, e = inp["zone"], inp["edges"]
        idx = {b: i for i, b in enumerate(zone)}
        u, v = e.u.map(idx).values, e.v.map(idx).values
        E, self.N = len(e), len(zone)
        rows = np.r_[np.arange(E), np.arange(E)]
        self.A = sp.csr_matrix((np.r_[np.ones(E), -np.ones(E)], (rows, np.r_[u, v])), shape=(E, self.N))
        self.AT = self.A.T.tocsr()
        self.K = e.K.values.astype(float)
        self.s_nom = e.s_nom_MW.values.astype(float)
        self.u, self.v, self.zone, self.E = u, v, zone, E



# ---------------------------------------------------------------- dispatch + inertia
def _opf_dispatch(grid, cap, load, ror, vre_av, limit):
    """
    Network-aware dispatch (DC optimal power flow as an LP, scipy/HiGHS).
    Minimise sum(rank_cost * synchronous output) with VRE free, subject to nodal balance via DC flow
    (susceptance K) and |flow_e| <= limit_e. Returns (disp DataFrame, vre_used Series).
    """
    N, E = grid.N, grid.E
    C = len(MERIT_ORDER)
    capm = np.array([cap[c].values if c in cap else np.zeros(N) for c in MERIT_ORDER])      # C x N
    nv = C * N + N + N                                                                       # g, vre, theta
    cost = np.zeros(nv)
    cost[: C * N] = np.repeat(np.arange(1, C + 1) * 10.0, N)
    cost[C * N: C * N + N] = -0.1                                                            # prefer VRE
    L = (grid.AT @ sp.diags(grid.K) @ grid.A).tocsr()
    # balance: sum_c g_ic + vre_i - (L theta)_i = load_i - ror_i
    Aeq = sp.hstack([sp.hstack([sp.identity(N)] * C), sp.identity(N), -L]).tocsr()
    beq = (load - ror).values
    F = sp.diags(grid.K) @ grid.A                                                            # flow = F theta
    Aub = sp.vstack([sp.hstack([sp.csr_matrix((E, C * N + N)), F]),
                     sp.hstack([sp.csr_matrix((E, C * N + N)), -F])]).tocsr()
    bub = np.r_[limit, limit]
    bounds = [(0, u) for u in capm.ravel()] + [(0, u) for u in vre_av.values] + [(None, None)] * N
    bounds[C * N + N] = (0, 0)                                                               # theta_0 = 0 (reference)
    from scipy.optimize import linprog
    r = linprog(cost, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if not r.success:
        return None, None
    disp = pd.DataFrame(r.x[: C * N].reshape(C, N).T, index=grid.zone, columns=MERIT_ORDER)
    return disp, pd.Series(r.x[C * N: C * N + N], index=grid.zone)


def build_state(inp, grid, snapshot, vre_scale=1.0, sync_keep=1.0, H=None, dispatch="opf", **params):
    """
    Node state at one snapshot: power injection P, inertia M, damping D.
    vre_scale : factor on available VRE (scalar or per-node Series)        -> more renewables
    sync_keep : fraction of synchronous capacity kept (scalar or Series)   -> fewer machines
    H         : Series of inertia constants per carrier (default H_TABLE['H'])
    dispatch  : 'opf'   = network-aware LP respecting line limits (default; if infeasible, limits are relaxed
                          stepwise and info['limit_relax'] records the factor used)
                'merit' = zone-wide merit order, ignores the network (fast, may give infeasible flows)
    Committed capacity = dispatch / loading. Raises if demand cannot be met.
    """
    p = {**DEFAULTS, **params}
    zone, cap = inp["zone"], inp["cap"].copy()
    H = H_TABLE["H"] if H is None else H
    keep = pd.Series(sync_keep, index=zone, dtype=float) if np.isscalar(sync_keep) else sync_keep.reindex(zone)
    scale = pd.Series(vre_scale, index=zone, dtype=float) if np.isscalar(vre_scale) else vre_scale.reindex(zone)
    sync_cols = [c for c in cap.columns if c in H_TABLE.index]
    cap[sync_cols] = cap[sync_cols].mul(keep, axis=0)

    load = inp["load_MW"].loc[snapshot]
    ror = inp["ror_MW"].loc[snapshot] * keep
    vre_av = inp["vre_MW"].loc[snapshot] * scale
    room = load.sum() - ror.sum()
    if room < 0:
        raise ValueError("Must-run hydro exceeds demand.")

    relax = 1.0
    if dispatch == "opf":
        base = np.minimum(p["line_limit_scale"] * grid.s_nom, p["max_sin"] * grid.K)
        for relax in (1.0, 1.25, 1.5, 2.0, 3.0):
            disp, vre = _opf_dispatch(grid, cap, load, ror, vre_av, base * relax)
            if disp is not None:
                break
        else:
            raise ValueError(f"No feasible dispatch at {snapshot} even with 3x relaxed line limits.")
    else:
        curtail = min(1.0, room / vre_av.sum()) if vre_av.sum() > 0 else 1.0
        vre = vre_av * curtail
        rem = load.sum() - ror.sum() - vre.sum()
        disp = pd.DataFrame(0.0, index=zone, columns=MERIT_ORDER)
        for c in MERIT_ORDER:
            tot = cap[c].sum() if c in cap else 0.0
            take = min(rem, tot)
            if tot > 0:
                disp[c] = cap[c] / tot * take
            rem -= take
        if rem > 1e-6:
            raise ValueError(f"Synchronous capacity short by {rem/1e3:.1f} GW at {snapshot}.")

    committed = pd.DataFrame({c: np.minimum(cap[c], disp[c] / p["loading"]) for c in MERIT_ORDER})
    committed["ror"] = np.minimum(cap["ror"], ror / p["loading"])
    M = 2.0 * committed.mul(H.reindex(committed.columns), axis=1).sum(axis=1) / W0
    n_floor = int((M < p["min_inertia_frac"] * M.median()).sum())
    M = M.clip(lower=p["min_inertia_frac"] * M.median())

    state = pd.DataFrame({
        "P": vre + ror + disp.sum(axis=1) - load, "M": M, "D": p["damping_k"] * load / W0,
        "load": load, "vre": vre, "sync_dispatch": ror + disp.sum(axis=1),
        "committed": committed.sum(axis=1)})
    Hs = committed.mul(H.reindex(committed.columns), axis=1).sum().sum()
    info = dict(snapshot=snapshot, vre_share=vre.sum() / load.sum(),
                curtailed_share=1 - vre.sum() / vre_av.sum() if vre_av.sum() > 0 else 0.0,
                sync_dispatch_GW=(ror.sum() + disp.sum().sum()) / 1e3, committed_GW=committed.sum().sum() / 1e3,
                inertia_GWs=Hs / 1e3, H_system_s=Hs / committed.sum().sum(), M_total=M.sum(),
                D_total=state.D.sum(), nodes_at_M_floor=n_floor, limit_relax=relax, sum_P_MW=state.P.sum())
    return state, info


# ---------------------------------------------------------------- steady state
def steady_state(grid, P, K=None, tol=1e-8, maxit=50):
    """Solve P_i = sum_j K_ij sin(theta_i - theta_j) by Newton from the linear (DC) solution."""
    K = grid.K if K is None else K
    A, N = grid.A, grid.N
    P = np.asarray(P, float) - np.mean(P)             # enforce sum P = 0
    th = np.zeros(N)
    L = (grid.AT @ sp.diags(K) @ A).tocsc()
    th[1:] = spsolve(L[1:, 1:], P[1:])
    ok = False
    for _ in range(maxit):
        d = A @ th
        F = P - grid.AT @ (K * np.sin(d))
        if np.max(np.abs(F)) < tol:
            ok = True
            break
        J = (grid.AT @ sp.diags(K * np.cos(d)) @ A).tocsc()
        th[1:] += spsolve(J[1:, 1:], F[1:])
    d = A @ th
    flow = K * np.sin(d)
    live = K > 0
    return th, dict(converged=ok, stable=bool(np.all(np.cos(d[live]) > 0)), max_angle_rad=float(np.max(np.abs(d[live]))),
                    max_loading_K=float(np.max(np.abs(np.sin(d[live])))), flow_MW=flow,
                    frac_above_snom=float(np.mean(np.abs(flow[live]) > grid.s_nom[live])))


# ---------------------------------------------------------------- simulation
def simulate(grid, state, theta0, omega0=None, P=None, K=None, t_end=30.0, dt=0.05, rtol=1e-6, atol=1e-8):
    """Integrate the swing dynamics. P / K override the state's injections / couplings (disturbances)."""
    M, D = state.M.values, state.D.values
    P = state.P.values if P is None else P
    K = grid.K if K is None else K
    A, AT, N = grid.A, grid.AT, grid.N
    y0 = np.r_[theta0, np.zeros(N) if omega0 is None else omega0]

    def rhs(t, y):
        th, om = y[:N], y[N:]
        return np.r_[om, (P - D * om - AT @ (K * np.sin(A @ th))) / M]

    sol = solve_ivp(rhs, (0, t_end), y0, t_eval=np.arange(0, t_end + dt / 2, dt), method="RK45", rtol=rtol, atol=atol)
    return dict(t=sol.t, theta=sol.y[:N].T, omega=sol.y[N:].T, success=sol.success, dt=dt)


def gen_trip(state, node_idx, dP):
    """Power injection vector after losing dP MW of generation at one node."""
    P = state.P.values.copy()
    P[node_idx] -= dP
    return P


def line_outage(grid, edge_idx):
    K = grid.K.copy()
    K[edge_idx] = 0.0
    return K


# ---------------------------------------------------------------- metrics
def response_metrics(res, state, grid, K=None, sync_tol=0.05, window=0.5):
    """Frequencies relative to the centre of inertia (COI). Synchronised = small frequency spread at the end
    AND no phase slip on any intact line (edge angle moved by < pi)."""
    t, th, om, dt = res["t"], res["theta"], res["omega"], res["dt"]
    M = state.M.values
    K = grid.K if K is None else K
    coi = om @ M / M.sum()
    dev = om - coi[:, None]
    ang = (grid.A @ th.T).T                              # T x E
    live = K > 0
    k = max(1, int(round(window / dt)))
    tail = t >= t[-1] * 0.9
    spread_t = np.abs(dev).max(axis=1)
    slip = np.abs(ang[-1, live] - ang[0, live]).max() >= np.pi if live.any() else False
    synced = bool(spread_t[tail].max() < sync_tol and not slip and res["success"])
    above = np.where(spread_t >= sync_tol)[0]
    return dict(
        rocof_coi_Hz_s=abs(coi[1] - coi[0]) / dt / (2 * np.pi),
        rocof_node_max_Hz_s=float(np.abs(om[k:] - om[:-k]).max() / (k * dt) / (2 * np.pi)),
        freq_dev_max_Hz=float(np.abs(dev).max() / (2 * np.pi)),
        angle_excursion_max_rad=float(np.abs(ang[:, live] - ang[0, live]).max()),
        synced=synced,
        settle_time_s=float(t[above[-1]]) if synced and len(above) else (0.0 if synced else np.nan),
    )


# ================================================================= baseline tools (first-order, N-1, modes)
def line_limits(grid, line_limit_scale=DEFAULTS["line_limit_scale"], max_sin=DEFAULTS["max_sin"]):
    """Dispatch-time line limits [MW] (the same rule build_state uses)."""
    return np.minimum(line_limit_scale * grid.s_nom, max_sin * grid.K)


def uniform_inertia(state, H0=4.0, floor_frac=0.05):
    """Neutral 'traditional grid' baseline: every node has machines sized to its load, M_i = 2*H0*load_i/W0."""
    M = 2.0 * H0 * state.load / W0
    return state.assign(M=M.clip(lower=floor_frac * M.median()))


def simulate_first_order(grid, state, theta0, P=None, K=None, t_end=1.0, dt=0.005, d_floor_frac=0.05):
    """
    First-order Kuramoto:  D_i * theta_i' = P_i - sum_j K_ij sin(theta_i - theta_j)   (inertia M = 0).
    Returns theta and omega = theta' (frequency deviation, rad/s). D is floored so every node has damping.
    """
    D = np.maximum(state.D.values, d_floor_frac * np.median(state.D.values))
    P = state.P.values if P is None else P
    K = grid.K if K is None else K
    A, AT = grid.A, grid.AT
    sol = solve_ivp(lambda t, th: (P - AT @ (K * np.sin(A @ th))) / D, (0, t_end), theta0,
                    t_eval=np.arange(0, t_end + dt / 2, dt), method="LSODA", rtol=1e-8, atol=1e-10)
    th = sol.y.T
    om = (P - (K * np.sin(th @ A.T)) @ A) / D
    return dict(t=sol.t, theta=th, omega=om, success=sol.success, dt=dt, D=D)


def relaxation_time(t, omega, tol_frac=0.02, ref=None):
    """
    Time after which the frequency spread across nodes stays below a threshold.
    Threshold = tol_frac * ref if ref is given (e.g. ref = |final common frequency shift|),
    otherwise tol_frac * the initial peak spread (a loose criterion when the initial jump is huge).
    """
    spread = omega.max(axis=1) - omega.min(axis=1)
    thr = tol_frac * (spread.max() if ref is None else ref)
    above = np.where(spread > thr)[0]
    return float(t[min(above[-1] + 1, len(t) - 1)]) if len(above) else 0.0


def resistance_distance(grid, source, K=None):
    """Effective resistance between `source` and every node (coupling K as conductance)."""
    K = grid.K if K is None else K
    Lp = np.linalg.pinv((grid.AT @ sp.diags(K) @ grid.A).toarray())
    d = np.diag(Lp)
    return d + d[source] - 2 * Lp[source]


def n_minus_1(grid, P, limit_hard=None):
    """Remove each line in turn and re-solve the steady state. Hard limit = thermal rating s_nom."""
    limit_hard = grid.s_nom if limit_hard is None else limit_hard
    th0, ss0 = steady_state(grid, P)
    f0 = ss0["flow_MW"]
    rows = []
    for e in range(grid.E):
        K = line_outage(grid, e)
        live = K > 0
        adj = sp.coo_matrix((np.ones(live.sum()), (grid.u[live], grid.v[live])), shape=(grid.N, grid.N))
        islanded = connected_components(adj, directed=False)[0] > 1
        row = dict(edge=e, u=grid.zone[grid.u[e]], v=grid.zone[grid.v[e]], base_flow_MW=f0[e], islanded=islanded)
        if not islanded:
            th, ss = steady_state(grid, P, K=K)
            f = ss["flow_MW"]
            util = np.abs(f[live]) / limit_hard[live]
            row.update(solved=bool(ss["converged"] and ss["stable"]), max_loading_K=ss["max_loading_K"],
                       max_util_after=float(util.max()), n_over_snom=int((util > 1).sum()),
                       shifted_MW=float(np.abs(f - f0)[live].sum() / 2))
        rows.append(row)
    return pd.DataFrame(rows)


def linear_modes(grid, state, theta0, M=None, K=None):
    """
    Small-signal modes around the steady state: M th'' + D th' + L th = 0, L = A^T diag(K cos(dth)) A.
    Returns DataFrame (frequency_Hz, damping_ratio, real, imag) and the matrix of mode shapes (theta part).
    """
    K = grid.K if K is None else K
    M = state.M.values if M is None else M
    D = state.D.values
    L = (grid.AT @ sp.diags(K * np.cos(grid.A @ theta0)) @ grid.A).toarray()
    N = grid.N
    Am = np.block([[np.zeros((N, N)), np.eye(N)], [-L / M[:, None], -np.diag(D / M)]])
    lam, V = np.linalg.eig(Am)
    modes = pd.DataFrame({"real": lam.real, "imag": lam.imag})
    modes["frequency_Hz"] = np.abs(lam.imag) / (2 * np.pi)
    modes["damping_ratio"] = -lam.real / np.abs(lam)
    return modes, V[:N]