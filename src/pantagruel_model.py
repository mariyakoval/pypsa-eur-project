"""
pantagruel_model.py - Kuramoto-type swing dynamics on the PanTaGruEl grid (shared by notebooks 02 and 03).

Equations (per-unit on a 100 MW base, time in s, angles in rad, frequency deviation omega = d(theta)/dt in rad/s):

    buses with a generator (M_i > 0):   M_i * theta_i'' + D_i * theta_i' = P_i - sum_j K_ij sin(theta_i - theta_j)
    buses without a generator (M_i = 0): D_i * theta_i' = P_i - sum_j K_ij sin(theta_i - theta_j)

The second case is the first-order (Kuramoto) equation; loads in the structure-preserving model are frequency dependent
but have no rotating mass. `order=1` applies the first-order equation at every bus (all inertia removed).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.integrate import solve_ivp

SETTLE_HZ = 0.010          # "synchronised" = frequencies of all machines within 10 mHz of each other


class Grid:
    """Holds the prepared network (notebook 01) as flat arrays and offers the physics functions."""

    def __init__(self, in_dir):
        in_dir = Path(in_dir)
        self.nodes = pd.read_csv(in_dir / "nodes.csv", index_col=0)
        self.edges = pd.read_csv(in_dir / "edges.csv")
        self.meta = json.load(open(in_dir / "metadata.json"))
        self.circuits = pd.read_csv(in_dir / "circuits.csv") if (in_dir / "circuits.csv").exists() else None
        self.S_BASE = self.meta["S_BASE_MW"]
        self.N, self.E = len(self.nodes), len(self.edges)
        self.I, self.J, self.K = self.edges.i.values, self.edges.j.values, self.edges.K_pu.values
        self.limit_MW = self.edges.limit_MW.values.astype(float)
        self.P0, self.M, self.D = self.nodes.P_pu.values, self.nodes.M_pu.values, self.nodes.D_pu.values
        self.gen = np.where(self.M > 0)[0]        # buses with a rotating machine -> second-order dynamics
        self.load = np.where(self.M == 0)[0]      # all other buses -> first-order dynamics
        self.Ng = len(self.gen)
        # helper matrices for the sparse Jacobian
        self._sel = sp.coo_matrix((np.ones(self.Ng), (self.gen, np.arange(self.Ng))), shape=(self.N, self.Ng))
        self._inv_D_load = np.zeros(self.N)
        self._inv_D_load[self.load] = 1 / self.D[self.load]

    def with_inertia(self, M_new, D_new=None):
        """Copy of the grid with different inertia (and optionally damping) at the buses; used for sensitivity tests.
        Buses whose new inertia is zero switch to first-order dynamics."""
        import copy
        g = copy.copy(self)
        g.M = np.asarray(M_new, float)
        g.D = self.D if D_new is None else np.asarray(D_new, float)
        g.gen, g.load = np.where(g.M > 0)[0], np.where(g.M == 0)[0]
        g.Ng = len(g.gen)
        g._sel = sp.coo_matrix((np.ones(g.Ng), (g.gen, np.arange(g.Ng))), shape=(g.N, g.Ng))
        g._inv_D_load = np.zeros(g.N)
        g._inv_D_load[g.load] = 1 / g.D[g.load]
        return g

    # ------------------------------------------------------------------ network operators
    def laplacian(self, w):
        """Weighted graph Laplacian with edge weights w (used both for linearisation and Newton steps)."""
        A = sp.coo_matrix((np.r_[w, w], (np.r_[self.I, self.J], np.r_[self.J, self.I])), shape=(self.N, self.N))
        return (sp.diags(np.bincount(self.I, w, self.N) + np.bincount(self.J, w, self.N)) - A).tocsr()

    def out_flow(self, theta, Kv=None):
        """Power leaving every bus through its lines: sum_j K_ij sin(theta_i - theta_j)."""
        Kv = self.K if Kv is None else Kv
        f = Kv * np.sin(theta[self.I] - theta[self.J])
        return np.bincount(self.I, f, self.N) - np.bincount(self.J, f, self.N)

    def line_loading(self, theta, Kv=None, limit_MW=None):
        """|flow| / thermal limit of every corridor (NaN where the corridor has been removed)."""
        Kv = self.K if Kv is None else Kv
        limit_MW = self.limit_MW if limit_MW is None else limit_MW
        flow = np.abs(Kv * np.sin(theta[..., self.I] - theta[..., self.J])) * self.S_BASE
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(limit_MW > 0, flow / limit_MW, np.nan)

    # ------------------------------------------------------------------ steady state
    def steady_state(self, P=None, Kv=None, start=None, keep=None, tol=1e-9, maxit=40):
        """Newton's method (with step halving) for  sum_j K_ij sin(theta_i - theta_j) = P_i.
        `keep` (boolean mask) restricts the problem to one connected piece of the grid, e.g. after islands were cut off.
        The first kept bus is the angle reference. Returns (angles, converged)."""
        P = self.P0 if P is None else P
        Kv = self.K if Kv is None else Kv
        th = np.zeros(self.N) if start is None else start.copy()
        idx = np.arange(self.N) if keep is None else np.where(keep)[0]
        free = idx[1:]
        for _ in range(maxit):
            r = (self.out_flow(th, Kv) - P)[idx]
            nr = np.abs(r).max()
            if nr < tol:
                return th, True
            L = self.laplacian(Kv * np.cos(th[self.I] - th[self.J])).tocsc()
            step = np.zeros(self.N)
            step[free] = sla.spsolve(L[free][:, free].tocsc(), -r[1:])
            if not np.isfinite(step).all():
                return th, False
            a = 1.0                                   # halve the step until the residual really decreases
            while a > 1 / 64 and np.abs((self.out_flow(th + a * step, Kv) - P)[idx]).max() > (1 - 1e-4 * a) * nr:
                a /= 2
            th = th + a * step
        return th, False

    def rebalance(self, P, keep=None):
        """If generation and demand of a connected piece do not match (e.g. after islanding), all buses settle at a common
        frequency offset w_s = sum(P)/sum(D) and every bus changes its injection by -D_i*w_s (damping response).
        Returns the adjusted injections and the offset in Hz."""
        keep = np.ones(self.N, bool) if keep is None else keep
        w_s = P[keep].sum() / self.D[keep].sum()
        P_eff = np.where(keep, P - self.D * w_s, 0.0)
        return P_eff, w_s / (2 * np.pi)

    # ------------------------------------------------------------------ dynamics
    def model(self, Kv=None, order=2):
        """Right-hand side and sparse Jacobian. State: [theta (N), omega at generator buses (Ng)] for order 2, theta for order 1."""
        Kv = self.K if Kv is None else Kv
        N, gen, load, D, M, I, J = self.N, self.gen, self.load, self.D, self.M, self.I, self.J
        if order == 1:
            rhs = lambda t, y, P: (P - self.out_flow(y, Kv)) / D
            jac = lambda t, y, P: (-sp.diags(1 / D) @ self.laplacian(Kv * np.cos(y[I] - y[J]))).tocsc()
            return rhs, jac

        def rhs(t, y, P):
            theta, omega = y[:N], y[N:]
            F = self.out_flow(theta, Kv)
            dtheta = np.empty(N)
            dtheta[load] = (P[load] - F[load]) / D[load]            # first-order buses
            dtheta[gen] = omega                                     # machines: angle follows their frequency
            domega = (P[gen] - F[gen] - D[gen] * omega) / M[gen]    # swing equation
            return np.r_[dtheta, domega]

        def jac(t, y, P):
            L = self.laplacian(Kv * np.cos(y[:N][I] - y[:N][J]))
            return sp.bmat([[-sp.diags(self._inv_D_load) @ L, self._sel],
                            [-sp.diags(1 / M[gen]) @ L[gen, :], -sp.diags(D[gen] / M[gen])]], format="csc")
        return rhs, jac

    def simulate(self, P, theta_start, T, Kv=None, order=2, dt=0.1, rtol=1e-6, atol=1e-8):
        """Integrate the dynamics (stiff solver: nodes without inertia react within milliseconds, machines within seconds).
        Starts with all machine frequencies at zero deviation. Stops early if some intact line's angle difference passes pi
        (its two ends have slipped apart = loss of synchronism)."""
        Kv = self.K if Kv is None else Kv
        rhs, jac = self.model(Kv, order)
        active = np.where(Kv > 0)[0]
        slip = lambda t, y, P: np.pi - np.abs(y[self.I[active]] - y[self.J[active]]).max()
        slip.terminal, slip.direction = True, -1
        y0 = theta_start.copy() if order == 1 else np.r_[theta_start, np.zeros(self.Ng)]
        sol = solve_ivp(rhs, (0, T), y0, method="Radau", jac=jac, t_eval=np.arange(0, T + dt / 2, dt),
                        args=(P,), rtol=rtol, atol=atol, events=slip)
        assert sol.status >= 0, sol.message
        f_Hz = np.array([rhs(0, sol.y[:, k], P)[:self.N] for k in range(sol.y.shape[1])]) / (2 * np.pi)
        return dict(t=sol.t, theta=sol.y[:self.N].T, f=f_Hz, slipped=(sol.status == 1), Kv=Kv)

    def measure(self, res, settle_hz=SETTLE_HZ):
        """Summary numbers of one run. Frequencies are judged at the machines (generator buses): buses without a machine
        have almost no damping and show meaningless spikes when a neighbouring line is cut."""
        f, t = res["f"][:, self.gen], res["t"]
        spread = f.max(axis=1) - f.min(axis=1)                      # frequency spread over all machines, per time step
        above = np.where(spread >= settle_hz)[0]
        settle = 0.0 if len(above) == 0 else (np.nan if above[-1] == len(t) - 1 else t[above[-1] + 1])
        outcome = "lost synchronism" if res["slipped"] else ("re-synchronised" if np.isfinite(settle) else "not settled in time")
        return dict(outcome=outcome, peak_Hz=float(np.abs(f).max()), settle_s=settle, spread=spread,
                    peak_loading=float(np.nanmax(self.line_loading(res["theta"], res["Kv"]))))


# ====================================================================== dispatch (used by notebook 01)
def opf_dispatch(buses, edges, gens, S_BASE=100.0, limit_scale=1.0, return_slack=False):
    """Economic dispatch as a DC optimal power flow (linear program, scipy/HiGHS), following Pagnier & Jacquod (S2).

    Minimise  sum(marginal_cost * output)  subject to power balance at every bus (DC flow = K_ij * angle difference),
    0 <= output <= capacity, and |flow| <= limit_scale * thermal limit on every corridor (parallel circuits added up).
    `buses` needs columns bus, demand_MW; `edges` u, v, x_eff, limit_MW; `gens` bus, pmax_MW, marginal_cost.
    Returns the output of every generator in MW (same index as `gens`).

    With return_slack=True the limits are made elastic instead: the problem is solved for the smallest total limit violation
    and the violation on every corridor [MW] is returned. This shows where the grid is too weak for the demand."""
    from scipy.optimize import linprog
    pos = pd.Series(np.arange(len(buses)), index=buses["bus"].values)
    n, ng, ne = len(buses), len(gens), len(edges)
    I, J = pos[edges["u"]].values, pos[edges["v"]].values
    K = 1 / edges["x_eff"].values
    limit = limit_scale * edges["limit_MW"].values / S_BASE
    # unknowns: generator outputs (ng), bus angles (n; bus 0 is the angle reference) and, if elastic, one slack per corridor (ne)
    Lap = (sp.diags(np.bincount(I, K, n) + np.bincount(J, K, n))
           - sp.coo_matrix((np.r_[K, K], (np.r_[I, J], np.r_[J, I])), shape=(n, n))).tocsr()
    Gmap = sp.coo_matrix((np.ones(ng), (pos[gens["bus"]].values, np.arange(ng))), shape=(n, ng)).tocsr()
    Flow = sp.coo_matrix((np.r_[K, -K], (np.r_[np.arange(ne), np.arange(ne)], np.r_[I, J])), shape=(ne, n)).tocsr()
    Z, Zs = sp.csr_matrix((ne, ng)), sp.csr_matrix((n, ne))
    b_eq = -buses["demand_MW"].values / S_BASE                     # balance at EVERY bus: Lap*theta - generation = -demand
    bounds = [(0, p / S_BASE) for p in gens["pmax_MW"]] + [(0, 0)] + [(None, None)] * (n - 1)
    if return_slack:
        A_eq = sp.hstack([-Gmap, Lap, Zs]).tocsr()
        A_ub = sp.vstack([sp.hstack([Z, Flow, -sp.identity(ne)]), sp.hstack([Z, -Flow, -sp.identity(ne)])]).tocsr()
        cost = np.r_[np.zeros(ng + n), np.ones(ne)]                # minimise the total violation only
        bounds = bounds + [(0, None)] * ne
    else:
        A_eq = sp.hstack([-Gmap, Lap]).tocsr()
        A_ub = sp.vstack([sp.hstack([Z, Flow]), sp.hstack([Z, -Flow])]).tocsr()   # flow <= limit and -flow <= limit
        cost = np.r_[gens["marginal_cost"].values.astype(float), np.zeros(n)]
    res = linprog(cost, A_ub=A_ub, b_ub=np.r_[limit, limit], A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Dispatch optimisation failed (line limits x {limit_scale}): {res.message}")
    if return_slack:
        return pd.Series(res.x[ng + n:] * S_BASE, index=edges.index)
    return pd.Series(res.x[:ng] * S_BASE, index=gens.index)
