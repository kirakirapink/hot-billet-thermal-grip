"""Symmetric quasi-static FEM jaw contact, driven by online billet cooling.

Run: OPENBLAS_NUM_THREADS=1 python -m benchmarks.contact_fem --output runs/contact_fem

The billet deforms under thermal strain AND compressive normal forces. End-to-end
feedback uses the computed normal reactions, not a prerecorded diameter or CSV.
The axial contact lines are linearized at the undeformed tangent generators.
This solves a normal equilibrium problem, not a lift/drop trajectory. The only
gravity/friction quantity is a separate, necessary Coulomb capacity check.
"""
from __future__ import annotations

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import nnls
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from benchmarks.thermoelastic_reference import ALPHA, E, HOT, LENGTH, NU, R, mesh, project
from cylinder_thermal import CylinderConfig, CylinderThermal

K_JAW = 90_000.0  # N/m, actuator stiffness per side
MU = 0.18
G = 9.81


class Solid:
    """3D tetrahedra on one octant. Mirror symmetry removes rigid-body modes.

    K u = H delta_T + W.T f/4. For symmetry each octant sees one quarter
    of the total load on one jaw. W returns inward displacement on its line.
    The FE operator is constant: a single factorization suffices for every
    thermal increment and contact active set.
    """

    def __init__(self, n=8):
        if not isinstance(n, int) or n < 4 or n % 4:
            raise ValueError("cells across diameter must be a multiple of four >= 4")
        start = perf_counter()
        self.n = n
        xyz, _, full = mesh(n)
        keep = np.all(xyz >= -1e-12, axis=1)
        ids = np.cumsum(keep)-1
        self.xyz = xyz[keep].copy()
        self.xyz[np.abs(self.xyz) < 1e-12] = 0.
        self.tet = ids[full[np.all(keep[full], axis=1)]]
        self.free = (self.xyz != 0.).ravel()  # u_normal = 0 on each mirror plane
        x = self.xyz[self.tet]
        jac = x[:, 1:] - x[:, :1]
        self.vol = np.abs(np.linalg.det(jac))/6
        if np.min(self.vol) <= 0 or len(self.tet)*8 != len(full):
            raise ValueError("invalid mirrored mesh")
        inv = np.linalg.inv(jac)
        grads = np.concatenate((-inv.sum(axis=2, keepdims=True), inv), axis=2)
        # Engineering shear; strain order xx,yy,zz,xy,yz,zx.
        b = np.zeros((len(self.tet), 6, 12))
        for i in range(3):
            b[:, i, i::3] = grads[:, i]
        for a, (i, j) in enumerate(((0, 1), (1, 2), (2, 0)), start=3):
            b[:, a, i::3] = grads[:, j]
            b[:, a, j::3] = grads[:, i]
        shear = E/(2*(1+NU))
        c = np.diag([2*shear]*3+[shear]*3)
        c[:3, :3] += E*NU/((1+NU)*(1-2*NU))
        self.b, self.c = b, c
        self.dof = dof = (3*self.tet[..., None] + np.arange(3)).reshape(-1, 12)
        nd = self.xyz.size
        btc = (b.transpose(0, 2, 1)*self.vol[:, None, None]) @ c
        self.K = coo_matrix(((btc@b).ravel(),
                             (np.repeat(dof, 12, axis=1).ravel(), np.tile(dof,(1,12)).ravel())),
                            shape=(nd, nd)).tocsc()
        self.H = coo_matrix(((ALPHA*btc[:, :, :3].sum(axis=2)).ravel(),
                             (dof.ravel(), np.repeat(np.arange(len(dof)), 12))),
                            shape=(nd, len(dof))).tocsc()
        self.lu = splu(self.K[self.free, :][:, self.free], permc_spec="MMD_AT_PLUS_A")
        cfg = CylinderConfig()
        self.shape = cfg.rings, cfg.sectors
        centers = x.mean(axis=1)
        # project() is linear. Build its exact operator once; temperature input
        # is symmetric across all mirror planes, with the axial average repeated.
        eye = np.eye(cfg.rings*cfg.sectors)
        self.P = np.column_stack([project(t.reshape(self.shape), centers, self.vol)[0] for t in eye])
        self.setup_s = perf_counter()-start

    def solve(self, rhs):
        u = np.zeros_like(rhs)
        u[self.free] = self.lu.solve(rhs[self.free])
        return u

    def at_pad(self, length_m):
        """Weight the radial displacement along the tangent at X=R, Z=0.

        Include the pad edge, interpolating its value and load consistently
        if it lies between two axial stations. Full-pad loads are normalized
        by the octant symmetry, not by an assumed number of active nodes.
        """
        if not 0 < length_m <= LENGTH:
            raise ValueError("expected a positive pad length <= cylinder length")
        x, y, z = self.xyz.T
        edge = np.flatnonzero((np.abs(x-R) < 1e-12) & (z == 0.))
        edge = edge[np.argsort(y[edge])]
        stations = y[edge]
        end = length_m/2
        samples = np.r_[stations[stations < end-1e-12], end]
        w = np.zeros((len(samples), self.xyz.size))
        for i, a in enumerate(samples):
            j = int(np.clip(np.searchsorted(stations, a), 1, len(edge)-1))
            fraction = (a-stations[j-1])/(stations[j]-stations[j-1])
            w[i, 3*edge[j-1]] = -(1-fraction)
            w[i, 3*edge[j]] = -fraction
        return w, samples


class JawContact:
    """Condense the complete FE system to a small unilateral contact problem.

    Command d is inward overtravel *per jaw*, positive beyond the hot tangent.
    f is nonnegative, with sum(f) the normal force on one jaw. The physical
    spring deflection sum(f)/k is common to all contact stations.
    g = W u_T + (C + 11ᵀ/k) f - d >= 0; f >= 0; f·g = 0.
    No tensile contact is allowed; g is the remaining separation in metres.
    """

    def __init__(self, solid: Solid, pad_m=.040, stiffness=K_JAW):
        if not stiffness > 0:
            raise ValueError("positive jaw stiffness required")
        self.solid, self.pad_m, self.k = solid, pad_m, stiffness
        self.W, self.y = solid.at_pad(pad_m)
        adj = solid.solve(self.W.T)
        self.C = (self.W@adj)/4
        self.T = (solid.H.T@adj).T @ solid.P
        if not np.allclose(self.C, self.C.T, rtol=1e-7, atol=1e-17):
            raise ArithmeticError("loss of compliance reciprocity")
        # Transform the convex quadratic minimization to nonnegative least
        # squares. Scaling to micrometres keeps the tolerances well conditioned.
        self.Q = (self.C+self.C.T)/2 + 1/stiffness
        self.L = np.linalg.cholesky(1e6*self.Q)
        self.inv_L = np.linalg.inv(self.L)

    def equilibrium(self, delta_t, command_m):
        if not isfinite(command_m):
            raise ValueError("finite overtravel required")
        free = self.T@np.asarray(delta_t).ravel()
        rhs = command_m-free
        if rhs.max() <= 0.:
            f = np.zeros(len(rhs))
        else:
            f = nnls(self.L.T, self.inv_L@(1e6*rhs))[0]
        gap = self.Q@f-rhs
        return free, f, gap

    def recover(self, delta_t, command_m):
        """Resolve all 3D DOFs and independently audit condensation/equilibrium."""
        solid = self.solid
        free, f, gap = self.equilibrium(delta_t, command_m)
        temp = solid.P@np.asarray(delta_t).ravel()
        rhs = solid.H@temp + self.W.T@f/4
        u = solid.solve(rhs)
        residual = (solid.K@u-rhs)[solid.free]
        actual = self.W@u
        ztip = np.argmin(np.linalg.norm(solid.xyz-[0., 0., R], axis=1))
        strain = (solid.b@u[solid.dof, None])[..., 0]
        strain[:, :3] -= ALPHA*temp[:, None]
        energy = 4*np.sum(solid.vol*np.sum((strain@solid.c.T)*strain, axis=1))
        return dict(force_n=float(f.sum()), active_stations=int((f > 1e-8).sum()),
                    free_x_um=float(2e6*free[0]), loaded_x_um=float(2e6*actual[0]),
                    loaded_z_um=float(-2e6*u[3*ztip+2]),
                    max_condensation_error_m=float(np.max(np.abs(actual-free-self.C@f))),
                    max_gap_violation_m=float(max(0., -min(gap))),
                    complementarity_j=float(np.abs(gap)@f),
                    equilibrium_relative_inf=float(np.max(np.abs(residual))/max(1., np.max(np.abs(rhs)))),
                    strain_energy_j=float(energy)), u.reshape(-1, 3)


def verify(contact):
    """Uniform temperature, rigid 39.995-mm gap, unloading, elastic energy."""
    shape = contact.solid.shape
    rigid = JawContact(contact.solid, contact.pad_m, stiffness=np.inf)
    gate = []
    for cooling in (0., 10., 20., 0.):
        check, _ = rigid.recover(np.full(shape, -cooling), 2.5e-6)
        if abs(check["free_x_um"] - 2e6*R*ALPHA*cooling) > 1e-6:
            raise ArithmeticError("uniform thermal contraction failed")
        gate.append(dict(cooling_k=cooling, **check))
    if [r["force_n"] > 1e-6 for r in gate] != [True, False, False, True]:
        raise ArithmeticError("contact loss/reclosure failed")
    # Any flat gap forces a uniform positive displacement on active stations;
    # the rigid test thus gives effective FE compliance for the series test.
    comp = 2.5e-6/gate[0]["force_n"]
    control = []
    for cooling in (0., 10., 20.):
        imposed = 115e-6
        prediction = (imposed-ALPHA*R*cooling)/(comp + 1/contact.k)
        entry, _ = contact.recover(np.full(shape, -cooling), imposed)
        if abs(entry["force_n"]-prediction) > 1e-7:
            raise ArithmeticError("series-spring check failed")
        if abs(entry["strain_energy_j"]-comp*prediction**2) > 1e-11:
            raise ArithmeticError("mechanical work check failed")
        control.append(dict(cooling_k=cooling, series_prediction_n=prediction, **entry))
    return dict(rigid_gate=gate, series=control, normal_compliance_m_per_n=comp)


def command(t, case):
    """Centered, mirror-symmetric, position-controlled trial without lift."""
    if case == "rescue" and t >= 25:
        return 500e-6
    if case == "release_early" and t >= 5:
        return -500e-6
    f = min(1., max(0., (t-.2)/.6))
    return -.012 + .012115*f*f*(3-2*f)


def trial(contact, case, seconds=90., dt=.02, snapshots=False):
    """Lagged staggered solve: force(t) → temperature(t+dt) → force(t+dt).

    Continue the centered normal-only equilibrium even after static capacity
    is exceeded. There is no post-slip trajectory. No CSV input is used.
    """
    c = CylinderConfig(overlap_m=contact.pad_m, contact_enabled=case != "insulated",
                       jaw_initial_c=25. if case == "cold_jaws" else HOT)
    m = CylinderThermal(c)
    frozen = np.zeros(contact.solid.shape)
    n = round(seconds/dt)
    if n < 1 or abs(n*dt-seconds) > 1e-8:
        raise ValueError("seconds must be a positive multiple of dt")
    capacity = c.mass_kg*G/(2*MU)
    loss = zero = None
    max_error = max_overlap = max_comp = 0.
    sample, nodes = [], []
    durations = []
    start = perf_counter()
    for i in range(n+1):
        tick = perf_counter()
        t = i*dt
        s = m.state
        d = command(t, case)
        delta = frozen if case == "marginal_fixed" else s.profile_c-HOT
        free, f, gaps = contact.equilibrium(delta, d)
        force = float(f.sum())
        loaded = free + contact.C@f
        margin = 2*MU*(force-capacity)
        if t >= 1.8 and loss is None and margin <= 0:
            loss = dict(t_s=t, force_n=force, loaded_x_um=float(2e6*loaded[0]))
        if t >= 1.8 and zero is None and force <= 1e-8:
            zero = t
        max_overlap = max(max_overlap, -float(gaps.min()))
        max_comp = max(max_comp, float(np.abs(gaps)@f))
        max_error = max(max_error, abs(s.energy_error_j))
        if i == n or i % max(1, round(1/dt)) == 0:
            sample.append(dict(case=case, t_s=t, command_um=d*1e6, mean_c=s.mean_c,
                               free_mean_um=s.shrink_mm*1000, free_x_um=float(2e6*free[0]),
                               loaded_x_um=float(2e6*loaded[0]), normal_n_per_jaw=force,
                               actual_gap_mm=2e3*(R-d+force/contact.k),
                               coulomb_margin_n=margin, total_heat_into_jaws_j=sum(s.contact_energy_j),
                               active_stations=int((f > 1e-8).sum())))
        if i < n:
            m.step(dt, force, force)
            durations.append(perf_counter()-tick)
        if snapshots and (i == n or t in (1., 30., 42.)):
            check, _ = contact.recover(delta, d)
            nodes.append(dict(t_s=t, **check))
    if max_overlap > 1e-10 or max_comp > 1e-10 or max_error > 1e-5:
        raise ArithmeticError("contact/heat balance check failed")
    return dict(case=case, duration_s=seconds, dt_s=dt, pad_mm=1e3*contact.pad_m,
                first_capacity_deficit=loss, first_normal_contact_loss_s=zero,
                final=sample[-1], peak_interpenetration_m=max_overlap,
                peak_complementarity_j=max_comp, peak_thermal_residual_j=max_error,
                node_recoveries=nodes, runtime_s=perf_counter()-start,
                step_p95_ms=float(1e3*np.percentile(durations, 95))), sample


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--output", type=Path, default=Path("runs/contact_fem"))
    args = arg.parse_args()
    records, rows, checks, sweeps = [], [], [], []
    for n in (8, 16, 24):
        solid = Solid(n)
        contact = JawContact(solid)
        check = verify(contact)
        checks.append(dict(cells_across=n, octant_nodes=len(solid.xyz),
                           octant_tetrahedra=len(solid.tet), setup_s=solid.setup_s, **check))
        nominal, samples = trial(contact, "marginal_shrink", snapshots=True)
        sweeps.append(dict(cells_across=n, **nominal))
        if n == 16:
            records.append(nominal)
            rows.extend(samples)
            for case in ("marginal_fixed", "rescue", "release_early", "short_pad",
                         "insulated", "cold_jaws"):
                tool = JawContact(solid, .010) if case == "short_pad" else contact
                result, samples = trial(tool, case, snapshots=True)
                records.append(result)
                rows.extend(samples)
            for dt in (.04, .01):
                sweeps.append(dict(cells_across=n, **trial(contact, "marginal_shrink", dt=dt)[0]))
    by_case = {r["case"]: r for r in records}
    if (by_case["marginal_fixed"]["first_capacity_deficit"] is not None
            or by_case["rescue"]["first_capacity_deficit"] is not None
            or by_case["marginal_shrink"]["first_capacity_deficit"] is None
            or by_case["release_early"]["first_normal_contact_loss_s"] != 5.):
        raise ArithmeticError("paired control cases failed")
    report = dict(
        method="Symmetric 3D linear thermoelastic FEM + unilateral tangent-line contact; implicit elastic equilibrium and staggered polar heat flow.",
        limits="No motion, tilt, shear solve, lift, slip or fall. Static friction capacity is not a drop prediction. Continued normal histories assume a centered fixture. Contact stress is not mesh independent.",
        defaults=dict(diameter_m=2*R, length_m=LENGTH, hot_c=HOT, ambient_c=25.,
                      alpha_per_k=ALPHA, young_pa=E, poisson=NU, overtravel_m=115e-6,
                      spring_per_jaw_n_m=K_JAW, mu=MU, threshold_per_jaw_n=CylinderConfig().mass_kg*G/(2*MU),
                      cells_across=16, thermal_dt_s=.02),
        cases=records, convergence=sweeps, checks=checks,
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version()))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"contact_fem.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    with (args.output/"contact_fem.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for item in records:
        print(item["case"], item["first_capacity_deficit"], item["first_normal_contact_loss_s"])


if __name__ == "__main__":
    main()
