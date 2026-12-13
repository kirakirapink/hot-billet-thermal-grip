"""Static free-billet verification: analytic, plane stress, and 3D tetrahedra.

Run from repo root (requires NumPy and SciPy):
  OPENBLAS_NUM_THREADS=1 python benchmarks/thermoelastic_reference.py \
    --output results/thermoelastic.json --rim-csv results/thermoelastic_rim.csv

No gripper force in the solid solve. Two thermal snapshots use prescribed
jaw loads only as heat-transfer inputs, not as mechanical tractions.
Contraction is positive. All geometry uses the initial hot configuration.
"""
import argparse
import csv
from itertools import permutations
import json
from math import pi, tau
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aluminum_fem import free_disk
from cylinder_thermal import CylinderConfig, CylinderThermal


R, LENGTH, ALPHA, E, NU, HOT = .020, .100, 30e-6, 20.2e9, .42, 500.
CASES = ("uniform_10K", "uniform_20K", "quadrupole", "linear_gradient")


def manufactured(x, z):
    """Signed temperature increments at normalized x,z in the unit disk."""
    return {
        "uniform_10K": np.full_like(x, -10.),
        "uniform_20K": np.full_like(x, -20.),
        "quadrupole": -20. - 15.*(x*x-z*z),
        "linear_gradient": -20. + 10.*x,
    }


def snapshots():
    fields, records = {}, {}
    for jaw_c, enabled, name in [(500., False, "insulated"), (500., True, "hot_jaws"),
                                 (25., True, "cold_jaws")]:
        c = CylinderConfig(jaw_initial_c=jaw_c, contact_enabled=enabled)
        model = CylinderThermal(c)
        start = perf_counter()
        residual = 0.
        for _ in range(1500):
            s = model.step(.02, 10., 10.)
            residual = max(residual, abs(s.energy_error_j))
        fields[name] = s.profile_c - HOT
        records[name] = dict(jaw_initial_c=jaw_c, enabled=enabled, mean_c=s.mean_c,
                             shrink_um=1000*s.shrink_mm, into_jaws_j=sum(s.contact_energy_j),
                             max_balance_error_j=residual, runtime_s=perf_counter()-start)
    return fields, records


def plane(nr, ns, snapshots_by_name):
    # For w = x+i z, the free 2D displacement
    # u_x+i u_z = alpha*(-20*w - 5*w^3/R^2)
    # has isotropic strain alpha*(-20-15*(x^2-z^2)/R^2) and zero shear.
    # This is an exact *plane-stress* reference, not a 3D stress-free solution.
    angle = tau*np.arange(ns)/ns
    radial = (np.arange(nr)+.5)[:, None]/nr
    fields = manufactured(radial*np.cos(angle), radial*np.sin(angle))
    if (nr, ns) == (8, 32):
        fields.update(snapshots_by_name)
    results = {}
    start = perf_counter()
    for name, dt in fields.items():
        raw = free_disk(dt+HOT, diameter=2*R, initial_c=HOT, alpha=ALPHA, young=E, poisson=NU)
        results[name] = {k: float(v) for k, v in raw.items()}
    return dict(rings=nr, sectors=ns, nodes=nr*ns+1, cases=results,
                runtime_s=perf_counter()-start)


def mesh(n):
    """Concentric square→disk map extruded along Y, 6 conforming tets per cube."""
    ny = 5*n//2
    iy, ix, iz = np.mgrid[0:ny+1, 0:n+1, 0:n+1]
    a, b = 2*ix/n-1., 2*iz/n-1.
    x_dominant = np.abs(a) >= np.abs(b)
    rad = R*np.maximum(np.abs(a), np.abs(b))
    angle = np.where(x_dominant,
                     np.where(a < 0, pi, 0.) + pi/4 * b/np.where(a == 0, 1., a),
                     np.where(b < 0, 1.5*pi, .5*pi) - pi/4 * a/np.where(b == 0, 1., b))
    xyz = np.stack((rad*np.cos(angle), LENGTH*(iy/ny-.5), rad*np.sin(angle)), axis=-1)
    ids = np.arange(iy.size).reshape(iy.shape)
    base = ids[:-1, :-1, :-1].reshape(-1)
    strides = [(n+1)**2, n+1, 1]
    offsets = np.array([[0, i, i+j, i+j+k] for i, j, k in permutations(strides)])
    tet = (base[:, None, None] + offsets).reshape(-1, 4)
    return xyz.reshape(-1, 3), ids, tet


def project(field, xyz, volume):
    """Bilinear polar interpolation with a small scalar heat-balance correction.

    Replicate the axially averaged 2D data at all y. This does not restore
    unresolved gradients near the jaws or ends of the actual billet.
    """
    nr, ns = field.shape
    x, _, z = xyz.T
    u = np.arctan2(z, x)*ns/tau
    j = np.floor(u).astype(int)
    w = u-j
    r = np.minimum(np.hypot(x, z)*nr/R+0.5, nr)
    f = np.vstack([np.full(ns, field[0].mean()), field])
    i = np.minimum(np.floor(r).astype(int), nr-1)
    lo = (1-w)*f[i, j % ns] + w*f[i, (j+1) % ns]
    hi = (1-w)*f[i+1, j % ns] + w*f[i+1, (j+1) % ns]
    raw = lo + (r-i)*(hi-lo)
    correction = np.average(field.mean(axis=1), weights=2*np.arange(nr)+1) - np.average(raw, weights=volume)
    return raw + correction, float(correction)


def solid(n, fields, save_rim=False):
    """Independent 3D, small-strain isotropic linear-elastic tetrahedral solve."""
    start = perf_counter()
    xyz, ids, tet = mesh(n)
    nodes = xyz[tet]
    jac = nodes[:, 1:] - nodes[:, :1]
    volume = np.abs(np.linalg.det(jac))/6
    if volume.min() <= 0:
        raise ValueError("degenerate tetrahedron")
    inv = np.linalg.inv(jac)
    grad = np.concatenate((-inv.sum(axis=2, keepdims=True), inv), axis=2)
    # Engineering strain [xx, yy, zz, xy, yz, zx]. Unit gradients in SI.
    b = np.zeros((len(tet), 6, 12))
    for i in range(3):
        b[:, i, i::3] = grad[:, i]
    for m, (i, j) in enumerate(((0, 1), (1, 2), (2, 0)), start=3):
        b[:, m, i::3] = grad[:, j]
        b[:, m, j::3] = grad[:, i]
    mu = E/(2*(1+NU))
    lam = E*NU/((1+NU)*(1-2*NU))
    c = np.diag([2*mu]*3+[mu]*3)
    c[:3, :3] += lam
    dof = (3*tet[..., None] + np.arange(3)).reshape(-1, 12)
    nd = 3*len(xyz)
    btc = (b.transpose(0, 2, 1)*volume[:, None, None]) @ c
    rows = np.repeat(dof, 12, axis=1)
    cols = np.tile(dof, (1, 12))
    stiffness = coo_matrix(((btc @ b).ravel(), (rows.ravel(), cols.ravel())),
                           shape=(nd, nd)).tocsc()
    del rows, cols
    mid, h = len(ids)//2, n//2
    center, xp, xm = ids[mid, h, h], ids[mid, n, h], ids[mid, 0, h]
    zp, zm = ids[mid, h, n], ids[mid, h, 0]
    yp, ym = ids[-1, h, h], ids[0, h, h]
    # Remove only six rigid-body modes. The analytic affine-temperature
    # displacement used below already obeys these gauge constraints.
    free = np.ones(nd, dtype=bool)
    free[[3*center, 3*center+1, 3*center+2, 3*xp+1, 3*xp+2, 3*zp+1]] = False
    factor = splu(stiffness[free, :][:, free], permc_spec="MMD_AT_PLUS_A")
    setup = perf_counter()-start

    centroid = nodes.mean(axis=1)
    increments = manufactured(centroid[:, 0]/R, centroid[:, 2]/R)
    corrections = {}
    for name, source in fields.items():
        increments[name], corrections[name] = project(source, centroid, volume)
    solutions, rim = {}, []
    for name, dt in increments.items():
        start_solve = perf_counter()
        eth = ALPHA * dt[:, None] * np.array([1., 1., 1., 0., 0., 0.])
        rhs = np.bincount(dof.ravel(), (btc @ eth[..., None]).ravel(), minlength=nd)
        u = np.zeros(nd)
        u[free] = factor.solve(rhs[free])
        solve_time = perf_counter()-start_solve
        # Include the six eliminated DOFs in the equilibrium check.
        residual = np.max(np.abs(stiffness@u - rhs))/np.max(np.abs(rhs))
        elastic = (b @ u[dof, None])[..., 0] - eth
        stress = elastic@c.T
        energy = 0.5*np.sum(volume*np.sum(stress*elastic, axis=1))
        deviator = stress.copy()
        deviator[:, :3] -= stress[:, :3].mean(axis=1, keepdims=True)
        vm = np.sqrt(1.5*(np.sum(deviator[:, :3]**2, axis=1)+2*np.sum(stress[:, 3:]**2, axis=1)))
        u = u.reshape(-1, 3)
        data = dict(x_um=1e6*(u[xm, 0]-u[xp, 0]), z_um=1e6*(u[zm, 2]-u[zp, 2]),
                    length_um=1e6*(u[ym, 1]-u[yp, 1]),
                    bow_x_um=1e6*(.5*(u[ym, 0]+u[yp, 0])-u[center, 0]),
                    mean_law_um=-2e6*R*ALPHA*np.average(dt, weights=volume),
                    peak_von_mises_mpa=1e-6*vm.max(), strain_energy_j=energy,
                    residual_relative_inf=residual, solve_s=solve_time)
        if name in ("uniform_10K", "uniform_20K", "linear_gradient"):
            # Exact 3D conformal displacement for Delta T(x) = c + g.x:
            # alpha*((c+g.x)*x - 0.5*|x|²*g); stress vanishes everywhere.
            const = -10. if name == "uniform_10K" else -20.
            g = np.array([10./R if name == "linear_gradient" else 0., 0., 0.])
            exact = ALPHA*((const + xyz@g)[:, None]*xyz - .5*(xyz*xyz).sum(axis=1)[:, None]*g)
            data["max_node_error_um"] = 1e6*np.linalg.norm(u-exact, axis=1).max()
        if save_rim:
            edges = ids[mid].ravel()
            edges = [k for k in edges if abs(np.hypot(xyz[k, 0], xyz[k, 2])-R) < 1e-10]
            for k in sorted(edges, key=lambda i: np.arctan2(xyz[i, 2], xyz[i, 0]) % tau):
                x, _, z = xyz[k]
                dx, _, dz = u[k]
                rim.append(dict(case=name, theta_rad=np.arctan2(z, x) % tau,
                                x_m=x, z_m=z, ux_m=dx, uz_m=dz,
                                radial_shrink_um=-1e6*(x*dx+z*dz)/R))
        solutions[name] = {key: float(value) for key, value in data.items()}
    return dict(cells_across=n, axial_cells=len(ids)-1, nodes=len(xyz), tetrahedra=len(tet),
                volume_ratio_to_cylinder=float(volume.sum()/(pi*R*R*LENGTH)),
                setup_factorization_s=setup, runtime_s=perf_counter()-start,
                projection_correction_k=corrections, cases=solutions), rim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rim-csv", type=Path)
    args = parser.parse_args()
    fields, thermal = snapshots()
    planes = [plane(n, 4*n, fields) for n in (4, 8, 16)]
    solids = []
    for n in (4, 8, 12):
        record, rim = solid(n, fields, save_rim=(n == 12))
        solids.append(record)
    report = dict(
        model="Free linear thermoelastic solid. No contact forces, dynamics, plasticity or creep.",
        units="SI; shrinkage positive in um. Midspan X/Z diameters and centerline length.",
        geometry=dict(diameter_m=2*R, length_m=LENGTH, axis="Y", initial_c=HOT),
        material=dict(alpha_per_k=ALPHA, young_pa=E, poisson=NU),
        thermal_inputs=dict(dt_s=.02, steps=1500, load_n_per_side=10., cases=thermal),
        analytic=dict(uniform_10K_um=12., uniform_20K_um=24.,
                      quadrupole_plane_stress_only_x_z_um=[30., 18.],
                      linear_gradient_3d_bow_x_um=-18.75),
        plane_stress=planes, solid_3d=solids,
        software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))
    for record in planes+solids:
        for name, truth in (("uniform_10K", 12.), ("uniform_20K", 24.)):
            case = record["cases"][name]
            if max(abs(case[k]-truth) for k in ("x_um", "z_um")) > 1e-6:
                raise ArithmeticError("uniform contraction check failed")
    if max(s["residual_relative_inf"] for r in solids for s in r["cases"].values()) > 1e-7:
        raise ArithmeticError("static equilibrium check failed")
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text+"\n", encoding="utf-8")
    else:
        print(text)
    if args.rim_csv:
        args.rim_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.rim_csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rim[0])
            writer.writeheader()
            writer.writerows(rim)


if __name__ == "__main__":
    main()
