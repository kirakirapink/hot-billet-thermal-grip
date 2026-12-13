"""Independent, traction-free, small-strain plane-stress FE check (SI).

Compares a volume-average diameter law to two directional diameters. This is
a free slice, not the loaded 3-D cylinder or a contact/drop solver.
"""
from math import pi
import numpy as np


def free_disk(temperature_c, *, diameter=.04, initial_c=500., alpha=30e-6,
              young=20.2e9, poisson=.42):
    """Linear triangular mesh on polar cells, theta from +x toward +z.

    Thermal sectors are centered on nodes' azimuths. A wedge receives the
    mean of its two half-sector contributions, preserving the field mean.
    Uses a dense solve intentionally limited to small validation meshes.
    """
    t = np.asarray(temperature_c, dtype=float)
    if t.ndim != 2 or not np.all(np.isfinite(t)):
        raise ValueError("expected finite [radial, angular] temperatures")
    nr, ns = t.shape
    if nr < 1 or ns < 8 or ns % 4 or nr*ns > 1024:
        raise ValueError("use at most 1024 cells, sectors a multiple of 4 >= 8")
    if not (np.isfinite([diameter, initial_c, alpha, young, poisson]).all()
            and diameter > 0 and young > 0 and -1 < poisson < .5):
        raise ValueError("invalid linear elastic properties or diameter")
    angle = 2*pi*np.arange(ns)/ns
    ray = np.column_stack((np.cos(angle), np.sin(angle)))
    xy = np.vstack([np.zeros((1, 2))] +
                   [ray*(diameter*i/(2*nr)) for i in range(1, nr+1)])
    tris, delta = [], []
    for i in range(nr):
        for j in range(ns):
            k = (j+1) % ns
            p, q = 1+i*ns+j, 1+i*ns+k
            dt = (t[i, j]+t[i, k])/2-initial_c
            tris.append((p-ns if i else 0, p, q))
            delta.append(dt)
            if i:
                tris.append((p-ns, q, q-ns))
                delta.append(dt)
    tri = np.array(tris)
    x = xy[tri]
    # Gradients of the linear basis and engineering shear convention.
    matrix = np.concatenate((np.ones((*tri.shape, 1)), x), axis=2)
    area = .5*np.linalg.det(matrix)
    grad = np.linalg.inv(matrix)[:, 1:]
    b = np.zeros((len(tri), 3, 6))
    b[:, 0, ::2] = b[:, 2, 1::2] = grad[:, 0]
    b[:, 1, 1::2] = b[:, 2, ::2] = grad[:, 1]
    c = young/(1-poisson**2)*np.array([[1, poisson, 0], [poisson, 1, 0],
                                        [0, 0, (1-poisson)/2]])
    thermal = alpha*np.array(delta)[:, None]*np.array([1., 1., 0.])
    btc = (area[:, None, None]*b.transpose(0, 2, 1)) @ c
    dof = (2*tri[..., None] + [0, 1]).reshape(-1, 6)
    nd = len(xy)*2
    stiff, force, u = np.zeros((nd, nd)), np.zeros(nd), np.zeros(nd)
    np.add.at(stiff, (dof[:, :, None], dof[:, None, :]), btc @ b)
    np.add.at(force, dof, (btc @ thermal[..., None])[..., 0])
    rim = 1+(nr-1)*ns
    # Fix only translation at the origin and rigid rotation at the +x rim.
    free = np.ones(nd, dtype=bool)
    free[[0, 1, 2*rim+1]] = False
    u[free] = np.linalg.solve(stiff[np.ix_(free, free)], force[free])
    eps = (b @ u[dof, None])[..., 0]
    sx, sz, tau = ((eps-thermal) @ c.T).T
    edge = u.reshape(-1, 2)[rim::ns//4]
    return dict(
        mean_law_um=-1e6*diameter*np.average(thermal[:, 0], weights=area),
        area_equivalent_um=-.5e6*diameter*np.average(eps[:, 0]+eps[:, 1], weights=area),
        x_um=1e6*(edge[2, 0]-edge[0, 0]),
        z_um=1e6*(edge[3, 1]-edge[1, 1]),
        peak_von_mises_mpa=1e-6*np.sqrt(sx*sx+sz*sz-sx*sz+3*tau*tau).max(),
    )


if __name__ == "__main__":
    from cylinder_thermal import CylinderConfig, CylinderThermal
    for jaw_c in (500., 25.):
        for enabled in (False, True):
            cfg = CylinderConfig(jaw_initial_c=jaw_c, contact_enabled=enabled)
            model = CylinderThermal(cfg)
            for _ in range(1500):
                state = model.step(.02, 10., 10.)
            result = free_disk(state.profile_c, diameter=cfg.diameter_m,
                               initial_c=cfg.initial_c, alpha=cfg.alpha_per_k)
            print(f"30 s | jaws {jaw_c:g} C | transfer {enabled} | "
                  f"into jaws {sum(state.contact_energy_j):.5f} J | "
                  f"thermal {state.shrink_mm*1000:.6f} um")
            print("  ", {key: round(float(v), 6) for key, v in result.items()})
