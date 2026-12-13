"""Static micrometre contact gate: same centre and same pad placement after resize."""
import json
import math

import mujoco

from cylinder_mechanical import CylinderRig


def probe():
    rig = CylinderRig(tilt_rad=0., offset_m=0.)
    out = []
    for shrink_um in (0., 5., 12., 24., 48., 0.):
        # The production rig does not accept reheating above the hot size, but
        # allows returning to its same hot radius. This is only a static gate.
        rig._resize(.040-shrink_um*1.e-6)
        m, d = rig.model, rig.data
        # Jaw half-gap 19.9975 mm; total gap 39.995 mm.
        for name in ("jaw_left","jaw_right"):
            d.qpos[m.joint(name).qposadr[0]] = .0120025
        # Move the jaws and cylinder up together so table contact cannot confuse the gate.
        d.qpos[m.joint("lift_z").qposadr[0]] = .040
        d.qpos[m.joint("billet_free").qposadr[0]+2] = .060
        d.qvel[:] = 0.
        mujoco.mj_forward(m,d)
        cid=m.geom("billet_cylinder").id
        pads={m.geom("pad_left").id,m.geom("pad_right").id}
        distances = [float(c.dist) for c in d.contact
                     if (c.geom1 == cid and c.geom2 in pads) or
                        (c.geom2 == cid and c.geom1 in pads)]
        row=dict(diameter_shrink_um=shrink_um,collider_radius_mm=1000*m.geom_size[cid,0],
                 jaw_gap_mm=39.995, contacts=len(distances),
                 min_gap_um=1.e6*min(distances) if distances else None)
        out.append(row)
    assert out[0]["contacts"] > 0 and out[0]["min_gap_um"] < 0
    assert out[-1]["contacts"] == out[0]["contacts"]
    assert math.isclose(out[-1]["min_gap_um"],out[0]["min_gap_um"],abs_tol=1.e-6)
    assert all(row["contacts"] == 0 for row in out[2:5])
    return dict(backend="mujoco-cpu",version=mujoco.__version__,rows=out)


if __name__ == "__main__":
    print(json.dumps(probe(),indent=2))
