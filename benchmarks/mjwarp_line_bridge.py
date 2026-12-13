"""JSONL interface for the sampled-line Warp model; same fields as live_bridge."""
import argparse
from contextlib import redirect_stdout
import json
import math
import os
import sys

import mujoco as mj
import numpy as np
import warp as wp

from benchmarks.mjwarp_line import BLOCK, DT, D0, LENGTH, LineBatch
from cylinder_thermal import CylinderConfig, CylinderThermal


class Trial:
    def __init__(self, req):
        pad_mm = float(req.get("pad_mm",40))
        if pad_mm not in (10.,40.):
            raise ValueError("pad_mm must be 10 or 40")
        self.pad = pad_mm*.001
        temp = req.get("jaw_start_c")
        temp = 500. if temp is None else float(temp)
        if not 25.<=temp<=500.:
            raise ValueError("jaw_start_c must be in [25,500]")
        self.mode = req.get("interpolation","hold")
        if self.mode not in ("hold","linear"):
            raise ValueError("interpolation must be hold or linear")
        self.rig = LineBatch(pad=self.pad,worlds=1)
        self.th = CylinderThermal(CylinderConfig(overlap_m=self.pad,jaw_initial_c=temp))
        self.qids = {k:int(self.rig.host.joint(k).qposadr[0])
                     for k in ("jaw_left","jaw_right","lift_z","reach_y")}
        self.command = np.zeros(3)

    def step(self, req):
        r = self.rig
        target = np.array([float(req.get(name, self.command[i])) for i,name in
                           enumerate(("closure_m","lift_m","reach_m"))])
        c,h,reach = target
        if not (0<=c<=.017 and 0<=h<=.12 and -.08<=reach<=.02):
            raise ValueError("closure_m [0,.017], lift_m [0,.12], reach_m [-.08,.02]")
        if r.i:
            r.resize(np.array([self.th.state.diameter_m]))
        summed = np.zeros(3)
        weighted = np.zeros(2)
        radial = np.zeros((2,3))
        rot = np.empty(9)
        for i in range(BLOCK):
            cmd = target if self.mode=="hold" else self.command+(target-self.command)*(i+1)/BLOCK
            loads, moments = r.step(cmd[:1],cmd[1],cmd[2])
            q = r.d.qpos.numpy()[0].astype(float)
            if not np.isfinite(q).all():
                raise FloatingPointError("invalid pose")
            mj.mju_quat2Mat(rot,r.d.xquat.numpy()[0,r.b].astype(float))
            radial += moments[0] @ rot.reshape(3,3)
            y, hand = q[r.free+1], q[self.qids["reach_y"]]
            align = min(1.,abs(rot[4]))
            half = .5*(LENGTH*align + r.diameters[0]*math.sqrt(1-align**2))
            overlap = min(self.pad,max(0.,min(y+half,hand+self.pad/2)-max(y-half,hand-self.pad/2)))
            weighted += loads[0,:2]*overlap
            summed += loads[0]
        self.command = target
        angles = tuple(math.atan2(radial[i,2],radial[i,0])%math.tau if summed[i] else math.pi*(1-i)
                       for i in range(2))
        overlap = np.divide(weighted,summed[:2],out=np.zeros(2),where=summed[:2]>0)
        overlap = np.minimum(self.pad,overlap)
        mean = summed / BLOCK
        s = self.th.step(DT*BLOCK,*mean[:2],angles_rad=angles,overlap_m=tuple(overlap))
        jp = {k:float(q[v]) for k,v in self.qids.items()}
        z = q[r.free+2]
        return dict(t_s=r.i*DT,closure_goal_m=c,lift_goal_m=h,reach_goal_m=reach,
                    command_gap_mm=64.-2000*c,command_lift_mm=1000*h,command_reach_mm=1000*reach,
                    billet_xyz_m=q[r.free:r.free+3].tolist(),billet_quat_wxyz=q[r.free+3:r.free+7].tolist(),
                    joints_m=jp,thermal_surface_c=s.surface_profile_c.tolist(),contact_material_angles_rad=angles,
                    hand_axial_mm=1000*hand,billet_axial_mm=1000*y,
                    overlap_left_mm=1000*overlap[0],overlap_right_mm=1000*overlap[1],
                    contact_left_j=float(s.contact_energy_j[0]),contact_right_j=float(s.contact_energy_j[1]),
                    temp_c=s.mean_c,diam_requested_mm=1000*s.diameter_m,
                    diam_collider_mm=1000*r.diameters[0],grip_gap_mm=64.-1000*sum(q[r.jaws]),
                    left_n=float(loads[0,0]),right_n=float(loads[0,1]),support_n=float(loads[0,2]),
                    height_mm=z*1000,slip_mm=1000*(D0/2+jp["lift_z"]-z),energy_error_j=s.energy_error_j)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    reply = sys.stdout
    # Warp's JIT and initialization log must not be mixed with protocol replies.
    with redirect_stdout(sys.stderr):
        if os.environ.get("WARP_CACHE_PATH"):
            wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
        if hasattr(wp.config,"log_level"):
            wp.config.log_level=wp.LOG_WARNING
        if hasattr(wp.config,"quiet"):
            wp.config.quiet=True
        wp.init()
        if a.device not in [str(d) for d in wp.get_devices()]:
            p.error("requested device unavailable; no fallback")
        wp.set_device(a.device)
        trial = None
        for line in sys.stdin:
            try:
                req=json.loads(line)
                if not isinstance(req,dict):
                    raise ValueError("request must be a JSON object")
                op = req.get("op")
                if op=="reset":
                    trial = Trial(req)
                    result=dict(t_s=0.,dt_s=BLOCK*DT,pad_mm=trial.pad*1000,interpolation=trial.mode)
                elif op=="step":
                    if trial is None:
                        raise ValueError("reset first")
                    result=trial.step(req)
                elif op=="quit":
                    print(json.dumps({"ok":True}),file=reply,flush=True)
                    return
                else:
                    raise ValueError("op must be reset, step or quit")
                print(json.dumps({"ok":True,**result},allow_nan=False),file=reply,flush=True)
            except (TypeError,ValueError,OverflowError) as exc:
                print(json.dumps({"ok":False,"error":str(exc)}),file=reply,flush=True)


if __name__=="__main__":
    main()
