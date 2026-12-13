"""Exercise the real stdio bridge with axial motion, contact loads and live cooling."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

CASES = ("marginal_stream", "marginal_interpolated", "hold_hot", "hold_cold", "transport_smooth", "transport_abrupt", "outside_pad")


def ramp(t, a, b):
    x=max(0.,min((t-a)/(b-a),1.))
    return x*x*(3-2*x)


def request(proc, value):
    proc.stdin.write(json.dumps(value)+"\n")
    proc.stdin.flush()
    text=proc.stdout.readline()
    if not text:
        raise RuntimeError("bridge closed before replying")
    data=json.loads(text)
    if not data["ok"]:
        raise RuntimeError(data["error"])
    return data


def validate(seconds=8., out=None):
    results=[]
    with subprocess.Popen([sys.executable,"-m","benchmarks.live_bridge"],text=True,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=1) as proc:
        try:
            for name in CASES:
                cold=not (name.startswith("marginal_") or name=="hold_hot")
                mode="linear" if name=="marginal_interpolated" else "hold"
                request(proc,{"op":"reset","pad_mm":40,"jaw_start_c":25 if cold else 500,
                              "interpolation":mode})
                rows=[]
                latencies=[]
                for i in range(round(seconds/.02)):
                    t=i*.02
                    c=(.012115 if name.startswith("marginal_") else .012500)*ramp(t,.2,.8)
                    h=.080*ramp(t,1.,1.8)
                    r=0.
                    if name=="transport_smooth":
                        r=-.038*ramp(t,3.,5.)
                    if name=="transport_abrupt" and t>=3.:
                        r=-.038
                    if name=="outside_pad":
                        r=-.078*ramp(t,.1,.7)
                    start=perf_counter()
                    s=request(proc,{"op":"step","closure_m":c,"lift_m":h,"reach_m":r})
                    latencies.append(1000*(perf_counter()-start))
                    row={k:s[k] for k in ("t_s","hand_axial_mm","billet_axial_mm","overlap_left_mm",
                                          "overlap_right_mm","left_n","right_n","height_mm",
                                          "support_n","energy_error_j","temp_c","diam_collider_mm",
                                          "contact_left_j","contact_right_j","command_reach_mm")}
                    row["relative_axial_mm"]=row["billet_axial_mm"]-row["hand_axial_mm"]
                    rows.append(row)
                row=rows[-1]
                after=[r for r in rows if r["t_s"]>2.]
                result=dict(case=name,jaw_start_c=25 if cold else 500,
                            duration_s=row["t_s"], max_height_mm=max(r["height_mm"] for r in rows),
                            final_height_mm=row["height_mm"],final_support_n=row["support_n"],final_hand_axial_mm=row["hand_axial_mm"],
                            final_billet_axial_mm=row["billet_axial_mm"],
                            max_abs_relative_axial_mm_after_2s=max(abs(r["relative_axial_mm"]) for r in after) if after else None,
                            final_contact_j=row["contact_left_j"]+row["contact_right_j"],
                            final_collider_shrink_um=1000*(40.-row["diam_collider_mm"]),
                            max_energy_error_j=max(abs(r["energy_error_j"]) for r in rows),
                            ipc_ms=dict(p50=float(np.percentile(latencies,50)),
                                        p95=float(np.percentile(latencies,95)),
                                        max=max(latencies),
                                        over_20ms=sum(v>20 for v in latencies)))
                result["interpolation"]=mode
                result["jaw_overtravel_um"]=115 if name.startswith("marginal_") else 500
                results.append(result)
                if out is not None:
                    with (out/f"{name}.csv").open("w",newline="") as f:
                        w=csv.DictWriter(f,fieldnames=list(rows[0]))
                        w.writeheader()
                        w.writerows(rows)
        finally:
            if proc.poll() is None:
                request(proc,{"op":"quit"})
    d={r["case"]:r for r in results}
    if seconds>=7:
        assert d["hold_hot"]["final_height_mm"]>80 and d["hold_hot"]["final_support_n"]<.1
        assert d["hold_cold"]["final_contact_j"]>d["hold_hot"]["final_contact_j"]+10
        assert d["transport_smooth"]["final_billet_axial_mm"] < -30
        assert d["transport_abrupt"]["max_abs_relative_axial_mm_after_2s"] > 15
        assert d["outside_pad"]["max_height_mm"]<30
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds",type=float,default=8.)
    p.add_argument("--output",type=Path,default=Path("runs/bridge_motion"))
    a=p.parse_args()
    if not .02 <= a.seconds <= 120:
        p.error("seconds must be between .02 and 120")
    a.output.mkdir(exist_ok=True,parents=True)
    s=json.dumps(validate(a.seconds,a.output),indent=2,allow_nan=False)+"\n"
    (a.output/"summary.json").write_text(s)
    print(s,end="")
