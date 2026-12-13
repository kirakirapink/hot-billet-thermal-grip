"""Verify documented keyboard sequence against telemetry from the actual viewer."""
import argparse
import json
from pathlib import Path
import re

KEYS = ("t_s","temp_c","diameter_mm","left_n","right_n","z_mm","lift_mm","reach_mm")
LOG = re.compile(r"([0-9.]+)s +([0-9.]+)C +collider=([0-9.]+)mm "
                 r"+jaws=([0-9.]+)/([0-9.]+)N +z=([0-9.]+)mm "
                 r"+lift=([0-9.]+)mm +reach=(-?[0-9.]+)mm")


def verify(log):
    rows=[dict(zip(KEYS,map(float,r))) for r in LOG.findall(log)]
    if len(rows)<3:
        raise ValueError("not enough valid live-viewer telemetry")
    peak=max(rows,key=lambda r:r["z_mm"])
    last=rows[-1]
    return dict(controls="G,D×16,W×16,Q×4,O", highest_billet=peak, last=last,
                passed=(peak["z_mm"]>90 and last["z_mm"]<25 and last["reach_mm"]<-18
                        and last["left_n"]<.1 and last["right_n"]<.1
                        and abs(last["lift_mm"]-80)<1 and last["temp_c"]<rows[0]["temp_c"]),
                rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=verify(a.log.read_text())
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},ensure_ascii=False,indent=2))
    raise SystemExit(0 if report["passed"] else 1)
