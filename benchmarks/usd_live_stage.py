"""Verified OpenUSD frontend for the external MuJoCo process; not an Isaac Kit extension."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from benchmarks.bridge_motion_validation import ramp,request


def cube(stage, path, size, xyz, rgb):
    c = UsdGeom.Cube.Define(stage,path)
    c.CreateSizeAttr(1.)
    movement = c.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    movement.Set(Gf.Vec3d(*xyz))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    c.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))
    return movement


class VisualBilletStage:
    """Write authored visual state, intentionally no USD physics schemas."""
    def __init__(self,stage,pad_mm):
        self.stage=stage
        self.pad_mm=pad_mm
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        stage.SetTimeCodesPerSecond(50.)
        stage.SetFramesPerSecond(50.)
        scene=UsdGeom.Xform.Define(stage,"/World")
        stage.SetDefaultPrim(scene.GetPrim())
        cube(stage,"/World/Floor",(.48,.56,.01),(0.,.024,-.005),(.43,.48,.51))
        cube(stage,"/World/Mast",(.076,.048,.314),(0.,.202,.181),(.32,.40,.47))
        pads=(.008,pad_mm*.001,.030)
        self.pad_l=cube(stage,"/World/LeftPad",pads,(-.036,0.,.02),(.64,.70,.74))
        self.pad_r=cube(stage,"/World/RightPad",pads,(.036,0.,.02),(.64,.70,.74))
        self.palm=cube(stage,"/World/Palm",(.132,.048,.028),(0.,0.,.100),(.14,.38,.48))
        self.arm=cube(stage,"/World/Arm",(.046,.224,.030),(0.,.101,.160),(.68,.75,.77))
        self.billet=UsdGeom.Cylinder.Define(stage,"/World/Billet")
        self.billet.CreateAxisAttr(UsdGeom.Tokens.y)
        self.billet.CreateHeightAttr(.100)
        self.translate=self.billet.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        self.orient=self.billet.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        self.radius=self.billet.CreateRadiusAttr()
        self.color=self.billet.CreateDisplayColorAttr()
        self.extent=self.billet.CreateExtentAttr()
        prim=self.billet.GetPrim()
        self.temp=prim.CreateAttribute("thermomech:temperatureC",Sdf.ValueTypeNames.Double)
        self.sectors=prim.CreateAttribute("thermomech:surfaceTemperatureC",Sdf.ValueTypeNames.FloatArray)
        self.force=prim.CreateAttribute("thermomech:normalForceN",Sdf.ValueTypeNames.Double2)

    def update(self,event,clock=Usd.TimeCode.Default()):
        if not event.get("ok",False):
            raise ValueError("no valid live event")
        self.translate.Set(Gf.Vec3d(*event["billet_xyz_m"]),clock)
        w,x,y,z=event["billet_quat_wxyz"]
        self.orient.Set(Gf.Quatd(w,Gf.Vec3d(x,y,z)),clock)
        radius=event["diam_collider_mm"]*.0005
        self.radius.Set(radius,clock)
        self.extent.Set(Vt.Vec3fArray([Gf.Vec3f(-radius,-.05,-radius),Gf.Vec3f(radius,.05,radius)]),clock)
        t=float(event["temp_c"])
        f=min(1.,max(0.,(t-25.)/475.))
        self.color.Set(Vt.Vec3fArray([Gf.Vec3f(.25+.75*f,.35-.22*f,.72-.66*f)]),clock)
        self.temp.Set(t,clock)
        self.sectors.Set(Vt.FloatArray(event["thermal_surface_c"]),clock)
        self.force.Set(Gf.Vec2d(event["left_n"],event["right_n"]),clock)
        j=event["joints_m"]
        yy,zz=j["reach_y"],.020+j["lift_z"]
        self.pad_l.Set(Gf.Vec3d(-.036+j["jaw_left"],yy,zz),clock)
        self.pad_r.Set(Gf.Vec3d(.036-j["jaw_right"],yy,zz),clock)
        self.palm.Set(Gf.Vec3d(0.,yy,zz+.080),clock)
        self.arm.Set(Gf.Vec3d(0.,yy+.101,zz+.140),clock)


def capture(out):
    out.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateInMemory()
    display=VisualBilletStage(stage,40.)
    frame_stats={}
    with subprocess.Popen([sys.executable,"-m","benchmarks.live_bridge"],text=True,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=1) as p:
        try:
            request(p,{"op":"reset","pad_mm":40,"jaw_start_c":25,"interpolation":"linear"})
            for i in range(325):
                t=i*.02
                answer=request(p,{"op":"step",
                    "closure_m":.012500*ramp(t,.2,.8)*(1-ramp(t,5.,5.2)),
                    "lift_m":.080*ramp(t,1.,1.8),
                    "reach_m":-.020*ramp(t,2.5,4.5)})
                tcode=Usd.TimeCode(i+1)
                # Default keeps live consumers current; samples let us audit the stage later.
                display.update(answer)
                display.update(answer,tcode)
                if i in (249,324):
                    frame_stats[i+1]=answer
        finally:
            request(p,{"op":"quit"})
    stage.SetStartTimeCode(1.)
    stage.SetEndTimeCode(325.)
    path=out/"stage.usda"
    stage.GetRootLayer().Export(str(path))
    reopened=Usd.Stage.Open(str(path))
    prim=reopened.GetPrimAtPath("/World/Billet")
    record={}
    for i in frame_stats:
        clock=Usd.TimeCode(i)
        translation=prim.GetAttribute("xformOp:translate").Get(clock)
        radius=prim.GetAttribute("radius").Get(clock)
        t=prim.GetAttribute("thermomech:temperatureC").Get(clock)
        normal=prim.GetAttribute("thermomech:normalForceN").Get(clock)
        real=frame_stats[i]
        assert not prim.GetAppliedSchemas()
        assert all(math.isclose(x,y,abs_tol=1e-9) for x,y in zip(translation,real["billet_xyz_m"]))
        assert abs(radius*2000-real["diam_collider_mm"])<1e-7
        assert abs(t-real["temp_c"])<1e-9
        assert all(abs(a-b)<1e-9 for a,b in zip(normal,(real["left_n"],real["right_n"])))
        record[str(i)]=dict(z_mm=1000*translation[2],radius_mm=1000*radius,
                            temp_c=t,jaw_normal_n=list(normal),
                            sector_count=len(prim.GetAttribute("thermomech:surfaceTemperatureC").Get(clock)))
    assert record["250"]["z_mm"]>90 and record["325"]["z_mm"]<25
    result=dict(passed=True,scope="OpenUSD visual ingest, standalone CPU; no Kit physics",usd_version=Usd.GetVersion(),
                frames=record)
    (out/"usd_live_stage.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/usd_live_stage"))
    capture(p.parse_args().output)
