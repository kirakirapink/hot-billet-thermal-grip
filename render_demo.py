"""Render a short 3D preview of the coupled run (requires FFmpeg)."""
import argparse
from pathlib import Path
import subprocess

import mujoco

from mechanical import GripRig
from thermal import ThermalConfig, ThermalModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=float, default=3)
    p.add_argument("--output", type=Path, default=Path("runs/grip.mp4"))
    args = p.parse_args()
    if not 0.2 <= args.seconds <= 30:
        p.error("duration must be between 0.2 and 30 s")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg = ThermalConfig()
    rig = GripRig(width_m=cfg.width_m)
    therm = ThermalModel(cfg)
    h, w, fps = 480, 640, 25
    frames = round(args.seconds * fps)
    steps = round(1 / fps / rig.dt)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{w}x{h}", "-framerate", str(fps), "-i", "-",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)]
    s = therm.state
    with mujoco.Renderer(rig.model, height=h, width=w) as renderer:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            assert encoder.stdin is not None
            for i in range(frames):
                left = right = 0.0
                for _ in range(steps):
                    g = rig.step(s.width_m)
                    left += g.left_N
                    right += g.right_N
                s = therm.step(steps * rig.dt, left / steps, right / steps)
                renderer.update_scene(rig.data, camera="overview")
                encoder.stdin.write(renderer.render().tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg exited with an error")


if __name__ == "__main__":
    main()
