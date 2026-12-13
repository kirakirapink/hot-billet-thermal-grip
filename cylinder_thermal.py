"""Polar finite-volume thermal model of a horizontal aluminium billet.

Material-fixed cross-section: sector i is centered on angle 2*pi*i/sectors,
from local +X toward local +Z; the cylinder axis is local +Y. Axial temperatures
are averaged. Two end faces lose heat; each jaw touches only its axial overlap.
All constants are illustrative, not calibrated for a specific alloy or surface.
SI except temperatures in Celsius and explicitly named mm outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, inf, isfinite, pi, sqrt, tau

import numpy as np

SIGMA = 5.670374419e-8
Pair = tuple[float, float]
ZERO = (0.0, 0.0)


@dataclass(frozen=True)
class CylinderConfig:
    diameter_m: float = 0.040
    length_m: float = 0.100
    density_kg_m3: float = 2700.0  # reference density, not temperature-adjusted
    initial_c: float = 500.0
    ambient_c: float = 25.0
    jaw_initial_c: float | None = None  # same as billet by default
    cp_j_kgk: float = 1200.0
    k_w_mk: float = 215.0
    alpha_per_k: float = 30e-6
    rings: int = 8
    sectors: int = 32
    convection_w_m2k: float = 15.0
    emissivity: float = 0.30
    jaw_capacity_j_k: float = 250.0  # per steel jaw
    jaw_air_area_m2: float = 0.008  # per jaw, excludes working face
    jaw_emissivity: float = 0.60
    overlap_m: float = 0.040
    effective_modulus_pa: float = 22e9
    pressure_cap_pa: float = 10e6
    asperity_hardness_pa: float = 60e6
    contact_enabled: bool = True
    h_ref_w_m2k: float = 5000.0
    pressure_ref_pa: float = 1e6
    pressure_exponent: float = 0.65
    h_max_w_m2k: float = 50000.0

    def __post_init__(self):
        if type(self.rings) is not int or self.rings < 2:
            raise ValueError("rings must be an integer >= 2")
        if type(self.sectors) is not int or self.sectors < 4:
            raise ValueError("sectors must be an integer >= 4")
        if type(self.contact_enabled) is not bool:
            raise ValueError("contact_enabled must be a boolean")
        for name, value in vars(self).items():
            if name == "contact_enabled" or (name == "jaw_initial_c" and value is None):
                continue
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name.endswith("_c"):
                if value <= -273.15:
                    raise ValueError(f"{name} must exceed absolute zero")
            elif name.endswith("emissivity"):
                if not 0 <= value <= 1:
                    raise ValueError(f"{name} must be in [0,1]")
            elif name in ("alpha_per_k", "convection_w_m2k", "jaw_air_area_m2", "h_ref_w_m2k"):
                if value < 0:
                    raise ValueError(f"{name} cannot be negative")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.overlap_m > self.length_m:
            raise ValueError("jaw overlap cannot exceed cylinder length")
        if self.alpha_per_k * (self.initial_c - min(self.ambient_c, self.jaw_start_c)) >= 1:
            raise ValueError("thermal strain allows a non-positive diameter")

    @property
    def mass_kg(self):
        return self.density_kg_m3 * pi * (self.diameter_m / 2)**2 * self.length_m

    @property
    def jaw_start_c(self):
        return self.initial_c if self.jaw_initial_c is None else self.jaw_initial_c


@dataclass(frozen=True)
class CylinderState:
    """Pairs are left/right. Heat is positive billet → jaw; ambient loss positive.

    profile_c[r,i] is cell-centered, from the axis out. surface_profile_c[i]
    is the external face average over sector i, NOT a point-contact temperature.
    surface_c is the estimated local interface temperature on the billet side.
    """
    time_s: float
    mean_c: float
    center_c: float
    surface_c: Pair
    jaw_c: Pair
    diameter_m: float
    shrink_mm: float
    scale: float
    pressure_pa: Pair
    area_m2: Pair
    projected_area_m2: Pair
    arc_width_m: Pair
    asperity_area_estimate_m2: Pair
    conductance_w_m2k: Pair
    resistance_k_w: Pair
    heat_w: Pair
    contact_energy_j: Pair
    ambient_energy_j: float
    jaw_ambient_energy_j: Pair
    energy_error_j: float
    profile_c: np.ndarray
    surface_profile_c: np.ndarray


def _pair(a):
    return float(a[0]), float(a[1])


class CylinderThermal:
    """Implicit internal conduction, then implicit exchange with jaws and air.

    Both substeps conserve energy (including ambient loss). This split is first
    order in time. The small-strain FV domain stays fixed at the hot reference;
    the output free diameter comes from the volume-mean temperature.
    """

    def __init__(self, cfg: CylinderConfig | None = None):
        self.cfg = c = cfg if cfg is not None else CylinderConfig()
        self.radius = c.diameter_m / 2
        self.dr = self.radius / c.rings
        self.da = tau / c.sectors
        self.angles = self.da * np.arange(c.sectors)
        self.side_area = self.radius * self.da * c.length_m
        self.half_r = self.dr / (2*c.k_w_mk)  # areal resistance [m² K/W]
        mid = np.arange(c.rings) + 0.5
        self.end_area = (mid * self.dr**2 * self.da)[:, None]
        self.cap = self.end_area * (c.length_m * c.density_kg_m3 * c.cp_j_kgk)

        # Each interior face occurs once. Periodic angular conduction is
        # diagonal in Fourier space; every mode leaves a small radial system.
        gr = c.k_w_mk * c.length_m * self.da * np.arange(1, c.rings)
        gt = c.k_w_mk * c.length_m / (mid * self.da)
        kr = (np.diag(np.r_[gr, 0.0] + np.r_[0.0, gr])
              - np.diag(gr, 1) - np.diag(gr, -1))
        modes = 4*np.sin(pi*np.arange(c.sectors//2 + 1) / c.sectors)**2
        self.operator = (kr + modes[:, None, None]*np.diag(gt)) / self.cap
        self.last_dt = None
        t = np.full((c.rings, c.sectors), c.initial_c, dtype=float)
        t.flags.writeable = False
        self.state = CylinderState(
            time_s=0.0, mean_c=c.initial_c, center_c=c.initial_c,
            surface_c=(c.initial_c,)*2, jaw_c=(c.jaw_start_c,)*2,
            diameter_m=c.diameter_m, shrink_mm=0.0, scale=1.0,
            pressure_pa=ZERO, area_m2=ZERO, projected_area_m2=ZERO,
            arc_width_m=ZERO, asperity_area_estimate_m2=ZERO,
            conductance_w_m2k=ZERO, resistance_k_w=(inf, inf), heat_w=ZERO,
            contact_energy_j=ZERO, ambient_energy_j=0.0, jaw_ambient_energy_j=ZERO,
            energy_error_j=0.0, profile_c=t, surface_profile_c=t[-1],
        )

    def _diffuse(self, old, dt):
        if dt != self.last_dt:
            self.propagator = np.linalg.inv(np.eye(self.cfg.rings) + dt*self.operator)
            self.last_dt = dt
        # Subtract a constant first to preserve uniform temperatures exactly.
        ref = old[0, 0]
        modes = np.fft.rfft(old - ref)
        new = np.einsum("kij,jk->ik", self.propagator, modes)
        return ref + np.fft.irfft(new, n=self.cfg.sectors)

    def _air_h(self, t, emissivity):
        a = self.cfg.ambient_c + 273.15
        b = t + 273.15
        return self.cfg.convection_w_m2k + emissivity*SIGMA*(a+b)*(a*a+b*b)

    def _contacts(self, forces, angles, overlaps):
        """Hertz line-contact footprint with a tunable lower bound on width.

        Pressure cap is a phenomenological spreading approximation, not a
        plasticity solve. Conductance is per macroscopic curved footprint;
        the microscopic area proxy is never multiplied into the flux.
        """
        c, r = self.cfg, self.radius
        bands = np.zeros((2, c.sectors))
        area, proj, h, p = (np.zeros(2) for _ in range(4))
        for j, (force, angle, overlap) in enumerate(zip(forces, angles, overlaps)):
            if force <= 0 or overlap <= 0:
                continue
            b = max(sqrt(4*force*r / (pi*overlap*c.effective_modulus_pa)),
                    force / (2*overlap*c.pressure_cap_pa))
            if b >= r:
                # A vanishing axial interval cannot expose more than a half-arc.
                # The pressure cap is only a footprint estimate near uncertain edge contact.
                b = r*(1-1e-8)
            half = asin(b/r)
            proj[j] = 2*b*overlap
            area[j] = 2*r*half*overlap
            p[j] = force / proj[j]
            if c.contact_enabled:
                h[j] = min(c.h_max_w_m2k, c.h_ref_w_m2k*(p[j]/c.pressure_ref_pa)**c.pressure_exponent)
            # Exact angular intersections; even sub-sector bands keep their
            # physical areas and can straddle sector zero without duplication.
            offset = (self.angles - angle + pi) % tau - pi
            arc = np.maximum(0.0, np.minimum(half, offset + self.da/2)
                             - np.maximum(-half, offset - self.da/2))
            bands[j] = area[j] * (arc / arc.sum())
        return bands, area, proj, h, p

    def step(self, dt_s: float, left_n: float, right_n: float,
             angles_rad: Pair = (pi, 0.0), *, overlap_m: Pair | None = None) -> CylinderState:
        """Advance by dt_s, given interval-mean compressive loads and angles.

        Angles are in billet coordinates. Zero or tensile force uncovers that
        side. contact_enabled=False instead insulates a still-covered patch.
        overlap_m optionally reduces each jaw footprint during axial motion.
        """
        if (len(angles_rad) != 2 or dt_s <= 0 or
                not all(isfinite(x) for x in (dt_s, left_n, right_n, *angles_rad))):
            raise ValueError("expected positive dt, two finite forces and two finite angles")
        c, s, dt = self.cfg, self.state, dt_s
        overlaps = np.asarray((c.overlap_m,c.overlap_m) if overlap_m is None else overlap_m, dtype=float)
        if overlaps.shape != (2,) or not np.isfinite(overlaps).all() or (overlaps < 0).any() or (overlaps > c.overlap_m+1e-12).any():
            raise ValueError("overlap_m must be a pair between zero and nominal pad overlap")
        forces = np.maximum(0.0, [left_n, right_n])
        bands, area, proj, h, p = self._contacts(forces, angles_rad, overlaps)
        free = self.side_area - bands.sum(axis=0)
        if free.min() < -1e-14:
            raise ValueError("contact bands over-cover the cylinder")
        t = self._diffuse(s.profile_c, dt)
        j = np.asarray(s.jaw_c)
        # Two exposed axial ends plus the uncovered cylindrical wall.
        ha = self._air_h(t, c.emissivity)
        ambient_g = 2*self.end_area*ha
        side_g = free * ha[-1] / (1 + self.half_r*ha[-1])
        ambient_g[-1] += side_g
        jaw_g = c.jaw_air_area_m2 * self._air_h(j, c.jaw_emissivity)
        # Half-cell series resistance applies only to the corresponding band.
        g = bands * (h/(1+self.half_r*h))[:, None]

        # Local backward Euler in increments. Eliminate surface cells first:
        # only a 2x2 coupled solve for the two jaw temperatures remains.
        den = self.cap/dt + ambient_g
        den[-1] += g.sum(axis=0)
        drive = ambient_g * (c.ambient_c - t)
        contact = g * (j[:, None] - t[-1])
        drive[-1] += contact.sum(axis=0)
        delta = drive / den
        rhs = jaw_g*(c.ambient_c - j) - contact.sum(axis=1) + g @ delta[-1]
        matrix = np.diag(c.jaw_capacity_j_k/dt + jaw_g + g.sum(axis=1)) - (g/den[-1]) @ g.T
        dj = np.linalg.solve(matrix, rhs)
        delta[-1] += (g.T @ dj) / den[-1]
        t += delta
        jaws = j + dj
        flows = g * (t[-1] - jaws[:, None])
        heat = flows.sum(axis=1)
        jaw_air_w = jaw_g * (jaws - c.ambient_c)
        air_w = float(np.sum(ambient_g*(t - c.ambient_c)) + jaw_air_w.sum())
        air_j = s.ambient_energy_j + dt*air_w

        wall_flux = side_g*(t[-1] - c.ambient_c) + flows.sum(axis=0)
        wall = t[-1] - self.half_r*wall_flux/self.side_area
        local = np.interp(angles_rad, self.angles, wall, period=tau)
        for idx in range(2):
            if area[idx] > 0:
                local[idx] = (bands[idx] @ t[-1] - self.half_r*heat[idx])/area[idx]
        r = np.divide(1.0, area*h, out=np.full(2, inf), where=(area*h > 0))
        billet_change = float(np.sum(self.cap*(t - c.initial_c)))
        mean = c.initial_c + billet_change/(c.mass_kg*c.cp_j_kgk)
        scale = 1.0 + c.alpha_per_k*(mean-c.initial_c)
        balance = billet_change + c.jaw_capacity_j_k*float(np.sum(jaws - c.jaw_start_c)) + air_j
        t.flags.writeable = wall.flags.writeable = False
        self.state = CylinderState(
            time_s=s.time_s+dt, mean_c=mean, center_c=float(t[0].mean()),
            surface_c=_pair(local), jaw_c=_pair(jaws), diameter_m=c.diameter_m*scale,
            shrink_mm=1000*c.diameter_m*(1-scale), scale=scale,
            pressure_pa=_pair(p), area_m2=_pair(area), projected_area_m2=_pair(proj),
            arc_width_m=_pair(np.divide(area, overlaps, out=np.zeros(2), where=overlaps>0)),
            asperity_area_estimate_m2=_pair(np.minimum(area, forces/c.asperity_hardness_pa)),
            conductance_w_m2k=_pair(h), resistance_k_w=_pair(r), heat_w=_pair(heat),
            contact_energy_j=_pair(s.contact_energy_j + dt*heat),
            ambient_energy_j=air_j, jaw_ambient_energy_j=_pair(s.jaw_ambient_energy_j + dt*jaw_air_w),
            energy_error_j=balance, profile_c=t, surface_profile_c=wall,
        )
        return self.state

