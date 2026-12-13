"""Reduced-order dry contact + billet cooling, independent of MuJoCo.

Hot reference geometry: a rectangular billet and two aligned, centered, square
jaw patches normal to its width. Two parallel finite-volume columns represent
the material under the patches and the surrounding metal. They exchange heat
laterally at each depth; the lateral spreading distance is a closure parameter,
not a resolved 3-D field. The side walls of the surrounding column and the
uncovered end faces radiate and convect. Jaws are finite, insulated heat stores.

SI units except temperatures (deg C) and reported shrinkage (mm). Parameters
are illustrative steel-like constants, NOT measurements for a particular alloy
or interface. Fit h_ref, exponent, effective patch area, spreading distance and
jaw capacity to instrumented tests before quantitative use. No latent heat,
frictional heating, substrate conduction, plasticity or elastic restraint.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import expm1, fsum, inf, isfinite, sqrt

SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant, W/(m² K⁴)
Pair = tuple[float, float]


@dataclass(frozen=True)
class ThermalConfig:
    width_m: float = 0.040
    height_m: float = 0.040
    length_m: float = 0.100
    mass_kg: float = 1.248
    area_m2: float = 400e-6  # effective patch per jaw, not the whole billet face
    cells: int = 21          # per column
    initial_c: float = 1000.0
    ambient_c: float = 25.0
    jaw_initial_c: float | None = None  # None => ambient
    cp_j_kgk: float = 650.0
    k_w_mk: float = 30.0
    alpha_per_k: float = 14.0e-6
    spreading_length_m: float = 0.010
    jaw_capacity_j_k: float = 250.0  # each jaw, e.g. 0.5 kg × 500 J/(kg K)
    convection_w_m2k: float = 15.0
    emissivity: float = 0.75
    contact_enabled: bool = True
    h_ref_w_m2k: float = 5000.0
    pressure_ref_pa: float = 1.0e6
    pressure_exponent: float = 0.65
    h_max_w_m2k: float = 50000.0

    def __post_init__(self):
        if type(self.cells) is not int or self.cells < 2:
            raise ValueError("cells must be an integer >= 2")
        if type(self.contact_enabled) is not bool:
            raise ValueError("contact_enabled must be a boolean")
        for name, value in vars(self).items():
            if name == "jaw_initial_c" and value is None:
                continue
            if name == "contact_enabled":
                continue
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name.endswith("_c"):
                if value <= -273.15:
                    raise ValueError(f"{name} must exceed absolute zero")
            elif name in ("alpha_per_k", "convection_w_m2k", "emissivity", "h_ref_w_m2k"):
                if value < 0:
                    raise ValueError(f"{name} must be nonnegative")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.emissivity > 1.0:
            raise ValueError("emissivity must not exceed one")
        if sqrt(self.area_m2) >= min(self.height_m, self.length_m):
            raise ValueError("square contact patch must fit inside the billet face")
        coldest = min(self.ambient_c, self.initial_c, self.jaw_start_c)
        if self.alpha_per_k * (self.initial_c - coldest) >= 1:
            raise ValueError("linear thermal strain would allow a non-positive width")

    @property
    def jaw_start_c(self):
        return self.ambient_c if self.jaw_initial_c is None else self.jaw_initial_c


@dataclass(frozen=True)
class ThermalState:
    """All paired quantities are ordered (left, right); profiles run left to right.

    Surface temperatures are patch-side estimates, not the outermost cell
    centers. Resistance is *interface only* [K/W], infinity without transfer.
    heat_w is positive into each jaw. Energies are cumulative since t=0.
    profile_c is area-averaged; patch_shrink_mm is a free-strain diagnostic,
    not a second prediction of the mechanically constrained jaw opening.
    """

    time_s: float
    mean_c: float
    center_c: float
    surface_c: Pair
    jaw_c: Pair
    width_m: float
    scale: float
    shrink_mm: float
    patch_shrink_mm: float
    pressure_pa: Pair
    conductance_w_m2k: Pair
    resistance_k_w: Pair
    heat_w: Pair
    contact_energy_j: Pair
    ambient_energy_j: float
    energy_error_j: float
    profile_c: tuple[float, ...]
    patch_profile_c: tuple[float, ...]
    outer_profile_c: tuple[float, ...]


def _advance_column(old, capacity, axial_g, side_g, ambient, ends, dt):
    """Implicit 1-D finite volumes with two Robin ends. Solve for increments.

    ends = [(conductance W/K, bath °C), ...]. Pairwise interior fluxes cancel.
    A symmetric positive definite tridiagonal system needs no pivoting.
    """
    n = len(old)
    off = dt * axial_g
    diag, rhs = [], []
    for i, temp in enumerate(old):
        g = side_g[i]
        drive = g * (ambient - temp)
        if i == 0 or i == n - 1:
            ge, bath = ends[0 if i == 0 else 1]
            g += ge
            drive += ge * (bath - temp)
        if i > 0:
            g += axial_g
            drive += axial_g * (old[i - 1] - temp)
        if i < n - 1:
            g += axial_g
            drive += axial_g * (old[i + 1] - temp)
        d, b = capacity + dt * g, dt * drive
        if i:
            ratio = off / diag[-1]
            d -= ratio * off
            b += ratio * rhs[-1]
        diag.append(d)
        rhs.append(b)

    delta = 0.0
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        delta = (rhs[i] + off * delta) / diag[i]
        result[i] = old[i] + delta
    flux = tuple(g * (result[idx] - bath) for idx, (g, bath) in zip((0, -1), ends))
    side_w = fsum(g * (t - ambient) for g, t in zip(side_g, result))
    return result, flux, side_w


class ThermalModel:
    """step(dt_s, left_n, right_n) takes mean compressive normal loads per jaw.

    One step = exact lateral relaxation, then backward Euler in the width
    direction, implicitly coupled to the two lumped jaws. Radiation uses the
    previous temperature's secant coefficient with the new temperature drop.
    First order in time. Refine the thermal interval to check splitting error.
    Neither the thermal mesh nor mass changes with the small output strain.
    """

    def __init__(self, cfg: ThermalConfig | None = None):
        self.cfg = cfg if cfg is not None else ThermalConfig()
        c = self.cfg
        self.dx = c.width_m / c.cells
        face = c.height_m * c.length_m
        self.f = c.area_m2 / face
        self.areas = (c.area_m2, face - c.area_m2)
        self.axial = tuple(c.k_w_mk * a / self.dx for a in self.areas)
        cv = c.mass_kg * c.cp_j_kgk / c.cells
        self.cap = (cv * self.f, cv * (1.0 - self.f))
        # Conductive area = perimeter of the contact column times slice depth.
        lateral_g = c.k_w_mk * 4.0 * sqrt(c.area_m2) * self.dx / c.spreading_length_m
        self.mix_rate = lateral_g * (1.0 / self.cap[0] + 1.0 / self.cap[1])
        self.side_area = 2.0 * (c.height_m + c.length_m) * self.dx
        init = (c.initial_c,) * c.cells
        self.state = ThermalState(
            0.0, c.initial_c, c.initial_c, (c.initial_c,) * 2, (c.jaw_start_c,) * 2,
            c.width_m, 1.0, 0.0, 0.0, (0.0,) * 2, (0.0,) * 2, (inf,) * 2,
            (0.0,) * 2, (0.0,) * 2, 0.0, 0.0, init, init, init,
        )

    def _air_h(self, temp_c):
        c = self.cfg
        t, a = temp_c + 273.15, c.ambient_c + 273.15
        return c.convection_w_m2k + c.emissivity * SIGMA * (t + a) * (t*t + a*a)

    def _air_end(self, temp_c, lane):
        g = self.areas[lane] * self._air_h(temp_c)
        # Series combination of half-cell conduction and external film.
        return g / (1.0 + 0.5 * g / self.axial[lane]), self.cfg.ambient_c

    def step(self, dt_s: float, left_n: float, right_n: float) -> ThermalState:
        if not isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be positive and finite")
        if not isfinite(left_n) or not isfinite(right_n):
            raise ValueError("contact forces must be finite")
        c, prev = self.cfg, self.state

        # Exact temperature-difference decay, preserving the slice's mean.
        mix = -expm1(-self.mix_rate * dt_s)
        patch, outer = [], []
        for p, o in zip(prev.patch_profile_c, prev.outer_profile_c):
            exchange = (p - o) * mix
            patch.append(p - (1.0 - self.f) * exchange)
            outer.append(o + self.f * exchange)

        # The exponent is a tunable pressure law, not a calibrated CMY model.
        # A zero or tensile normal load opens the interface and restores air.
        # A mechanically touching patch shields the face from ambient even in
        # the contact_enabled=False (insulating interface) control experiment.
        pressure = tuple(max(0.0, f) / c.area_m2 for f in (left_n, right_n))
        h = tuple(
            min(c.h_max_w_m2k, c.h_ref_w_m2k * (p / c.pressure_ref_pa)**c.pressure_exponent)
            if c.contact_enabled and p > 0.0 else 0.0 for p in pressure
        )
        resistance = tuple(1.0 / (v * c.area_m2) if v else inf for v in h)
        r_half = 0.5 / self.axial[0]
        ends = []
        for j, idx in enumerate((0, -1)):
            if pressure[j] > 0:
                # Eliminate jaw_new = jaw_old + dt * heat / C_j analytically.
                g = 1.0 / (resistance[j] + r_half + dt_s / c.jaw_capacity_j_k)
                ends.append((g, prev.jaw_c[j]))
            else:
                ends.append(self._air_end(patch[idx], 0))
        patch, end_w, _ = _advance_column(
            patch, self.cap[0], self.axial[0], [0.0] * c.cells, c.ambient_c, ends, dt_s
        )
        outer, face_w, side_w = _advance_column(
            outer, self.cap[1], self.axial[1],
            [self.side_area * self._air_h(t) for t in outer], c.ambient_c,
            [self._air_end(outer[i], 1) for i in (0, -1)], dt_s,
        )
        heat = tuple(q if p > 0 else 0.0 for p, q in zip(pressure, end_w))
        surface = tuple(patch[i] - q * r_half for i, q in zip((0, -1), end_w))
        jaws = tuple(t + dt_s * q / c.jaw_capacity_j_k for t, q in zip(prev.jaw_c, heat))
        contact_j = tuple(e + dt_s*q for e, q in zip(prev.contact_energy_j, heat))
        air_w = fsum(face_w) + side_w + fsum(q for p, q in zip(pressure, end_w) if p == 0)
        air_j = prev.ambient_energy_j + dt_s * air_w

        profile = tuple(o + self.f * (p - o) for p, o in zip(patch, outer))
        mean = fsum(profile) / c.cells
        center = 0.5 * (patch[c.cells // 2] + patch[(c.cells - 1) // 2])
        scale = 1.0 + c.alpha_per_k * (mean - c.initial_c)
        patch_strain = c.alpha_per_k * (fsum(patch) / c.cells - c.initial_c)
        # Independent energy check against actual state, not integrated q alone.
        balance = (c.mass_kg * c.cp_j_kgk * (mean - c.initial_c)
                   + c.jaw_capacity_j_k * fsum(t - c.jaw_start_c for t in jaws) + air_j)
        self.state = ThermalState(
            time_s=prev.time_s + dt_s, mean_c=mean, center_c=center,
            surface_c=surface, jaw_c=jaws, width_m=c.width_m * scale,
            scale=scale, shrink_mm=1000.0 * c.width_m * (1.0 - scale),
            patch_shrink_mm=-1000.0 * c.width_m * patch_strain,
            pressure_pa=pressure, conductance_w_m2k=h, resistance_k_w=resistance,
            heat_w=heat, contact_energy_j=contact_j, ambient_energy_j=air_j,
            energy_error_j=balance, profile_c=profile, patch_profile_c=tuple(patch),
            outer_profile_c=tuple(outer),
        )
        return self.state
