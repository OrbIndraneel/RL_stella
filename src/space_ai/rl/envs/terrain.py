"""Procedural rugged lunar terrain, craters, landmarks, and multi-site landing zones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CraterSpec:
    """3D crater specification (2D profile uses cx, radius, depth, rim_height)."""

    cx: float
    cz: float
    radius: float
    depth: float
    rim_height: float


@dataclass(frozen=True)
class LandingSite:
    """Named lunar landing zone with coordinates, pad width, and landmark metadata."""

    site_id: str
    name: str
    target_x: float
    pad_y: float
    pad_half_width: float
    landmark: str
    description: str


LUNAR_SITES: dict[str, LandingSite] = {
    "mare_alpha": LandingSite(
        site_id="mare_alpha",
        name="Mare Plain (Zone Alpha)",
        target_x=0.0,
        pad_y=0.0,
        pad_half_width=2.5,
        landmark="science_station",
        description="Rough basaltic regolith scattered with micro-craters, rocks, and a nearby science module.",
    ),
    "crater_beta": LandingSite(
        site_id="crater_beta",
        name="Crater Rim (Zone Beta)",
        target_x=12.0,
        pad_y=2.4,
        pad_half_width=2.5,
        landmark="boulder_outpost",
        description="Bumpy elevated rim terrain beside a deep impact crater and boulder hazards.",
    ),
    "valley_gamma": LandingSite(
        site_id="valley_gamma",
        name="Rille Valley (Zone Gamma)",
        target_x=-14.0,
        pad_y=0.8,
        pad_half_width=2.5,
        landmark="relay_tower",
        description="Uneven canyon floor flanked by steep rocky ridges and a comms relay tower.",
    ),
    "polar_delta": LandingSite(
        site_id="polar_delta",
        name="Polar Basin (Zone Delta)",
        target_x=-26.0,
        pad_y=1.6,
        pad_half_width=2.5,
        landmark="polar_drill",
        description="Rugged cratered polar basin requiring precise landing between rock humps.",
    ),
}

DEFAULT_CRATERS: tuple[CraterSpec, ...] = (
    CraterSpec(cx=-9.0, cz=5.5, radius=3.2, depth=1.6, rim_height=0.55),
    CraterSpec(cx=5.5, cz=-2.5, radius=3.4, depth=2.1, rim_height=0.75),
    CraterSpec(cx=19.5, cz=4.0, radius=3.8, depth=2.0, rim_height=0.65),
    CraterSpec(cx=-20.5, cz=-4.5, radius=2.6, depth=1.5, rim_height=0.65),
    CraterSpec(cx=26.5, cz=-5.0, radius=4.2, depth=2.2, rim_height=0.70),
    CraterSpec(cx=-32.5, cz=6.0, radius=3.5, depth=1.8, rim_height=0.60),
    # Smaller micro-craters bordering the landing zones for realistic ruggedness
    CraterSpec(cx=3.6, cz=2.2, radius=1.2, depth=0.45, rim_height=0.18),
    CraterSpec(cx=8.3, cz=-1.9, radius=1.3, depth=0.50, rim_height=0.20),
    CraterSpec(cx=-10.3, cz=2.1, radius=1.2, depth=0.45, rim_height=0.18),
    CraterSpec(cx=-22.2, cz=2.2, radius=1.2, depth=0.45, rim_height=0.18),
)


class LunarTerrain:
    """Deterministic rugged lunar surface heightfield with craters, ridges, and rocky zones."""

    def __init__(
        self,
        mode: str = "flat",
        sites: dict[str, LandingSite] | None = None,
        craters: tuple[CraterSpec, ...] = DEFAULT_CRATERS,
        world_half_width: float = 40.0,
    ) -> None:
        self.mode = str(mode).lower()
        self.sites = sites or dict(LUNAR_SITES)
        self.craters = craters
        self.world_half_width = float(world_half_width)

        if self.mode not in {"flat", "lunar"}:
            raise ValueError(f"Unknown terrain mode '{self.mode}'. Expected 'flat' or 'lunar'.")

    def get_site(self, site_id: str | None = None) -> LandingSite:
        """Return a configured landing site (defaults to `mare_alpha`)."""
        if self.mode == "flat":
            return LandingSite(
                site_id="flat_origin",
                name="Flat Pad",
                target_x=0.0,
                pad_y=0.0,
                pad_half_width=2.5,
                landmark="none",
                description="Idealized flat landing pad at origin.",
            )
        key = site_id or "mare_alpha"
        if key not in self.sites:
            raise KeyError(f"Unknown lunar site '{key}'. Available: {list(self.sites.keys())}")
        return self.sites[key]

    def sample_site(
        self, rng: np.random.Generator, allowed_sites: list[str] | None = None
    ) -> LandingSite:
        """Sample a landing site deterministically using `rng`."""
        if self.mode == "flat":
            return self.get_site()
        keys = [k for k in (allowed_sites or list(self.sites.keys())) if k in self.sites]
        if not keys:
            keys = list(self.sites.keys())
        chosen = str(rng.choice(keys))
        return self.sites[chosen]

    def _micro_roughness(self, x: float) -> float:
        """Natural uneven rocky regolith bumps present even inside landing zones."""
        return float(
            0.12 * np.sin(1.45 * x + 0.3)
            + 0.08 * np.cos(2.75 * x - 0.7)
            + 0.04 * np.sin(4.9 * x + 1.1)
        )

    def _raw_lunar_height(self, x: float) -> float:
        plateau = 2.4 * float(np.exp(-((x - 12.0) ** 2) / 38.0))
        polar_rise = 1.6 * float(np.exp(-((x + 26.0) ** 2) / 14.0))
        valley_rim_left = 3.4 * float(np.exp(-((x + 22.0) ** 2) / 18.0))
        valley_rim_right = 2.1 * float(np.exp(-((x + 8.5) ** 2) / 9.0))
        valley_floor = 0.8 * float(np.exp(-((x + 14.0) ** 2) / 16.0))
        undulation = 0.32 * float(np.sin(0.35 * x) + 0.18 * np.cos(0.78 * x))

        h = (
            plateau
            + polar_rise
            + valley_rim_left
            + valley_rim_right
            + valley_floor
            + undulation
            + self._micro_roughness(x)
        )

        for c in self.craters:
            dist = abs(x - c.cx)
            if dist < c.radius * 1.45:
                u = dist / c.radius
                bowl = -c.depth * (1.0 - u * u) if u < 1.0 else 0.0
                rim = c.rim_height * float(np.exp(-((u - 1.05) ** 2) / 0.055))
                h += bowl + rim
        return float(h)

    def height_at(self, x: float) -> float:
        """Return terrain height `y` at horizontal coordinate `x` (rugged even at landing zones)."""
        if self.mode == "flat":
            return 0.0

        raw = self._raw_lunar_height(x)
        blended = raw
        for site in self.sites.values():
            d = abs(x - site.target_x)
            zone_r = site.pad_half_width + 0.8
            blend_r = site.pad_half_width + 3.0
            # Keep natural uneven regolith bumps inside the target landing zone (not plain/flat!)
            rugged_zone_y = float(site.pad_y + 0.45 * self._micro_roughness(x))
            if d <= zone_r:
                return rugged_zone_y
            if d < blend_r:
                t = (d - zone_r) / (blend_r - zone_r)
                w = 3 * t * t - 2 * t * t * t
                blended = (1.0 - w) * rugged_zone_y + w * blended
        return float(blended)

    def slope_at(self, x: float, eps: float = 0.15) -> float:
        """Approximate terrain slope `dy/dx` at `x`."""
        if self.mode == "flat":
            return 0.0
        return (self.height_at(x + eps) - self.height_at(x - eps)) / (2.0 * eps)

    def profile(self, step: float = 0.25) -> dict[str, Any]:
        """Export sampled terrain profile, craters, and sites for 3D rendering."""
        xs = np.arange(-self.world_half_width, self.world_half_width + 1e-9, step)
        ys = [round(self.height_at(float(xv)), 4) for xv in xs]
        return {
            "mode": self.mode,
            "xs": [round(float(xv), 3) for xv in xs],
            "ys": ys,
            "craters": [
                {
                    "cx": c.cx,
                    "cz": c.cz,
                    "radius": c.radius,
                    "depth": c.depth,
                    "rim_height": c.rim_height,
                }
                for c in self.craters
            ],
            "sites": {
                k: {
                    "site_id": s.site_id,
                    "name": s.name,
                    "target_x": s.target_x,
                    "pad_y": s.pad_y,
                    "pad_half_width": s.pad_half_width,
                    "landmark": s.landmark,
                    "description": s.description,
                }
                for k, s in self.sites.items()
            },
        }
