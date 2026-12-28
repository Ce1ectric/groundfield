"""An overhead line with one earth wire: the part of a fault current in the earth."""

from __future__ import annotations

import groundfield as gf

__all__ = ["earth_share"]


def earth_share(
    *, rho: float, radius: float, resistance: float, height: float, distance: float
) -> complex:
    """Reduction factor ``r`` of an earth wire at 50 Hz, solved with ``mom``.

    41 km of line. The earth wire is earthed every kilometre and the phase conductor
    hangs below it. 1 A enters the phase conductor at one end, passes to the earth wire
    at the other end and returns through the earth wire and the earth. The part in the
    earth in the middle of the line, far from both ends, is ``r``.

    Parameters
    ----------
    rho
        Resistivity of the soil in Ω·m.
    radius, resistance, height
        Earth wire: radius in m, resistance in Ω/m, height above the soil in m.
    distance
        Distance between the earth wire and the phase conductor in m.
    """
    spans, span = 41, 1000.0
    world = gf.create_world(soil=gf.HomogeneousSoil(rho=rho))
    for k in range(spans + 1):
        x = k * span
        gf.create_electrode(
            world, "ring", name=f"S{k}", center=(x, 60.0, 0.8), radius=20.0
        )
        gf.create_junction(world, name=f"J{k}", position=(x, 0.0, -height))
        gf.create_conductor(world, start=f"J{k}", end=f"S{k}")
    for k in range(spans):
        gf.create_conductor(
            world,
            start=f"J{k}",
            end=f"J{k + 1}",
            wire_radius=radius,
            cross_section=1e-4,
            resistivity=resistance * 1e-4,
            inductance_model="neumann",
        )
    for name, x in (("near", 0.0), ("far", spans * span)):
        gf.create_junction(world, name=name, position=(x, 0.0, distance - height))
    # The radius of the phase conductor has no effect on the share.
    gf.create_conductor(
        world,
        start="near",
        end="far",
        wire_radius=0.01,
        cross_section="from_radius",
        inductance_model="neumann",
        discretize_segment_length=span,
    )
    gf.create_conductor(world, start="far", end=f"S{spans}")
    gf.create_source(world, attached_to="near", return_to="S0", magnitude=1.0)
    engine = gf.create_engine(
        backend="mom",
        segment_length=5.0,
        frequencies=[50.0],
        earth_inductive_model="carson_series",
    )
    currents = world.solve(engine).electrode_currents
    return sum(currents[f"S{k}"][0] for k in range((spans + 1) // 2, spans + 1))
