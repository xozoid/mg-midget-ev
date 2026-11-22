"""Known passing front-suspension geometry candidates."""

from __future__ import annotations

from front_suspension.helpers.geometry import GeometryFixed

CANDIDATES = [
    GeometryFixed(
        # Calculated from free placement in CAD
        # Bump steer = 0 input constraint
        # swivel angle = -0.08 input constraint
        # static camber = -0.75 input constraint
        # Outputs
        # static toe = 0.06 in
        # bump camber = -2.79
        # droop camber = -0.63
        # steering arm envelope @ droop = 18.390 > 18.375
        # wheel center x @ rest = 24.121 = stock + 0.421
        arm_tie_rod=8.471,
        arm_lower=11.415,
        arm_upper=7.311,
        up_x=13.914,
        up_z=7.998 + 7.587,
        shock_hard_x=15.847,
        shock_hard_z=19.200,
        shock_lpx=8.000,
        shock_lpz=-0.247,
        spring_rate=300,
    ),
]
