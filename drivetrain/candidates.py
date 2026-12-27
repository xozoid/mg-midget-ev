"""Direct-drive candidates with explicit front and rear battery boxes."""

from __future__ import annotations

from drivetrain.helpers.battery import BatteryPack, CALB_314
from drivetrain.helpers.motor import HYPER9_120V, HYPER9_144V
from drivetrain.helpers.vehicle import Vehicle

# Cell allocations approximate the previous 50% curb front-axle target.
# The 35 kg pack overhead is split equally between the two boxes.
CANDIDATES = [
    Vehicle(
        name="Hyper 9 + 38s1p",
        battery_front=BatteryPack(CALB_314, 24, pack_overhead_mass_kg=17.5),
        battery_rear=BatteryPack(CALB_314, 14, pack_overhead_mass_kg=17.5),
        motor=HYPER9_120V,
        gear_ratios={1: 1.0},
        transmission_efficiency=0.99,
    ),
    Vehicle(
        name="Hyper 9 + 35s1p",
        battery_front=BatteryPack(CALB_314, 25, pack_overhead_mass_kg=17.5),
        battery_rear=BatteryPack(CALB_314, 10, pack_overhead_mass_kg=17.5),
        motor=HYPER9_120V,
        gear_ratios={1: 1.0},
        transmission_efficiency=0.99,
    ),
    Vehicle(
        name="Hyper 9HV + 39s1p",
        battery_front=BatteryPack(CALB_314, 25, pack_overhead_mass_kg=17.5),
        battery_rear=BatteryPack(CALB_314, 14, pack_overhead_mass_kg=17.5),
        motor=HYPER9_144V,
        gear_ratios={1: 1.0},
        transmission_efficiency=0.99,
    ),
]
