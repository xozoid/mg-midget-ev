"""Calculations for the direct-drive comparison."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from drivetrain.helpers.utils import mph_to_mps

if TYPE_CHECKING:
    from drivetrain.helpers.vehicle import Vehicle


def voltage_compatible(vehicle: Vehicle) -> bool:
    """Check the entire cell voltage range against controller limits.

    Returns:
        Whether the entire voltage range is supported.

    """
    pack, motor = vehicle.battery, vehicle.motor
    return (
        pack.min_voltage_v is not None
        and pack.max_voltage_v is not None
        and pack.min_voltage_v >= motor.min_voltage_v
        and pack.max_voltage_v <= motor.max_voltage_v
    )


def peak_torque_nm(vehicle: Vehicle, rpm: float) -> float:
    """Limit peak torque using loaded voltage and available DC power.

    Returns:
        Available torque in newton-metres.

    """
    if rpm < 0 or rpm > vehicle.motor.max_rpm:
        return 0.0
    pack = vehicle.battery
    minimum_voltage = max(pack.min_voltage_v or 0, vehicle.motor.min_voltage_v)
    if pack.nominal_voltage_v < minimum_voltage:
        return 0.0
    torque = vehicle.motor.available_torque_nm(rpm, pack.nominal_voltage_v)
    omega = rpm * math.tau / 60
    if omega == 0:
        return torque
    current = min(pack.peak_pack_current_a, vehicle.motor.peak_pack_current_a)
    if pack.resistance_ohm > 0:
        current = min(
            current,
            max(0.0, (pack.nominal_voltage_v - minimum_voltage) / pack.resistance_ohm),
            pack.nominal_voltage_v / (2 * pack.resistance_ohm),
        )
    # The efficiency curve starts at zero at standstill. Use its first
    # positive sample below that sample as a low-speed approximation.
    sample_rpms = sorted(
        {point for curve in vehicle.motor.peak_curves for point in curve.rpm},
    )

    def limits(current_a: float) -> tuple[float, float]:
        voltage = pack.terminal_voltage_v(current_a)
        first_efficiency = next(
            vehicle.motor.efficiency_at_rpm(point, voltage)
            for point in sample_rpms
            if vehicle.motor.efficiency_at_rpm(point, voltage) > 0
        )
        efficiency = max(
            vehicle.motor.efficiency_at_rpm(rpm, voltage), first_efficiency,
        )
        curve_torque = vehicle.motor.available_torque_nm(rpm, voltage)
        power = max(0.0, voltage * current_a - vehicle.accessory_power_kw * 1000)
        return curve_torque, power * efficiency / omega

    curve_torque, power_torque = limits(current)
    if power_torque <= curve_torque:
        return power_torque
    low, high = 0.0, current
    for _ in range(40):
        midpoint = (low + high) / 2
        curve_torque, power_torque = limits(midpoint)
        if power_torque < curve_torque:
            low = midpoint
        else:
            high = midpoint
    return min(limits(high))


def zero_to_sixty_s(vehicle: Vehicle) -> float:
    """Integrate acceleration in 1 mph bands with traction and current limits.

    Returns:
        Elapsed seconds, or infinity if the target cannot be reached.

    """
    elapsed = 0.0
    for speed in range(60):
        midpoint = speed + 0.5
        rpm = vehicle.motor_rpm(midpoint, 1)
        force = (
            peak_torque_nm(vehicle, rpm)
            * vehicle.final_drive_ratio
            * vehicle.driveline_efficiency
            / vehicle.wheel_radius_m
        )
        force = min(force, vehicle.traction_limited_force_n())
        net = force - vehicle.road_load_forces(midpoint, 0)["total_n"]
        if net <= 0:
            return math.inf
        elapsed += mph_to_mps(1) * vehicle.total_mass_kg / net
    return elapsed
