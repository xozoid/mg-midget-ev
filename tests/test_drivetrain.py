"""Checks for the direct-drive comparison."""

# ruff: file-ignore[pytest-unittest-assertion, pytest-unittest-raises-assertion]
from __future__ import annotations

import math
import unittest
from dataclasses import replace

from drivetrain.candidates import CANDIDATES
from drivetrain.helpers.simulation import (
    peak_torque_nm,
    voltage_compatible,
    zero_to_sixty_s,
)
from drivetrain.helpers.motor import HYPER9_120V, HYPER9_144V
from drivetrain.helpers.battery import BatteryPack, CALB_314


class TestDrivetrain(unittest.TestCase):
    """Check pack voltages and performance limits."""

    def test_pack_energy_uses_cell_rating(self) -> None:
        """Pack energy comes from the cell rating, not voltage times capacity."""
        cell = replace(CALB_314, rated_energy_wh=900.0)
        pack = BatteryPack(cell, 10, parallel_strings=2)
        self.assertAlmostEqual(pack.nominal_energy_kwh, 18.0)
        self.assertEqual(CALB_314.rated_energy_wh, 1004.8)

    def test_battery_sag_and_power(self) -> None:
        """Resistance scales with the pack and power solves in both directions."""
        pack = BatteryPack(CALB_314, 38)
        self.assertAlmostEqual(pack.resistance_ohm, 0.00874)
        self.assertAlmostEqual(pack.terminal_voltage_v(100), 120.726)
        for current in (100.0, -100.0):
            power = pack.terminal_voltage_v(current) * current
            self.assertAlmostEqual(pack.current_for_power_a(power), current)
        self.assertAlmostEqual(BatteryPack(CALB_314, 38, 2).resistance_ohm, 0.00437)
        ideal = BatteryPack(replace(CALB_314, resistance_ohm=0), 38)
        self.assertAlmostEqual(ideal.current_for_power_a(12160), 100)
        with self.assertRaises(ValueError):
            pack.current_for_power_a(1_000_000)

    def test_cruise_accounts_for_resistive_losses(self) -> None:
        """Terminal sag increases current and decreases full-rated-energy range."""
        vehicle = CANDIDATES[0]
        ideal_cell = replace(CALB_314, resistance_ohm=0)
        ideal = replace(
            vehicle,
            battery_front=replace(vehicle.battery_front, cell=ideal_cell),
            battery_rear=replace(vehicle.battery_rear, cell=ideal_cell),
        )
        loaded, lossless = vehicle.cruise_case(60, 0), ideal.cruise_case(60, 0)
        self.assertLess(
            loaded.pack_terminal_voltage_v, vehicle.battery.nominal_voltage_v,
        )
        self.assertGreater(loaded.pack_current_a, lossless.pack_current_a)
        self.assertLess(loaded.range_miles, lossless.range_miles)
        self.assertLess(peak_torque_nm(vehicle, 6000), peak_torque_nm(ideal, 6000))

    def test_voltage_envelopes(self) -> None:
        """A full 38s pack exceeds the standard controller's maximum."""
        vehicles = CANDIDATES
        self.assertEqual([voltage_compatible(v) for v in vehicles], [False, True, True])
        for vehicle, minimum, nominal, maximum in zip(
            vehicles,
            (95, 87.5, 97.5),
            (121.6, 112.0, 124.8),
            (138.7, 127.75, 142.35),
            strict=True,
        ):
            self.assertAlmostEqual(vehicle.battery.min_voltage_v, minimum)
            self.assertAlmostEqual(vehicle.battery.nominal_voltage_v, nominal)
            self.assertAlmostEqual(vehicle.battery.max_voltage_v, maximum)

    def test_peak_power_and_acceleration(self) -> None:
        """High speed torque fits available DC power and respects redline."""
        vehicle = CANDIDATES[0]
        rpm = 6000
        power = peak_torque_nm(vehicle, rpm) * rpm * math.tau / 60
        self.assertLessEqual(
            power,
            vehicle.battery.nominal_voltage_v * vehicle.motor.peak_pack_current_a,
        )
        self.assertEqual(peak_torque_nm(vehicle, vehicle.motor.max_rpm + 1), 0)
        self.assertTrue(math.isfinite(zero_to_sixty_s(vehicle)))

    def test_motor_curve_interpolation(self) -> None:
        """Interpolate both axes and retain the source's tabulated fields."""
        motor = HYPER9_144V
        self.assertAlmostEqual(motor.available_torque_nm(3600, 120), 193.6)
        self.assertAlmostEqual(motor.available_torque_nm(3600, 132), 206.55)
        self.assertAlmostEqual(motor.available_torque_nm(3000, 120), 207.0)
        self.assertAlmostEqual(motor.available_torque_nm(3600, 90), 193.6)
        self.assertAlmostEqual(motor.available_torque_nm(3600, 180), 220.2)
        data = motor.curve_data_at_rpm(3600, 120)
        self.assertEqual(
            data,
            {
                "torque_nm": 193.6,
                "efficiency_pct": 93.8,
                "vrms": 80.6,
                "power_kw": 73.0,
            },
        )
        self.assertAlmostEqual(HYPER9_120V.available_torque_nm(4800, 108), 183.6)
        self.assertAlmostEqual(motor.continuous_torque_nm(5500, 120), 74.2)
        self.assertAlmostEqual(motor.continuous_torque_nm(5500, 156), 74.2)
        modified = replace(
            motor,
            peak_curves=(
                replace(motor.peak_curves[0], torque_nm=(100.0,) * 7),
                *motor.peak_curves[1:],
            ),
        )
        self.assertAlmostEqual(modified.available_torque_nm(3600, 120), 100.0)
        self.assertAlmostEqual(modified.available_torque_nm(3600, 132), 159.75)

    def test_vehicle_uses_pack_voltage(self) -> None:
        """Vehicle wheel force uses the pack's nominal voltage."""
        vehicle = CANDIDATES[1]
        rpm = 4800
        torque = vehicle.motor.available_torque_nm(
            rpm, vehicle.battery.nominal_voltage_v,
        )
        self.assertAlmostEqual(
            vehicle.wheel_torque_nm(1, rpm),
            torque * vehicle.final_drive_ratio * vehicle.driveline_efficiency,
        )

    def test_split_battery_and_axle_load(self) -> None:
        """Series voltage and axle loads use the specified box masses."""
        vehicle = CANDIDATES[0]
        self.assertEqual(
            (vehicle.front_battery_cell_count, vehicle.rear_battery_cell_count),
            (24, 14),
        )
        self.assertAlmostEqual(vehicle.battery.nominal_voltage_v, 121.6)
        self.assertAlmostEqual(vehicle.battery.total_pack_mass_kg, 246.28)
        self.assertAlmostEqual(vehicle.front_axle_mass_kg, 492.143)
        self.assertAlmostEqual(
            vehicle.front_axle_mass_kg + vehicle.rear_axle_mass_kg,
            vehicle.total_mass_kg,
        )
        with self.assertRaises(ValueError):
            replace(
                vehicle,
                battery_rear=replace(vehicle.battery_rear, parallel_strings=2),
            )

    def test_report_curb_and_loaded_distribution(self) -> None:
        """Curb axle loads exclude cargo; loaded axle loads include it."""
        vehicle = CANDIDATES[0]
        report = vehicle.report()
        self.assertTrue(all(isinstance(value, str) for value in report.values()))
        self.assertEqual(report["Curb distribution front / rear"], "49.2 / 50.8 %")
        self.assertEqual(report["Loaded distribution front / rear"], "46.7 / 53.3 %")
        self.assertEqual(report["Nominal energy"], "38.18 kWh")
        self.assertEqual(
            report["Range at 60 mph"],
            f"{vehicle.cruise_case(60, 0).range_miles:.1f} miles",
        )
