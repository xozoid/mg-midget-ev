# ruff: file-ignore[undocumented-public-module, undocumented-public-method, pytest-unittest-assertion, pytest-unittest-raises-assertion]
from __future__ import annotations

import unittest
import tempfile
import math
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path

from colorama import Fore, Style

from front_suspension.helpers.constraints import (
    DROOP_STEERING_ARM_X_MIN,
    RIDE_FREQUENCY,
    SHOCK,
)
from front_suspension.helpers.geometry import GeometryFixed, Solver
from front_suspension.helpers.sweeper import SuspensionSweep
from front_suspension.helpers.utils import Point


class TestSuspensionTargets(unittest.TestCase):
    """Check target evaluation using the suspension solver."""

    def test_ride_frequency_target_is_inclusive_and_soft(self) -> None:
        values = SuspensionSweep(GeometryFixed()).target_values
        for frequency, expected in (
            (RIDE_FREQUENCY[0], True),
            (RIDE_FREQUENCY[1], True),
            (RIDE_FREQUENCY[0] - 0.01, False),
            (RIDE_FREQUENCY[1] + 0.01, False),
        ):
            with self.subTest(frequency=frequency):
                sweep = SuspensionSweep(GeometryFixed())
                sweep.__dict__["target_values"] = replace(
                    values, ride_frequency_hz=frequency,
                )
                tests = sweep.target_tests
                self.assertEqual(tests.ride_frequency, expected)
                self.assertTrue(
                    replace(
                        tests, static_camber=True, static_toe=True, bump_camber=True,
                        droop_camber=True, droop_steering_arm=True, bump_steer=True,
                        wheel_center=True, shock_length=True,
                    ).hard_constraints_passed,
                )

    def test_ride_frequency_uses_rest_motion_ratio(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[-0.1, 0.0, 0.1])
        wheel_load = sweep.bump[1].wheel_load
        sweep.__dict__["motion_ratio"] = [0.3, 0.5, 0.7]
        expected = (sweep.geometry.spring_rate * 0.25 * 386.0886 / wheel_load) ** 0.5
        self.assertAlmostEqual(sweep.ride_frequency, expected / (2 * math.pi))

    def test_spring_force_rest_uses_nearest_sample(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[1.0, -0.1, -1.0])
        sweep.__dict__["spring_force"] = [100.0, 200.0, 300.0]

        self.assertEqual(sweep.spring_force_rest, 200.0)

    def test_spring_force_uses_shock_motion_and_preserves_sample_order(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[0.01, 0.0, -0.01])
        force = sweep.spring_force
        expected = -sweep.bump[1].wheel_load * 0.02 / (
            sweep.shock_length[0] - sweep.shock_length[2]
        )
        self.assertAlmostEqual(force[1], expected)
        forward = SuspensionSweep(GeometryFixed(), bump_range=[-0.01, 0.0, 0.01])
        for actual, expected_force in zip(
            force, reversed(forward.spring_force), strict=True,
        ):
            self.assertAlmostEqual(actual, expected_force)

    def test_spring_force_rejects_zero_shock_motion(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[-1.0, 1.0])
        sweep.__dict__["shock_length"] = [12.0, 12.0]
        with self.assertRaisesRegex(ValueError, "shock motion"):
            _ = sweep.spring_force

    def test_shock_length_limits_are_hard_and_inclusive(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[3.0, 2.5, 0.0, -2.0, -3.0])
        sweep.__dict__["shock_length"] = [30.0, SHOCK[0], 12.0, SHOCK[1], 1.0]
        values = sweep.target_values
        self.assertEqual(values.shock_length_min_in, SHOCK[0])
        self.assertEqual(values.shock_length_max_in, SHOCK[1])
        for low, high, expected in (
            (*SHOCK, True),
            (SHOCK[0] - 0.01, SHOCK[1], False),
            (SHOCK[0], SHOCK[1] + 0.01, False),
        ):
            with self.subTest(low=low, high=high):
                sample = SuspensionSweep(GeometryFixed())
                sample.__dict__["target_values"] = replace(
                    values, shock_length_min_in=low, shock_length_max_in=high,
                )
                tests = sample.target_tests
                self.assertEqual(tests.shock_length, expected)
                self.assertEqual(
                    replace(
                        tests, static_camber=True, static_toe=True, bump_camber=True,
                        droop_camber=True, droop_steering_arm=True, bump_steer=True,
                        wheel_center=True,
                    ).hard_constraints_passed,
                    expected,
                )

    def test_droop_steering_arm_limit_is_hard_and_inclusive(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[2.5, -3.0, -1.0])
        sweep.__dict__["steering_arm_x"] = [21.0, 18.0, 19.0]
        values = sweep.target_values
        self.assertAlmostEqual(values.droop_steering_arm_x_in, 18.5)

        for x, expected in ((DROOP_STEERING_ARM_X_MIN, True), (18.374, False)):
            with self.subTest(x=x):
                sample = SuspensionSweep(GeometryFixed())
                sample.__dict__["target_values"] = replace(
                    values, droop_steering_arm_x_in=x,
                )
                tests = sample.target_tests
                self.assertEqual(tests.droop_steering_arm, expected)
                self.assertEqual(
                    replace(
                        tests, static_camber=True, static_toe=True,
                        bump_camber=True, droop_camber=True, bump_steer=True,
                        wheel_center=True,
                        shock_length=True,
                    ).hard_constraints_passed,
                    expected,
                )

    def test_plot_includes_steering_arm_positions(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[-1.0, 0.0, 1.0])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sweep.png"
            sweep.plot(path)
            self.assertTrue(path.is_file())

        self.assertEqual(sweep.steering_arm_x, [s.steering_arm.x for s in sweep.bump])
        self.assertAlmostEqual(
            sweep.bump[0].world.steering_arm.x,
            sweep.steering_arm_x[0],
        )
        self.assertAlmostEqual(
            sweep.bump[0].world.steering_arm.z,
            sweep.bump[0].steering_arm.z - sweep.bump[0].wheel_contact.z,
        )

    def test_wheel_center_target_uses_wheel_center(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[-2.0, 0.0, 2.5])
        sweep.__dict__["wheel_center_x"] = [24.0, 25.0, 26.0]
        sweep.__dict__["lateral_scrub"] = [21.0, 22.0, 23.0]

        measured = sweep.target_values.wheel_center_x_in

        self.assertEqual(measured, 25.0)

    def test_report_prints_measured_targets_with_status_colors(self) -> None:
        sweep = SuspensionSweep(GeometryFixed())
        output = StringIO()

        with redirect_stdout(output):
            sweep.report()

        report = output.getvalue()
        self.assertIn(f"{Fore.RED}[FAIL]{Style.RESET_ALL} Static camber ", report)
        self.assertIn(f"{Fore.GREEN}[PASS]{Style.RESET_ALL} Bump steer", report)
        self.assertIn(f"{Fore.RED}[FAIL]{Style.RESET_ALL} Static toe", report)
        self.assertIn(f"{Fore.BLUE}0.125{Style.RESET_ALL} deg", report)
        self.assertIn(f"target <= {Fore.MAGENTA}0.200{Style.RESET_ALL} deg", report)

    def test_static_toe_is_measured_at_rest(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[-2.0, 0.0, 2.5])

        actual = sweep.target_values.static_toe_deg

        self.assertAlmostEqual(actual, Solver.at(sweep.geometry, 0).toe.deg)

    def test_static_toe_is_a_hard_constraint(self) -> None:
        sweep = SuspensionSweep(GeometryFixed())
        result = replace(
            sweep.target_tests,
            static_camber=True,
            bump_camber=True,
            droop_camber=True,
            droop_steering_arm=True,
            bump_steer=True,
            wheel_center=True,
            shock_length=True,
        )

        passed = result.hard_constraints_passed

        self.assertFalse(result.static_toe)
        self.assertFalse(passed)

    def test_static_toe_limits_are_inclusive(self) -> None:
        sweep = SuspensionSweep(GeometryFixed())
        values = sweep.target_values

        for toe_deg, expected in (
            (-0.13, True),
            (-0.03, True),
            (-0.131, False),
            (-0.029, False),
        ):
            with self.subTest(toe_deg=toe_deg):
                sample = SuspensionSweep(GeometryFixed())
                sample.__dict__["target_values"] = replace(
                    values,
                    static_toe_deg=toe_deg,
                )
                self.assertEqual(sample.target_tests.static_toe, expected)

    def test_target_tests_ignore_sample_order(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[-2.0, -1.0, 1.0, 2.5])
        reversed_sweep = replace(sweep, bump_range=list(reversed(sweep.bump_range)))

        result = reversed_sweep.target_tests

        self.assertEqual(result, sweep.target_tests)

    def test_target_tests_reject_incomplete_travel(self) -> None:
        sweep = SuspensionSweep(GeometryFixed(), bump_range=[-1.0, 0.0, 2.5])

        with self.assertRaisesRegex(ValueError, "cover"):
            _ = sweep.target_tests

    def test_roll_center_uses_contact_height(self) -> None:
        state = Solver.at(GeometryFixed(), 0)
        state = replace(
            state,
            lp=Point(1, 0, 1),
            lf=Point(2, 0, 2),
            up=Point(1, 0, 3),
            uf=Point(2, 0, 2),
            wheel_center=Point(3, 0, 1),
            _wheel_contact_z=0,
        )

        height_in = state.roll_center.z - state.wheel_contact.z

        self.assertAlmostEqual(height_in, 6.0)

    def test_roll_center_world_height_tracks_contact(self) -> None:
        state = Solver.at(GeometryFixed(), 1.0)

        world = state.world

        self.assertAlmostEqual(world.roll_center.z, state.roll_center.z - 1.0)

    def test_roll_center_migration_is_a_soft_constraint(self) -> None:
        sweep = SuspensionSweep(GeometryFixed())

        result = sweep.target_tests

        self.assertGreater(sweep.target_values.roll_center_pp_in, 2.0)
        self.assertFalse(result.roll_center)
        self.assertTrue(
            replace(
                result,
                static_camber=True,
                static_toe=True,
                bump_camber=True,
                droop_camber=True,
                droop_steering_arm=True,
                bump_steer=True,
                wheel_center=True,
                shock_length=True,
            ).hard_constraints_passed,
        )

    def test_parallel_arms_have_a_finite_roll_center(self) -> None:
        state = replace(
            Solver.at(GeometryFixed(), 0),
            lp=Point(1, 0, 1),
            lf=Point(2, 0, 2),
            up=Point(1, 0, 3),
            uf=Point(2, 0, 4),
            wheel_center=Point(3, 0, 1),
            _wheel_contact_z=0,
        )

        center = state.roll_center

        self.assertAlmostEqual(center.z, -3.0)
