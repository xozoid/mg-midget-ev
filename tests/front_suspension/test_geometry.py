# ruff: file-ignore[undocumented-public-module, undocumented-public-method, pytest-unittest-assertion, pytest-unittest-raises-assertion]
from __future__ import annotations

import unittest
from dataclasses import replace

import matplotlib.pyplot as plt

from front_suspension.helpers.geometry import GeometryFixed, Solver
from front_suspension.helpers.utils import Angle, Point


class TestShockGeometry(unittest.TestCase):
    """Check the shock mounts and derived measurements."""

    def test_arm_mount_rotates_with_lower_arm(self) -> None:
        geometry = replace(GeometryFixed(), caster=Angle(0), shock_lpx=3, shock_lpz=4)
        solver = Solver(geometry, _arm_lower_elevation=Angle.from_deg(90))

        mount = solver.shock_arm - geometry.lp
        self.assertAlmostEqual(mount.x, -4)
        self.assertAlmostEqual(mount.y, 0)
        self.assertAlmostEqual(mount.z, 3)
        self.assertEqual(solver.suspension_state.shock_arm, solver.shock_arm)
        self.assertAlmostEqual(
            solver.shock_length, solver.suspension_state.shock_length,
        )

    def test_length_and_angle_use_all_three_dimensions(self) -> None:
        state = replace(
            Solver.at(GeometryFixed(), 0),
            shock_arm=Point(0, 0, 0),
            shock_hard=Point(3, 4, 5),
        )

        self.assertAlmostEqual(state.shock_length, 50**0.5)
        self.assertAlmostEqual(state.shock_angle.deg, 45)
        self.assertAlmostEqual(state.world.shock_length, state.shock_length)
        self.assertAlmostEqual(state.world.shock_angle, state.shock_angle)

    def test_plot_draws_shock_between_mounts(self) -> None:
        state = Solver.at(GeometryFixed(), 0)
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)

        state.plot(ax, "XZ")

        shock = next(line for line in ax.lines if line.get_linestyle() == "-.")
        self.assertEqual(
            list(shock.get_xdata()), [state.shock_hard.x, state.shock_arm.x],
        )
        self.assertEqual(
            list(shock.get_ydata()), [state.shock_hard.z, state.shock_arm.z],
        )


class TestInstantCenter(unittest.TestCase):
    """Check the front-view instant center and its construction."""

    def test_instant_center_intersects_arm_lines(self) -> None:
        state = replace(
            Solver.at(GeometryFixed(), 0),
            lp=Point(1, 1, 1),
            lf=Point(2, 2, 2),
            up=Point(1, 1, 3),
            uf=Point(2, 2, 2),
        )

        center = state.instant_center

        self.assertAlmostEqual(center.x, 2)
        self.assertAlmostEqual(center.y, 2)
        self.assertAlmostEqual(center.z, 2)

    def test_parallel_arms_have_no_finite_instant_center(self) -> None:
        state = replace(
            Solver.at(GeometryFixed(), 0),
            lp=Point(1, 0, 1),
            lf=Point(2, 0, 2),
            up=Point(1, 0, 3),
            uf=Point(2, 0, 4),
        )

        with self.assertRaisesRegex(ValueError, "finite"):
            _ = state.instant_center

    def test_plot_can_hide_roll_center_construction(self) -> None:
        state = Solver.at(GeometryFixed(), 0)
        fig, (shown, hidden) = plt.subplots(1, 2)
        self.addCleanup(plt.close, fig)
        state.plot(shown, "XZ")

        state.plot(hidden, "XZ", roll_center_construction=False)

        self.assertEqual(len(shown.lines) - len(hidden.lines), 5)
