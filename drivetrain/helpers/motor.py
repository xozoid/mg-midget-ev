"""Motor and controller."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from drivetrain.helpers.utils import LBFT_TO_NM
from drivetrain.helpers.motor_curves import (
    HV_CONTINUOUS_CURVES,
    HV_PEAK_CURVES,
    STANDARD_CONTINUOUS_CURVES,
    STANDARD_PEAK_CURVES,
)

if TYPE_CHECKING:
    from drivetrain.helpers.motor_curves import MotorCurve


def _interp(xs: list[float], ys: list[float], x: float) -> float:
    """Linear interpolation clamped to the curve endpoints.

    Args:
        xs: Monotonically increasing x breakpoints.
        ys: y values at each x breakpoint.
        x: Query x value.

    Returns:
        Interpolated y value, clamped at the curve endpoints.

    """
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x) - 1
    t = (x - xs[i]) / (xs[i + 1] - xs[i])
    return ys[i] + t * (ys[i + 1] - ys[i])


def _peak_power_from_curve(rpms: list[float], torques_nm: list[float]) -> float:
    """Return the peak mechanical power in kW from paired RPM/torque lists.

    Args:
        rpms: Motor speed breakpoints in revolutions per minute.
        torques_nm: Torque values in Newton-metres at each breakpoint.

    Returns:
        Peak power in kilowatts.

    """
    peak = 0.0
    for rpm, torque_nm in zip(rpms, torques_nm, strict=True):
        if rpm > 0:
            omega = rpm * 2.0 * math.pi / 60.0
            peak = max(peak, torque_nm * omega / 1000.0)
    return peak


@dataclass
class Motor:
    """Motor specifications."""

    name: str
    """Descriptive motor and controller name."""

    mass_kg: float
    """Motor and controller assembly mass in kilograms."""

    nominal_voltage_v: float
    """Nominal operating voltage in volts."""

    min_voltage_v: float
    """Minimum pack voltage in volts."""

    max_voltage_v: float
    """Maximum pack voltage in volts."""

    peak_pack_current_a: float
    """Peak pack current draw in amps."""

    max_rpm: float
    """Maximum motor speed in revolutions per minute."""

    today_price_usd: float
    """Current sourced price for the motor and controller kit in USD."""

    peak_curves: tuple[MotorCurve, ...]
    """Measured peak curves at their DC supply voltages."""

    continuous_curves: tuple[MotorCurve, ...]
    """Measured continuous curves at their DC supply voltages."""

    @staticmethod
    def _curve_value(
        curves: tuple[MotorCurve, ...],
        rpm: float,
        voltage_v: float,
        field: str,
    ) -> float:
        """Interpolate RPM first, then voltage; clamp outside measured bounds.

        Returns:
            Interpolated value.

        """
        voltages = [curve.voltage_v for curve in curves]
        values = [
            _interp(list(curve.rpm), list(getattr(curve, field)), rpm)
            for curve in curves
        ]
        return _interp(voltages, values, voltage_v)

    def curve_data_at_rpm(
        self,
        rpm: float,
        voltage_v: float,
        *,
        continuous: bool = False,
    ) -> dict[str, float]:
        """Interpolate all tabulated quantities, clamping outside measured ranges.

        Power is the tabulated mechanical output, not DC input power. A single
        continuous curve remains unchanged with voltage; no scaling is inferred.

        Returns:
            Interpolated torque, efficiency, RMS voltage and mechanical power.

        Raises:
            ValueError: If no tabulated curves are available.

        """
        curves = self.continuous_curves if continuous else self.peak_curves
        if not curves:
            msg = "No tabulated curve data available for this motor"
            raise ValueError(msg)
        return {
            field: self._curve_value(curves, rpm, voltage_v, field)
            for field in ("torque_nm", "efficiency_pct", "vrms", "power_kw")
        }

    @property
    def peak_torque_nm(self) -> float:
        """Peak torque in Newton-metres, taken as the maximum on the peak curve."""
        return max(
            self.available_torque_nm(rpm)
            for curve in self.peak_curves
            for rpm in curve.rpm
        )

    @property
    def peak_torque_lbft(self) -> float:
        """Peak torque in pound-feet."""
        return self.peak_torque_nm / LBFT_TO_NM

    @property
    def peak_power_kw(self) -> float:
        """Peak power in kilowatts, derived from the peak torque curve."""
        rpms = sorted({rpm for curve in self.peak_curves for rpm in curve.rpm})
        return _peak_power_from_curve(
            rpms, [self.available_torque_nm(rpm) for rpm in rpms],
        )

    @property
    def continuous_power_kw(self) -> float:
        """Continuous power in kilowatts, derived from the continuous torque curve."""
        rpms = sorted({rpm for curve in self.continuous_curves for rpm in curve.rpm})
        return _peak_power_from_curve(
            rpms, [self.continuous_torque_nm(rpm) for rpm in rpms],
        )

    @property
    def assumed_cruise_efficiency(self) -> float:
        """Best motor efficiency from the continuous curve as a fraction (0-1)."""
        return max(
            self.continuous_efficiency_at_rpm(rpm)
            for curve in self.continuous_curves
            for rpm in curve.rpm
        )

    def available_torque_nm(self, rpm: float, voltage_v: float | None = None) -> float:
        """Available peak torque at the given RPM, interpolated from the peak curve.

        Args:
            rpm: Motor speed in revolutions per minute.
            voltage_v: DC supply voltage; defaults to motor nominal voltage.

        Returns:
            Available torque in Newton-metres.

        """
        return self._curve_value(
            self.peak_curves,
            rpm,
            (self.nominal_voltage_v if voltage_v is None else voltage_v),
            "torque_nm",
        )

    def continuous_torque_nm(self, rpm: float, voltage_v: float | None = None) -> float:
        """Continuous torque at the given RPM, interpolated from the continuous curve.

        Args:
            rpm: Motor speed in revolutions per minute.
            voltage_v: DC supply voltage; defaults to motor nominal voltage.

        Returns:
            Continuous torque in Newton-metres.

        """
        return self._curve_value(
            self.continuous_curves,
            rpm,
            (self.nominal_voltage_v if voltage_v is None else voltage_v),
            "torque_nm",
        )

    def efficiency_at_rpm(self, rpm: float, voltage_v: float | None = None) -> float:
        """Motor efficiency at the given RPM, interpolated from the peak curve.

        Args:
            rpm: Motor speed in revolutions per minute.
            voltage_v: DC supply voltage; defaults to motor nominal voltage.

        Returns:
            Motor efficiency as a fraction (0-1).

        """
        return (
            self._curve_value(
                self.peak_curves,
                rpm,
                (self.nominal_voltage_v if voltage_v is None else voltage_v),
                "efficiency_pct",
            )
            / 100.0
        )

    def continuous_efficiency_at_rpm(
        self,
        rpm: float,
        voltage_v: float | None = None,
    ) -> float:
        """Motor efficiency at the given RPM, interpolated from the continuous curve.

        Args:
            rpm: Motor speed in revolutions per minute.
            voltage_v: DC supply voltage; defaults to motor nominal voltage.

        Returns:
            Motor efficiency as a fraction (0-1).

        """
        return (
            self._curve_value(
                self.continuous_curves,
                rpm,
                (self.nominal_voltage_v if voltage_v is None else voltage_v),
                "efficiency_pct",
            )
            / 100.0
        )


HYPER9_120V = Motor(
    name="NetGain HyPer 9",
    mass_kg=63.5,
    nominal_voltage_v=120.0,
    min_voltage_v=72.0,
    max_voltage_v=132.0,
    peak_pack_current_a=500.0,
    max_rpm=8000.0,
    today_price_usd=5400.0,
    peak_curves=STANDARD_PEAK_CURVES,
    continuous_curves=STANDARD_CONTINUOUS_CURVES,
)

HYPER9_144V = Motor(
    name="NetGain HyPer 9HV",
    mass_kg=63.5,
    nominal_voltage_v=144.0,
    min_voltage_v=90.0,
    max_voltage_v=180.0,
    peak_pack_current_a=500.0,
    max_rpm=8500.0,
    today_price_usd=5600.0,
    peak_curves=HV_PEAK_CURVES,
    continuous_curves=HV_CONTINUOUS_CURVES,
)

MOTORS: list[Motor] = [HYPER9_120V, HYPER9_144V]
