"""Vehicle specification and simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar, TYPE_CHECKING

from drivetrain.helpers.battery import BatteryPack
from drivetrain.helpers.utils import (
    AIR_DENSITY,
    G,
    grade_force_n,
    INCH_TO_M,
    mph_to_mps,
    mps_to_mph,
)

if TYPE_CHECKING:
    from typing import Literal

    from drivetrain.helpers.motor import Motor


# ------------------------------------------------------------
# Exceptions
# ------------------------------------------------------------


class OperatingLimitError(ValueError):
    """Raised when a cruise operating point exceeds a component limit."""


# ------------------------------------------------------------
# Result types
# ------------------------------------------------------------


@dataclass
class CruiseResult:
    """Output of a single cruise operating-point calculation."""

    speed_mph: float
    grade_percent: float
    gear: int
    motor_rpm: float
    motor_efficiency: float
    mass_kg: float
    aero_n: float
    rolling_n: float
    grade_n: float
    total_force_n: float
    wheel_power_kw: float
    battery_power_kw: float
    pack_current_a: float
    pack_terminal_voltage_v: float
    discharge_c: float
    regen_c: float
    range_miles: float


@dataclass
class CruiseGearChoice:
    """Gear selected for a steady-state cruise operating point."""

    gear: int
    motor_rpm: float
    motor_efficiency: float
    available_force_n: float


@dataclass
class GradeabilityResult:
    """Output of a single gradeability calculation."""

    gear: int
    speed_mph: float
    rpm: float
    valid: bool
    max_grade_percent: float
    available_force_n: float


@dataclass
class AccelSegment:
    """One speed-band segment of a 0-60 acceleration estimate."""

    from_mph: float
    to_mph: float
    gear: int | None
    rpm_mid: float
    accel_mps2: float
    dt_s: float


@dataclass
class AccelResult:
    """Output of a 0-60 mph acceleration estimate."""

    zero_to_60_s: float
    segments: list[AccelSegment]


@dataclass
class BestForceResult:
    """Best available tractive force across all gears at a given speed."""

    force_n: float
    gear: int | None
    rpm: float


# ------------------------------------------------------------
# Vehicle
# ------------------------------------------------------------


@dataclass
class Vehicle:
    """Physical and drivetrain specification for the converted vehicle."""

    def report(self) -> dict[str, str]:
        """Calculate the metrics used to compare direct-drive candidates.

        Returns:
            Battery, axle load and performance estimates.

        """
        from drivetrain.helpers.simulation import (  # ruff: ignore[import-outside-top-level]
            voltage_compatible,
            zero_to_sixty_s,
        )

        pack = self.battery
        cruise = self.cruise_case(60, 0)
        curb_front = (
            self.front_axle_mass_kg
            - self.cargo_mass_kg * self.CARGO_FRONT_WEIGHT_FRACTION
        )
        min_voltage = (
            "unknown" if pack.min_voltage_v is None else f"{pack.min_voltage_v:.1f} V"
        )
        max_voltage = (
            "unknown" if pack.max_voltage_v is None else f"{pack.max_voltage_v:.1f} V"
        )
        return {
            "Pack nominal voltage": f"{pack.nominal_voltage_v:.1f} V",
            "Pack minimum voltage": min_voltage,
            "Pack maximum voltage": max_voltage,
            "Full voltage range compatible": "yes"
            if voltage_compatible(self)
            else "no",
            "Nominal energy": f"{pack.nominal_energy_kwh:.2f} kWh",
            "Cell cost": f"${pack.cell_cost_usd:,.0f}",
            "Pack mass": f"{pack.total_pack_mass_kg:.1f} kg",
            "Front / rear box mass": (
                f"{self.front_battery_box_mass_kg:.1f} / "
                f"{self.rear_battery_box_mass_kg:.1f} kg"
            ),
            "Curb mass": f"{self.curb_mass_kg:.1f} kg",
            "Curb distribution front / rear": (
                f"{curb_front / self.curb_mass_kg * 100:.1f} / "
                f"{(1 - curb_front / self.curb_mass_kg) * 100:.1f} %"
            ),
            "Loaded distribution front / rear": (
                f"{self.front_weight_fraction * 100:.1f} / "
                f"{(1 - self.front_weight_fraction) * 100:.1f} %"
            ),
            "Redline speed": (
                f"{self.speed_mph_at_motor_rpm(self.motor.max_rpm, 1):.1f} mph"
            ),
            "Range at 60 mph": f"{cruise.range_miles:.1f} miles",
            "Pack voltage at 60 mph": f"{cruise.pack_terminal_voltage_v:.1f} V",
            "Pack current at 60 mph": f"{cruise.pack_current_a:.1f} A",
            "0-60 mph": f"{zero_to_sixty_s(self):.2f} s",
        }

    battery_front: BatteryPack
    battery_rear: BatteryPack
    motor: Motor

    # Static weight-distribution measurements and installation geometry.
    GLIDER_FRONT_WEIGHT_FRACTION: ClassVar[float] = 0.438
    CARGO_FRONT_WEIGHT_FRACTION: ClassVar[float] = 0.362
    MOTOR_FRONT_WEIGHT_FRACTION: ClassVar[float] = 0.694
    MISC_EV_FRONT_WEIGHT_FRACTION: ClassVar[float] = 0.5
    FRONT_BATTERY_BOX_FRONT_WEIGHT_FRACTION: ClassVar[float] = 1.0
    REAR_BATTERY_BOX_FRONT_WEIGHT_FRACTION: ClassVar[float] = -12 / 72

    name: str = "MG Midget EV"

    # Glider = bare rolling car before motor/batteries/EV hardware
    # As measured
    glider_mass_kg: float = 498.0
    """Mass of the bare rolling chassis before any EV hardware."""

    cargo_mass_kg: float = 200.0
    """Mass of passengers, cargo, etc."""

    misc_ev_mass_kg: float = 45.0
    """Mass of miscellaneous EV hardware (controller, wiring, charger, etc.)."""

    cd: float = 0.48
    """Drag coefficient."""

    frontal_area_m2: float = 1.67
    """Frontal area in square metres."""

    rolling_resistance: float = 0.013
    """Coefficient of rolling resistance."""

    tire_diameter_in: float = 22.1
    """Loaded tire diameter in inches."""

    final_drive_ratio: float = 3.90
    """Final drive (differential) ratio."""

    transmission_efficiency: float = 0.97
    """Gearbox power transmission efficiency (0-1)."""

    differential_efficiency: float = 0.98
    """Differential power transmission efficiency (0-1)."""

    accessory_power_kw: float = 0.40
    """Continuous 12 V accessory load in kilowatts."""

    regen_recovery_efficiency: float = 0.70
    """Fraction of braking energy recovered through regeneration (0-1)."""

    traction_limit_g: float = 0.7
    """Maximum traction-limited acceleration in g."""

    gear_ratios: dict[Literal[1, 2, 3, 4], float] = field(
        default_factory=lambda: {
            1: 3.20,
            2: 2.00,
            3: 1.378,
            4: 1.00,
        },
    )
    """Gearbox ratio for each gear number."""

    # ----------------------------------------------------------
    # Basic kinematics and forces
    # ----------------------------------------------------------

    def __post_init__(self) -> None:
        """Require matching cells and parallel counts for series-connected boxes.

        Raises:
            ValueError: If the boxes have different cells or parallel counts.

        """
        front, rear = self.battery_front, self.battery_rear
        if front.cell != rear.cell or front.parallel_strings != rear.parallel_strings:
            msg = "Front and rear packs must have matching cells and parallel counts"
            raise ValueError(msg)

    @property
    def battery(self) -> BatteryPack:
        """Electrical equivalent of the two series-connected battery boxes."""
        front, rear = self.battery_front, self.battery_rear
        return BatteryPack(
            cell=front.cell,
            series_cells=front.series_cells + rear.series_cells,
            parallel_strings=front.parallel_strings,
            pack_overhead_mass_kg=(
                front.pack_overhead_mass_kg + rear.pack_overhead_mass_kg
            ),
        )

    @property
    def curb_mass_kg(self) -> float:
        """Curb vehicle mass including battery pack in kilograms."""
        return (
            self.glider_mass_kg
            + self.motor.mass_kg
            + self.misc_ev_mass_kg
            + self.battery.total_pack_mass_kg
        )

    @property
    def total_mass_kg(self) -> float:
        """Total vehicle mass including cargo."""
        return self.curb_mass_kg + self.cargo_mass_kg

    @property
    def front_axle_mass_without_battery_or_cargo_kg(self) -> float:
        """Front-axle load excluding the battery pack and cargo."""
        return (
            self.glider_mass_kg * self.GLIDER_FRONT_WEIGHT_FRACTION
            + self.motor.mass_kg * self.MOTOR_FRONT_WEIGHT_FRACTION
            + self.misc_ev_mass_kg * self.MISC_EV_FRONT_WEIGHT_FRACTION
        )

    @property
    def rear_battery_box_mass_kg(self) -> float:
        """Mass of the rear battery box."""
        return self.battery_rear.total_pack_mass_kg

    @property
    def front_battery_box_mass_kg(self) -> float:
        """Mass of the front battery box."""
        return self.battery_front.total_pack_mass_kg

    @property
    def front_battery_cell_count(self) -> int:
        """Number of front battery cells."""
        return self.battery_front.cell_count

    @property
    def rear_battery_cell_count(self) -> int:
        """Number of rear battery cells."""
        return self.battery_rear.cell_count

    @property
    def front_axle_mass_kg(self) -> float:
        """Total mass carried by the front axle with cargo."""
        return (
            self.front_axle_mass_without_battery_or_cargo_kg
            + self.cargo_mass_kg * self.CARGO_FRONT_WEIGHT_FRACTION
            + self.front_battery_box_mass_kg
            * self.FRONT_BATTERY_BOX_FRONT_WEIGHT_FRACTION
            + self.rear_battery_box_mass_kg
            * self.REAR_BATTERY_BOX_FRONT_WEIGHT_FRACTION
        )

    @property
    def rear_axle_mass_kg(self) -> float:
        """Total mass carried by the rear axle with cargo."""
        return self.total_mass_kg - self.front_axle_mass_kg

    @property
    def front_weight_fraction(self) -> float:
        """Fraction of total vehicle mass carried by the front axle with cargo."""
        return self.front_axle_mass_kg / self.total_mass_kg

    @property
    def wheel_radius_m(self) -> float:
        """Loaded wheel radius in metres."""
        return (self.tire_diameter_in * INCH_TO_M) / 2.0

    @property
    def wheel_circumference_m(self) -> float:
        """Loaded wheel circumference in metres."""
        return 2.0 * math.pi * self.wheel_radius_m

    @property
    def driveline_efficiency(self) -> float:
        """Combined transmission and differential efficiency (0-1)."""
        return self.transmission_efficiency * self.differential_efficiency

    def wheel_rpm_from_speed(self, speed_mph: float) -> float:
        """Wheel rotational speed for a given road speed.

        Args:
            speed_mph: Vehicle speed in miles per hour.

        Returns:
            Wheel speed in revolutions per minute.

        """
        return (mph_to_mps(speed_mph) / self.wheel_circumference_m) * 60.0

    def motor_rpm(self, speed_mph: float, gear: Literal[1, 2, 3, 4]) -> float:
        """Motor shaft speed for a given road speed and gear.

        Args:
            speed_mph: Vehicle speed in miles per hour.
            gear: Gear number (1-4).

        Returns:
            Motor speed in revolutions per minute.

        """
        return (
            self.wheel_rpm_from_speed(speed_mph)
            * self.gear_ratios[gear]
            * self.final_drive_ratio
        )

    def speed_mph_at_motor_rpm(self, rpm: float, gear: Literal[1, 2, 3, 4]) -> float:
        """Road speed corresponding to a given motor RPM and gear.

        Args:
            rpm: Motor speed in revolutions per minute.
            gear: Gear number (1-4).

        Returns:
            Vehicle speed in miles per hour.

        """
        wheel_rpm = rpm / (self.gear_ratios[gear] * self.final_drive_ratio)
        speed_mps = (wheel_rpm / 60.0) * self.wheel_circumference_m
        return mps_to_mph(speed_mps)

    def aero_force_n(self, speed_mps: float) -> float:
        """Aerodynamic drag force at a given speed.

        Args:
            speed_mps: Vehicle speed in metres per second.

        Returns:
            Aerodynamic drag force in Newtons.

        """
        return 0.5 * AIR_DENSITY * self.cd * self.frontal_area_m2 * speed_mps**2

    def rolling_force_n(self) -> float:
        """Return rolling resistance force at the current vehicle mass.

        Returns:
            Rolling resistance force in Newtons.

        """
        return self.total_mass_kg * G * self.rolling_resistance

    def road_load_forces(
        self,
        speed_mph: float,
        grade_percent: float,
    ) -> dict[str, float]:
        """All road-load force components at a given speed and grade.

        Args:
            speed_mph: Vehicle speed in miles per hour.
            grade_percent: Road grade as a percentage (positive = uphill).

        Returns:
            Dict with keys ``aero_n``, ``rolling_n``, ``grade_n``, ``total_n``
            in Newtons.

        """
        f_aero = self.aero_force_n(mph_to_mps(speed_mph))
        f_roll = self.rolling_force_n()
        f_grade = grade_force_n(self.total_mass_kg, grade_percent)
        return {
            "aero_n": f_aero,
            "rolling_n": f_roll,
            "grade_n": f_grade,
            "total_n": f_aero + f_roll + f_grade,
        }

    def wheel_torque_nm(self, gear: Literal[1, 2, 3, 4], rpm: float) -> float:
        """Torque delivered to the wheels through the driveline.

        Args:
            gear: Gear number (1-4).
            rpm: Motor speed in revolutions per minute.

        Returns:
            Wheel torque in Newton-metres.

        """
        return (
            self.motor.available_torque_nm(rpm, self.battery.nominal_voltage_v)
            * self.gear_ratios[gear]
            * self.final_drive_ratio
            * self.driveline_efficiency
        )

    def drive_force_n(self, gear: Literal[1, 2, 3, 4], rpm: float) -> float:
        """Tractive force at the contact patch.

        Args:
            gear: Gear number (1-4).
            rpm: Motor speed in revolutions per minute.

        Returns:
            Drive force in Newtons.

        """
        return self.wheel_torque_nm(gear, rpm) / self.wheel_radius_m

    def continuous_drive_force_n(
        self,
        gear: Literal[1, 2, 3, 4],
        rpm: float,
    ) -> float:
        """Continuous tractive force at the contact patch.

        Args:
            gear: Gear number (1-4).
            rpm: Motor speed in revolutions per minute.

        Returns:
            Continuous drive force in Newtons.

        """
        wheel_torque_nm = (
            self.motor.continuous_torque_nm(rpm, self.battery.nominal_voltage_v)
            * self.gear_ratios[gear]
            * self.final_drive_ratio
            * self.driveline_efficiency
        )
        return wheel_torque_nm / self.wheel_radius_m

    def traction_limited_force_n(self) -> float:
        """Maximum tractive force before wheel slip.

        Returns:
            Traction-limited drive force in Newtons.

        """
        return self.traction_limit_g * self.total_mass_kg * G

    # ----------------------------------------------------------
    # Simulation
    # ----------------------------------------------------------

    def best_continuous_cruise_gear(
        self,
        speed_mph: float,
        required_force_n: float,
    ) -> CruiseGearChoice:
        """Return the most efficient valid gear for a cruise operating point.

        Args:
            speed_mph: Vehicle speed in miles per hour.
            required_force_n: Wheel force needed at the contact patch in
                Newtons.

        Returns:
            The valid gear with the highest continuous motor efficiency at the
            corresponding motor RPM.

        Raises:
            OperatingLimitError: If no gear can operate at the speed and supply
                the required positive wheel force.

        """
        traction_limit_n = self.traction_limited_force_n()
        best_choice: CruiseGearChoice | None = None

        for gear in self.gear_ratios:
            motor_rpm = self.motor_rpm(speed_mph, gear)
            if motor_rpm > self.motor.max_rpm:
                continue

            available_force_n = min(
                self.continuous_drive_force_n(gear, motor_rpm),
                traction_limit_n,
            )
            if required_force_n > 0.0 and available_force_n < required_force_n:
                continue

            choice = CruiseGearChoice(
                gear=gear,
                motor_rpm=motor_rpm,
                motor_efficiency=self.motor.continuous_efficiency_at_rpm(
                    motor_rpm,
                    self.battery.nominal_voltage_v,
                ),
                available_force_n=available_force_n,
            )
            if (
                best_choice is None
                or choice.motor_efficiency > best_choice.motor_efficiency
            ):
                best_choice = choice

        if best_choice is None:
            msg = (
                f"No gear can sustain {required_force_n:.0f} N at "
                f"{speed_mph:.1f} mph continuously"
            )
            raise OperatingLimitError(msg)

        return best_choice

    def cruise_case(
        self,
        speed_mph: float,
        grade_percent: float,
        motor_efficiency: float | None = None,
    ) -> CruiseResult:
        """Steady-state cruise operating point.

        Computes wheel power, battery power, pack current, C-rates, and
        estimated range for the given speed and road grade. Negative wheel
        power (descending) is handled as regenerative braking.

        Args:
            speed_mph: Vehicle speed in miles per hour.
            grade_percent: Road grade as a percentage (positive = uphill).
            motor_efficiency: Motor efficiency override (0-1). Defaults to
                the continuous efficiency at the RPM of the most efficient
                valid gear.

        Returns:
            ``CruiseResult`` with all operating-point values.

        Raises:
            OperatingLimitError: If no gear can sustain the operating point,
                pack discharge current exceeds the pack continuous limit, motor
                peak current limit, or regen current exceeds the pack maximum
                charge current.

        """
        forces = self.road_load_forces(speed_mph, grade_percent)
        p_wheel_kw = forces["total_n"] * mph_to_mps(speed_mph) / 1000.0

        gear_choice = self.best_continuous_cruise_gear(
            speed_mph,
            forces["total_n"],
        )
        motor_efficiency_value = (
            motor_efficiency
            if motor_efficiency is not None
            else gear_choice.motor_efficiency
        )
        total_eff = self.driveline_efficiency * motor_efficiency_value

        if p_wheel_kw >= 0:
            p_batt_kw = (p_wheel_kw / max(total_eff, 1e-6)) + self.accessory_power_kw
        else:
            regen_kw = (
                (-p_wheel_kw) * self.regen_recovery_efficiency * motor_efficiency_value
            )
            p_batt_kw = self.accessory_power_kw - regen_kw

        try:
            pack_current_a = self.battery.current_for_power_a(p_batt_kw * 1000)
        except ValueError as exc:
            msg = "Cruise power exceeds the battery's resistive power limit"
            raise OperatingLimitError(msg) from exc
        terminal_voltage = self.battery.terminal_voltage_v(pack_current_a)
        min_voltage = max(self.battery.min_voltage_v or 0, self.motor.min_voltage_v)
        max_voltage = min(
            self.battery.max_voltage_v or float("inf"), self.motor.max_voltage_v,
        )
        if terminal_voltage < min_voltage or terminal_voltage > max_voltage:
            msg = (
                f"Loaded pack voltage {terminal_voltage:.1f} V "
                "exceeds operating limits"
            )
            raise OperatingLimitError(msg)
        discharge_c = max(pack_current_a, 0.0) / self.battery.capacity_ah
        regen_c = max(-pack_current_a, 0.0) / self.battery.capacity_ah

        chemical_power_kw = self.battery.nominal_voltage_v * pack_current_a / 1000
        if chemical_power_kw > 0:
            range_miles = (
                self.battery.nominal_energy_kwh / chemical_power_kw * speed_mph
            )
        else:
            range_miles = float("inf")

        if pack_current_a > self.battery.continuous_pack_current_a:
            msg = (
                f"Discharge current {pack_current_a:.0f} A exceeds pack "
                f"continuous limit {self.battery.continuous_pack_current_a:.0f} A"
            )
            raise OperatingLimitError(msg)
        if pack_current_a > self.motor.peak_pack_current_a:
            msg = (
                f"Requested current {pack_current_a:.0f} A exceeds motor "
                f"peak limit {self.motor.peak_pack_current_a:.0f} A"
            )
            raise OperatingLimitError(msg)
        if -pack_current_a > self.battery.max_regen_charge_current_a:
            msg = (
                f"Regen current {-pack_current_a:.0f} A exceeds pack max "
                f"charge current {self.battery.max_regen_charge_current_a:.0f} A"
            )
            raise OperatingLimitError(msg)

        return CruiseResult(
            speed_mph=speed_mph,
            grade_percent=grade_percent,
            gear=gear_choice.gear,
            motor_rpm=gear_choice.motor_rpm,
            motor_efficiency=motor_efficiency_value,
            mass_kg=self.total_mass_kg,
            aero_n=forces["aero_n"],
            rolling_n=forces["rolling_n"],
            grade_n=forces["grade_n"],
            total_force_n=forces["total_n"],
            wheel_power_kw=p_wheel_kw,
            battery_power_kw=p_batt_kw,
            pack_current_a=pack_current_a,
            pack_terminal_voltage_v=terminal_voltage,
            discharge_c=discharge_c,
            regen_c=regen_c,
            range_miles=range_miles,
        )

    def gradeability_at_speed(
        self,
        speed_mph: float,
        gear: Literal[1, 2, 3, 4],
    ) -> GradeabilityResult:
        """Maximum climbable grade at a given speed and gear.

        Args:
            speed_mph: Vehicle speed in miles per hour.
            gear: Gear number (1-4).

        Returns:
            ``GradeabilityResult`` with valid flag and max grade percentage.
            When ``valid`` is ``False`` the motor exceeds ``max_rpm`` and
            ``max_grade_percent`` is ``nan``.

        """
        rpm = self.motor_rpm(speed_mph, gear)

        if rpm > self.motor.max_rpm:
            return GradeabilityResult(
                gear=gear,
                speed_mph=speed_mph,
                rpm=rpm,
                valid=False,
                max_grade_percent=float("nan"),
                available_force_n=0.0,
            )

        force_motor = self.drive_force_n(gear, rpm)
        force_limit = min(force_motor, self.traction_limited_force_n())

        f_left = (
            force_limit
            - self.aero_force_n(mph_to_mps(speed_mph))
            - self.rolling_force_n()
        )
        max_grade_percent = (f_left / (self.total_mass_kg * G)) * 100.0

        return GradeabilityResult(
            gear=gear,
            speed_mph=speed_mph,
            rpm=rpm,
            valid=True,
            max_grade_percent=max_grade_percent,
            available_force_n=force_limit,
        )

    def best_force_at_speed(self, speed_mph: float) -> BestForceResult:
        """Best tractive force available across all gears at a given speed.

        Selects the gear that maximises drive force without exceeding
        ``motor.max_rpm`` or the traction limit.

        Args:
            speed_mph: Vehicle speed in miles per hour.

        Returns:
            ``BestForceResult`` with the maximum force, the gear that
            achieves it, and the corresponding motor RPM. ``gear`` is
            ``None`` if no gear is valid at this speed.

        """
        traction_limit = self.traction_limited_force_n()
        best_force = 0.0
        best_gear: int | None = None
        best_rpm = 0.0

        for gear in self.gear_ratios:
            rpm = self.motor_rpm(speed_mph, gear)
            if rpm > self.motor.max_rpm:
                continue
            f = min(self.drive_force_n(gear, rpm), traction_limit)
            if f > best_force:
                best_force = f
                best_gear = gear
                best_rpm = rpm

        return BestForceResult(force_n=best_force, gear=best_gear, rpm=best_rpm)

    def estimate_0_to_n(
        self,
        target_mph: float = 60.0,
        step_mph: float = 1.0,
    ) -> AccelResult:
        """Estimate 0-to-N mph time using a constant-force stepping method.

        Divides the speed range into bands of ``step_mph`` width, computes
        the best available drive force at the midpoint of each band, and
        integrates dt = dv / a over all bands.

        Args:
            target_mph: Target speed in miles per hour. Defaults to 60.
            step_mph: Speed increment per integration step in mph.
                Smaller values give more accurate results.

        Returns:
            ``AccelResult`` with total elapsed time and per-band segments.

        """
        v = 0.5
        total_time_s = 0.0
        segments: list[AccelSegment] = []

        while v < target_mph:
            v2 = min(v + step_mph, target_mph)
            vmid = 0.5 * (v + v2)

            best = self.best_force_at_speed(vmid)
            road = self.road_load_forces(vmid, 0.0)
            net_force = max(best.force_n - road["total_n"], 1.0)
            accel = net_force / self.total_mass_kg
            dt = mph_to_mps(v2 - v) / accel
            total_time_s += dt

            segments.append(
                AccelSegment(
                    from_mph=v,
                    to_mph=v2,
                    gear=best.gear,
                    rpm_mid=best.rpm,
                    accel_mps2=accel,
                    dt_s=dt,
                ),
            )
            v = v2

        return AccelResult(zero_to_60_s=total_time_s, segments=segments)
