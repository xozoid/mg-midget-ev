"""Battery cell and pack."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class CellSpec:
    """A single battery cell."""

    chemistry: str
    """Cell chemistry string, e.g. 'LiFePO4'."""

    manufacturer: str
    """Cell manufacturer name."""

    model: str
    """Manufacturer model or part number."""

    nominal_voltage_v: float
    """Nominal cell voltage in volts."""

    capacity_ah: float
    """Rated cell capacity in amp-hours."""

    rated_energy_wh: float
    """Manufacturer-rated energy per cell in watt-hours."""

    resistance_ohm: float
    """Cell internal resistance in ohms."""

    mass_kg: float
    """Cell mass in kilograms."""

    continuous_c: float
    """Continuous discharge rate as a C-rate multiplier."""

    peak_c: float
    """Peak discharge rate as a C-rate multiplier."""

    max_charge_c: float
    """Maximum charge rate as a C-rate multiplier."""

    today_price_usd_per_cell: float
    """Current sourced or assumed price per cell in USD."""

    notes: str = ""
    """Free-text source or assumption notes."""

    min_voltage_v: float | None = None
    """Minimum cell voltage, when specified."""

    max_voltage_v: float | None = None
    """Maximum cell voltage, when specified."""


CALB_314 = CellSpec(
    chemistry="LiFePO4",
    manufacturer="CALB",
    model="L173F314A",
    nominal_voltage_v=3.2,
    min_voltage_v=2.5,
    max_voltage_v=3.65,
    capacity_ah=314.0,
    rated_energy_wh=1004.8,
    resistance_ohm=0.00023,
    mass_kg=5.56,
    continuous_c=1.0,
    peak_c=2.0,
    max_charge_c=0.5,
    today_price_usd_per_cell=79.0,
    notes="EVLithium",
)


@dataclass
class BatteryPack:
    """An arrangement of Cells."""

    cell: CellSpec
    """Cell specification used for every cell in this pack."""

    series_cells: int
    """Number of cells wired in series."""

    parallel_strings: int = 1
    """Number of parallel strings."""

    pack_overhead_mass_kg: float = 35.0
    """Additional mass for enclosures, busbars, and wiring in kilograms."""

    @property
    def min_voltage_v(self) -> float | None:
        """Minimum pack voltage, or None if the cell limit is unknown."""
        if self.cell.min_voltage_v is None:
            return None
        return self.cell.min_voltage_v * self.series_cells

    @property
    def max_voltage_v(self) -> float | None:
        """Maximum pack voltage, or None if the cell limit is unknown."""
        if self.cell.max_voltage_v is None:
            return None
        return self.cell.max_voltage_v * self.series_cells

    @property
    def nominal_voltage_v(self) -> float:
        """Nominal pack voltage in volts."""
        return self.cell.nominal_voltage_v * self.series_cells

    @property
    def resistance_ohm(self) -> float:
        """Cell resistance scaled for the series/parallel arrangement."""
        return self.cell.resistance_ohm * self.series_cells / self.parallel_strings

    def terminal_voltage_v(self, current_a: float) -> float:
        """Voltage under load; negative current represents charging.

        Returns:
            Terminal voltage in volts at nominal open-circuit voltage.

        """
        return self.nominal_voltage_v - current_a * self.resistance_ohm

    def current_for_power_a(self, power_w: float) -> float:
        """Find the low-current solution for terminal power, including regen.

        Returns:
            Pack current in amperes; charging current is negative.

        Raises:
            ValueError: If the requested discharge power exceeds the model limit.

        """
        voltage = self.nominal_voltage_v
        discriminant = voltage**2 - 4 * self.resistance_ohm * power_w
        if discriminant < 0:
            msg = "Requested power exceeds the battery's resistive power limit"
            raise ValueError(msg)
        return 2 * power_w / (voltage + math.sqrt(discriminant))

    @property
    def capacity_ah(self) -> float:
        """Pack capacity in amp-hours."""
        return self.cell.capacity_ah * self.parallel_strings

    @property
    def cell_count(self) -> int:
        """Total number of cells in the pack."""
        return self.series_cells * self.parallel_strings

    @property
    def nominal_energy_kwh(self) -> float:
        """Rated pack energy in kilowatt-hours."""
        return self.cell.rated_energy_wh * self.cell_count / 1000.0

    @property
    def cell_mass_kg(self) -> float:
        """Total mass of all cells in kilograms."""
        return self.cell_count * self.cell.mass_kg

    @property
    def total_pack_mass_kg(self) -> float:
        """Total pack mass including overhead in kilograms."""
        return self.cell_mass_kg + self.pack_overhead_mass_kg

    @property
    def continuous_pack_current_a(self) -> float:
        """Continuous discharge current in amps."""
        return self.capacity_ah * self.cell.continuous_c

    @property
    def peak_pack_current_a(self) -> float:
        """Peak discharge current in amps."""
        return self.capacity_ah * self.cell.peak_c

    @property
    def max_regen_charge_current_a(self) -> float:
        """Maximum regenerative charge current in amps."""
        return self.capacity_ah * self.cell.max_charge_c

    @property
    def cell_cost_usd(self) -> float:
        """Total cost of all cells in USD."""
        return self.cell_count * self.cell.today_price_usd_per_cell
