"""Compare direct-drive configurations using nominal pack voltage."""

from __future__ import annotations

from drivetrain.candidates import CANDIDATES


def compare() -> None:
    """Print pack and performance estimates for each configuration."""
    for vehicle in CANDIDATES:
        print(vehicle.name)
        report = vehicle.report()
        width = max(map(len, report), default=0)
        for key, value in report.items():
            print(f"  {key:<{width}} : {value}")
        print()
    print(
        """\
Estimates use nominal pack voltage and supplied torque curves.
Peak curves are interpolated by voltage and RPM.
Continuous curves are only available at one voltage per motor.
Torque is clamped beyond the final curve point until redline.
Outside measured voltage ranges values are clamped;
Resistance, open-circuit voltage and temperature are held constant.
Peak estimates assume mechanical output / efficiency for DC power, including at
low speed; standstill motor and controller losses are not modeled.
Range uses the full rated battery energy.
""",
    )


if __name__ == "__main__":
    compare()
