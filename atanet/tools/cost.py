"""ATANET cost estimate, by assumption (the being is unfinished, so no being data is used).

    python -m atanet.tools.cost --rate 1000 --hours 1 --usd-per-mb 0.01 0.08 --line-usd 2

With the default (internet) version a body uses the owner's own internet, so the
data cost is zero and only the meeting servers cost anything. These numbers are
for a body that carries its own cellular link (design 4.9).
"""

from __future__ import annotations

import argparse

PULSE_BYTES = 100        # one keepalive or small pulse on the wire, all headers included
PULSE_EVERY_S = 25.0
DAYS = 30


def monthly_mb(rate_bytes_per_s: float, breath_hours_per_day: float) -> float:
    pulse = 86400 / PULSE_EVERY_S * PULSE_BYTES
    breath = rate_bytes_per_s * breath_hours_per_day * 3600
    return (pulse + breath) * DAYS / 1e6


def monthly_cost(mb: float, usd_per_mb: float, line_usd: float, krw_per_usd: float) -> tuple[float, float]:
    usd = mb * usd_per_mb + line_usd
    return usd, usd * krw_per_usd


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atanet.tools.cost", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rate", type=float, default=1000, help="body protocol bytes per second while breathing")
    ap.add_argument("--hours", type=float, nargs="+", default=[0, 1, 8, 24], help="breathing hours per day")
    ap.add_argument("--usd-per-mb", type=float, nargs=2, default=[0.01, 0.08], metavar=("LOW", "HIGH"))
    ap.add_argument("--line-usd", type=float, default=2.0, help="monthly line fee")
    ap.add_argument("--krw-per-usd", type=float, default=1400)
    a = ap.parse_args(argv)
    lo, hi = a.usd_per_mb
    print(f"rate {a.rate:.0f} B/s while breathing, pulses every {PULSE_EVERY_S:.0f} s")
    for h in a.hours:
        mb = monthly_mb(a.rate, h)
        (_, krw_lo), (_, krw_hi) = (monthly_cost(mb, lo, a.line_usd, a.krw_per_usd),
                                    monthly_cost(mb, hi, a.line_usd, a.krw_per_usd))
        print(f"{h:>4g} h/day: {mb:8.1f} MB/month  ~ {krw_lo:,.0f} - {krw_hi:,.0f} KRW (incl. line fee)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
