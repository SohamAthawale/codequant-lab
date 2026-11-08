"""Summaries of results/gpu.csv (written by the `monitor` service, UTC, 1 Hz) over a run's time window."""
from __future__ import annotations

from pathlib import Path

# nvidia-smi clocks_event_reasons bitmask
REASONS = {
    0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
    0x10: "sync_boost", 0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown", 0x100: "display_clock_setting",
}
THROTTLE_MASK = 0x4 | 0x8 | 0x20 | 0x40 | 0x80
THERMAL_MASK = 0x20 | 0x40


def decode_reasons(mask: int) -> list[str]:
    return [name for bit, name in REASONS.items() if mask & bit]


def _iso_to_smi(ts: str) -> str:
    # "2026-11-06T08:00:00Z" -> "2026/11/06 08:00:00" (lexicographically comparable with gpu.csv)
    return ts.rstrip("Z").replace("-", "/").replace("T", " ")


def _f(x: str) -> float | None:
    try:
        return float(x)
    except ValueError:
        return None


def summarize_window(path: Path | str, start_iso: str, end_iso: str) -> dict:
    path = Path(path)
    lo, hi = _iso_to_smi(start_iso), _iso_to_smi(end_iso)
    temps, powers, vrams, sms = [], [], [], []
    throttled = thermal = hot = 0
    seen: dict[str, int] = {}
    if path.exists():
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line[:4].isdigit():
                    continue  # header (re-emitted on monitor restart) or junk
                cols = [c.strip() for c in line.split(",")]
                if len(cols) < 13 or not (lo <= cols[0] <= hi):
                    continue
                t, pw, vr, sm = _f(cols[6]), _f(cols[7]), _f(cols[4]), _f(cols[9])
                if t is not None:
                    temps.append(t)
                    hot += t >= 90
                if pw is not None:
                    powers.append(pw)
                if vr is not None:
                    vrams.append(vr)
                if sm is not None:
                    sms.append(sm)
                try:
                    mask = int(cols[12], 16)
                except ValueError:
                    mask = 0
                throttled += bool(mask & THROTTLE_MASK)
                thermal += bool(mask & THERMAL_MASK)
                for name in decode_reasons(mask & ~0x1):
                    seen[name] = seen.get(name, 0) + 1
    n = len(temps)
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None  # noqa: E731
    return {
        "rows": n,
        "temp_max_c": max(temps) if temps else None,
        "temp_mean_c": mean(temps),
        "temp_ge_90_s": hot,
        "power_max_w": max(powers) if powers else None,
        "power_mean_w": mean(powers),
        "vram_max_mib": max(vrams) if vrams else None,
        "sm_clock_mean_mhz": mean(sms),
        "sm_clock_min_mhz": min(sms) if sms else None,
        "throttled_frac": throttled / n if n else 0.0,
        "thermal_frac": thermal / n if n else 0.0,
        "reasons_seen": seen,
    }
