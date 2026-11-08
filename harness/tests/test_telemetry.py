"""gpu.csv window summaries for run manifests (plan §2.2: log temp/power/VRAM/clocks; §12: throttling)."""
from harness.telemetry import decode_reasons, summarize_window

HDR = ("timestamp, pstate, utilization.gpu [%], utilization.memory [%], memory.used [MiB], memory.total [MiB], "
       "temperature.gpu, power.draw [W], power.limit [W], clocks.current.sm [MHz], clocks.current.memory [MHz], "
       "fan.speed [%], clocks_event_reasons.active\n")


def row(ts, temp, power, vram, sm, reasons="0x0000000000000000"):
    return f"{ts}, P2, 90, 50, {vram}, 16311, {temp}, {power}, 180.00, {sm}, 14001, 40, {reasons}\n"


def test_decode_reasons():
    assert decode_reasons(0x0) == []
    assert decode_reasons(0x1) == ["gpu_idle"]
    assert set(decode_reasons(0x24)) == {"sw_power_cap", "sw_thermal_slowdown"}


def test_window_summary(tmp_path):
    p = tmp_path / "gpu.csv"
    p.write_text(HDR
                 + row("2026/11/06 07:59:59.000", 40, 20.0, 1000, 300)       # before window
                 + row("2026/11/06 08:00:01.000", 60, 150.0, 9000, 2800)
                 + row("2026/11/06 08:00:02.000", 70, 170.0, 9500, 2700, "0x0000000000000004")
                 + HDR                                                       # monitor restart
                 + row("2026/11/06 08:00:03.000", 91, 175.0, 9600, 2500, "0x0000000000000020")
                 + row("2026/11/06 08:10:00.000", 50, 30.0, 2000, 500))      # after window
    s = summarize_window(p, "2026-11-06T08:00:00Z", "2026-11-06T08:05:00Z")
    assert s["rows"] == 3
    assert s["temp_max_c"] == 91 and s["vram_max_mib"] == 9600
    assert s["power_mean_w"] == 165.0
    assert s["throttled_frac"] == 2 / 3
    assert s["thermal_frac"] == 1 / 3
    assert s["reasons_seen"] == {"sw_power_cap": 1, "sw_thermal_slowdown": 1}
    assert s["temp_ge_90_s"] == 1


def test_missing_file_is_empty(tmp_path):
    assert summarize_window(tmp_path / "nope.csv", "2026-11-06T08:00:00Z", "2026-11-06T08:05:00Z")["rows"] == 0
