"""Background system sampler. powermetrics if passwordless sudo, else ioreg GPU utilization + pmset thermal/power."""
import os, re, subprocess, threading, time, json


def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ""


def power_source():
    return "battery" if "Battery Power" in _sh("pmset -g batt") else "ac"


def require_ac():
    """Stop a timing run that would start on battery: its results would not be comparable.
    Override with MOEDYN_ALLOW_BATTERY=1 (the power source is still recorded by Monitor)."""
    if power_source() == "battery" and os.environ.get("MOEDYN_ALLOW_BATTERY") != "1":
        raise SystemExit("On battery power. Plug in, or set MOEDYN_ALLOW_BATTERY=1 to measure anyway.")


def snapshot():
    therm = _sh("pmset -g therm")
    io = _sh("ioreg -r -d 1 -c IOAccelerator | grep -o '\"Device Utilization %\"=[0-9]*'")
    m = re.search(r"=(\d+)", io)
    batt = _sh("pmset -g batt")
    pct = re.search(r"(\d+)%", batt)
    return {"t": time.time(), "gpu_util_pct": int(m.group(1)) if m else None,
            "thermal_warning": "No thermal warning" not in therm and "warning" in therm.lower(),
            "cpu_speed_limit": (re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm) or [None, None])[1],
            "power": "battery" if "Battery Power" in batt else "ac",
            "battery_pct": int(pct.group(1)) if pct else None}


def has_powermetrics():
    return subprocess.run("sudo -n true", shell=True, capture_output=True).returncode == 0


class Monitor:
    def __init__(self, period=1.0):
        self.period, self.samples, self._stop = period, [], threading.Event()
        self.pm = has_powermetrics()

    def _loop(self):
        while not self._stop.is_set():
            self.samples.append(snapshot())
            self._stop.wait(self.period)

    def __enter__(self):
        self._th = threading.Thread(target=self._loop, daemon=True); self._th.start(); return self

    def __exit__(self, *a):
        self._stop.set(); self._th.join()

    def summary(self):
        u = [s["gpu_util_pct"] for s in self.samples if s["gpu_util_pct"] is not None]
        return {"n": len(self.samples), "powermetrics_available": self.pm,
                "gpu_util_median": sorted(u)[len(u) // 2] if u else None,
                "any_thermal_warning": any(s["thermal_warning"] for s in self.samples),
                "power": sorted({s["power"] for s in self.samples}),
                "battery_pct": [self.samples[0]["battery_pct"], self.samples[-1]["battery_pct"]] if self.samples else None}
