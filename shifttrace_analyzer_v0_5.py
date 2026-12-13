"""ShiftTrace Analyzer: offline shift detection for ShiftTrace CSV recordings.

Install:  pip install numpy pandas scipy matplotlib
Run:      python shifttrace_analyzer.py
"""
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

VERSION = "0.5"
MPS_TO_MPH = 2.236936
G = 9.80665  # m/s² per G

# key: (label, default)
SETTINGS = {
    "source": ("Acceleration source", "LINEAR_ACCELERATION"),
    "axis": ("Forward axis (auto, x, -x, y, -y, z, -z)", "auto"),
    "zero_s": ("Zero from first N seconds of cruise (0=off)", 1.0),
    "rate_hz": ("Resample rate (Hz)", 100.0),
    "cutoff_hz": ("Low-pass cutoff (Hz)", 10.0),
    "min_speed_mph": ("Min speed (mph)", 5.0),
    "min_pull_g": ("Min pull before shift (G)", 0.10),
    "pre_window_ms": ("Pre-shift window (ms)", 300.0),
    "pre_gap_ms": ("Gap before trigger (ms)", 150.0),
    "trigger_pct": ("Trigger below (% of pre level)", 50.0),
    "start_pct": ("Start edge (% of pre level)", 90.0),
    "end_pct": ("End edge (% of pre level)", 60.0),
    "hold_ms": ("Recovery must hold (ms)", 30.0),
    "min_ms": ("Min duration (ms)", 50.0),
    "max_ms": ("Max duration (ms)", 1500.0),
    "brake_limit_g": ("Reject if below (G)", -0.30),
    "post_window_ms": ("Clunk window after shift (ms)", 300.0),
    "can_lookback_ms": ("CAN: RPM peak search before gear change (ms)", 600.0),
    "can_end_slope": ("CAN: shift ends when RPM fall is below (rpm/s)", 1000.0),
}


def load_csv(path):
    df = pd.read_csv(path, sep=None, engine="python", dtype={"timestamp_ns": str, "can_raw": str})
    df.columns = [c.strip() for c in df.columns]
    if df["timestamp_ns"].str.contains("[eE]").any():
        raise ValueError("Timestamps are in scientific notation (often after saving "
                         "in Excel). Use the original export.")
    df["timestamp_ns"] = df["timestamp_ns"].astype("int64")
    return df


def sensor(df, name):
    d = df[df["sensor"] == name].sort_values("timestamp_ns")
    return d.drop_duplicates("timestamp_ns")


def can_series(df, name, t0):
    """Times (s, same zero as the accelerometer) and values of one CAN row type."""
    d = sensor(df, name)
    col = "speed_mps" if name == "CAN_SPEED" else "x"
    values = d[col].to_numpy(float) * (MPS_TO_MPH if name == "CAN_SPEED" else 1)
    return (d["timestamp_ns"] - t0).to_numpy() / 1e9, values


def can_shifts(df, t, a, events, s):
    """Upshifts from CAN: gear change confirms it, RPM marks start and end."""
    t0 = sensor(df, s["source"])["timestamp_ns"].iloc[0]
    tg, gear = can_series(df, "CAN_GEAR", t0)
    tr, rpm = can_series(df, "CAN_RPM", t0)
    tv, mph = can_series(df, "CAN_SPEED", t0)
    jerk = np.gradient(a, 1 / s["rate_hz"])
    rows = []
    for i in np.flatnonzero(np.diff(gear) == 1) + 1:
        change = tg[i]
        before = np.flatnonzero((tr >= change - s["can_lookback_ms"] / 1000) & (tr <= change + 0.05))
        if not len(before):
            continue
        k = before[np.argmax(rpm[before])]
        end = next((j for j in range(k + 1, len(tr) - 2)
                    if tr[j] >= change and tr[j] - tr[k] <= s["max_ms"] / 1000
                    and (rpm[j + 2] - rpm[j]) / (tr[j + 2] - tr[j]) > -s["can_end_slope"]), None)
        if end is None or rpm[end] >= rpm[k]:
            continue
        pre = a[(t >= tr[k] - s["pre_window_ms"] / 1000) & (t < tr[k])]
        during = (t >= tr[k]) & (t <= tr[end] + s["post_window_ms"] / 1000)
        match = [e["duration_ms"] for e in events.to_dict("records")
                 if e["start_s"] < tr[end] + s["post_window_ms"] / 1000 and e["end_s"] > tr[k]]
        rows.append({
            "from_gear": gear[i - 1], "to_gear": gear[i],
            "start_s": tr[k], "end_s": tr[end], "duration_ms": (tr[end] - tr[k]) * 1000,
            "rpm_before": rpm[k], "rpm_after": rpm[end],
            "speed_mph": np.interp(tr[k], tv, mph) if len(tv) else np.nan,
            "gear_lag_ms": (change - tr[k]) * 1000,
            "pre_g": np.median(pre) if len(pre) else np.nan,
            "trough_g": a[during].min() if during.any() else np.nan,
            "peak_jerk_g_per_s": np.abs(jerk[during]).max() if during.any() else np.nan,
            "accel_detect_ms": match[0] if match else np.nan,
        })
    return pd.DataFrame(rows)


def prepare(df, s):
    """Return time (s), filtered and raw forward acceleration, speed, notes."""
    d = sensor(df, s["source"])
    acc = sensor(df, "ACCELEROMETER")
    if len(d) < 100:
        raise ValueError(f"Not enough {s['source']} rows.")
    t0 = d["timestamp_ns"].iloc[0]
    secs = lambda f: (f["timestamp_ns"] - t0).to_numpy() / 1e9
    ts = secs(d)
    fs = s["rate_hz"]
    t = np.arange(0, ts[-1], 1 / fs)
    xyz = np.column_stack([np.interp(t, ts, d[c]) for c in "xyz"])
    notes = [f"measured {1 / np.median(np.diff(ts)):.1f} Hz",
             f"largest gap {np.diff(ts).max() * 1000:.0f} ms"]

    gps = sensor(df, "GPS").dropna(subset=["speed_mps"])
    speed = np.interp(t, secs(gps), gps["speed_mps"]) * MPS_TO_MPH if len(gps) > 1 else None
    tv, mph = can_series(df, "CAN_SPEED", t0)
    if len(tv) > 1:
        speed = np.interp(t, tv, mph)
        notes.append("speed from CAN")
    elif speed is None:
        notes.append("no CAN or GPS speed: speed filter off")

    # Zero reference: steady cruise at the start, else stationary, else whole file.
    g_rows = acc
    if s["zero_s"] > 0:
        g_rows = acc[secs(acc) <= s["zero_s"]]
        notes.append(f"zeroed on first {s['zero_s']:g} s")
    elif len(gps) > 1:
        still = np.interp(secs(acc), secs(gps), gps["speed_mps"]) < 0.3
        if still.sum() > 100:
            g_rows = acc[still]
    g = g_rows[list("xyz")].median().to_numpy() if len(acc) else None
    if s["source"] == "ACCELEROMETER":
        if g is None:
            raise ValueError("No ACCELEROMETER rows.")
        xyz = xyz - g

    sos = butter(4, s["cutoff_hz"], fs=fs, output="sos")
    filt = sosfiltfilt(sos, xyz, axis=0)

    name = s["axis"].strip().lower()
    if name == "auto":
        if g is None:
            raise ValueError("Auto axis needs ACCELEROMETER rows.")
        up = g / np.linalg.norm(g)
        flat = filt - np.outer(filt @ up, up)
        fwd = np.linalg.svd(flat - flat.mean(0), full_matrices=False)[2][0]
        # Choose the sign that agrees with speed change.
        if speed is not None and np.ptp(speed) > 3:
            ref = np.gradient(pd.Series(speed).rolling(int(fs), center=True,
                                                       min_periods=1).mean())
            if np.dot(flat @ fwd, ref) < 0:
                fwd = -fwd
        else:
            notes.append("WARNING: forward sign not verified by speed")
            if np.percentile(flat @ fwd, 95) < -np.percentile(flat @ fwd, 5):
                fwd = -fwd
    else:
        if name.lstrip("-") not in ("x", "y", "z"):
            raise ValueError("Axis must be auto, x, -x, y, -y, z or -z.")
        fwd = np.eye(3)["xyz".index(name[-1])] * (-1 if name[0] == "-" else 1)
    notes.append("forward = (%.2f, %.2f, %.2f)" % tuple(fwd))
    return t, filt @ fwd / G, xyz @ fwd / G, speed, notes


def crossing(t, a, i, j, level):
    """Interpolated time where the signal crosses level between samples i and j."""
    if a[j] == a[i]:
        return t[j]
    return t[i] + np.clip((level - a[i]) / (a[j] - a[i]), 0, 1) * (t[j] - t[i])


def detect(t, a, speed, s):
    if not s["trigger_pct"] < s["end_pct"] <= 100 or not s["trigger_pct"] < s["start_pct"] <= 100:
        raise ValueError("Start and end % must be above trigger % and at most 100.")
    fs = s["rate_hz"]
    n = lambda ms: max(1, int(round(ms * fs / 1000)))
    pre_n, gap_n, hold_n = n(s["pre_window_ms"]), n(s["pre_gap_ms"]), n(s["hold_ms"])
    max_n, post_n = n(s["max_ms"]), n(s["post_window_ms"])
    jerk = np.gradient(a, 1 / fs)
    events, i, last_end = [], pre_n + gap_n, 0
    while i < len(a):
        pre = np.median(a[i - gap_n - pre_n:i - gap_n])
        fast = speed is None or speed[i] >= s["min_speed_mph"]
        if not (fast and pre >= s["min_pull_g"] and a[i] < pre * s["trigger_pct"] / 100):
            i += 1
            continue
        start_level, end_level = pre * s["start_pct"] / 100, pre * s["end_pct"] / 100
        k = i
        while k > last_end and a[k] < start_level:
            k -= 1
        if a[k] < start_level:
            i += 1
            continue
        end = next((j for j in range(i + 1, min(k + max_n + 2, len(a) - hold_n))
                    if np.all(a[j:j + hold_n] >= end_level)), None)
        if end is None:  # never recovered: lift-off, braking or too long
            i += gap_n
            continue
        t_start = crossing(t, a, k, k + 1, start_level)
        t_end = crossing(t, a, end - 1, end, end_level)
        dur = (t_end - t_start) * 1000
        trough = a[k:end + 1].min()
        if s["min_ms"] <= dur <= s["max_ms"] and trough >= s["brake_limit_g"]:
            after = a[end:end + post_n]
            events.append({
                "start_s": t_start, "end_s": t_end, "duration_ms": dur,
                "speed_mph": np.nan if speed is None else speed[k],
                "pre_g": pre, "trough_g": trough, "dip_g": pre - trough,
                "peak_jerk_g_per_s": np.abs(jerk[k:end + post_n]).max(),
                "clunk_p2p_g": np.ptp(after),
                "speed_deficit_mph": np.clip(pre - a[k:end + 1], 0, None).sum() / fs
                                     * G * MPS_TO_MPH,
            })
        last_end = end
        i = end + hold_n
    return pd.DataFrame(events)


class App:
    def __init__(self, root):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                       NavigationToolbar2Tk)
        self.df = self.events = self.used = self.path = None
        root.title(f"ShiftTrace Analyzer v{VERSION}")
        left = ttk.Frame(root, padding=8)
        left.pack(side="left", fill="y")
        self.vars = {}
        for row, (key, (label, default)) in enumerate(SETTINGS.items()):
            ttk.Label(left, text=label).grid(row=row, column=0, sticky="w")
            var = self.vars[key] = tk.StringVar(value=str(default))
            if key == "source":
                w = ttk.Combobox(left, textvariable=var, width=22, state="readonly",
                                 values=["LINEAR_ACCELERATION", "ACCELEROMETER"])
            else:
                w = ttk.Entry(left, textvariable=var, width=25)
            w.grid(row=row, column=1, pady=1)
        buttons = [("Open CSV", self.open), ("Analyze", self.run),
                   ("Export results", self.export), ("Save settings", self.save),
                   ("Load settings", self.load)]
        for k, (text, cmd) in enumerate(buttons):
            ttk.Button(left, text=text, command=cmd).grid(
                row=len(SETTINGS) + k, column=0, columnspan=2, sticky="ew", pady=2)

        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True)
        self.status = ttk.Label(right, text="Open a CSV to begin.", wraplength=800)
        self.status.pack(fill="x")
        self.fig = Figure(figsize=(9, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, right)
        NavigationToolbar2Tk(self.canvas, right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.table = ttk.Treeview(right, show="headings", height=8)
        self.table.pack(fill="x")

    def settings(self):
        out = {}
        for key, (_, default) in SETTINGS.items():
            text = self.vars[key].get()
            out[key] = text if isinstance(default, str) else float(text)
        return out

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            self.df, self.path = load_csv(path), path
        except Exception as e:
            messagebox.showerror("Could not read file", str(e))
            return
        self.run()

    def run(self):
        if self.df is None:
            return
        self.events = None
        try:
            s = self.settings()
            t, a, raw, speed, notes = prepare(self.df, s)
            found = detect(t, a, speed, s)
            has_can = (self.df["sensor"] == "CAN_GEAR").any()
            self.events = can_shifts(self.df, t, a, found, s) if has_can else found
            self.used = s
        except Exception as e:
            messagebox.showerror("Analysis failed", str(e))
            return
        self.status["text"] = f"{len(self.events)} shift(s) | " + " | ".join(notes)
        self.fig.clear()
        t0 = sensor(self.df, s["source"])["timestamp_ns"].iloc[0]
        rows = 3 if has_can else 1
        axes = np.atleast_1d(self.fig.subplots(rows, 1, sharex=True))
        ax = axes[0]
        ax.plot(t, raw, color="0.75", lw=0.8, label="raw")
        ax.plot(t, a, lw=1.3, label="filtered")
        ax.set_ylabel("forward G")
        ax.legend(loc="upper right")
        for num, e in enumerate(self.events.to_dict("records"), 1):
            for panel in axes:
                panel.axvspan(e["start_s"], e["end_s"], color="orange", alpha=0.3)
            ax.text(e["start_s"], e["pre_g"], f"{num}: {e['duration_ms']:.0f} ms")
        if has_can:
            axes[1].plot(*can_series(self.df, "CAN_RPM", t0), color="red")
            axes[1].set_ylabel("RPM")
            axes[2].plot(t, speed, color="green")
            axes[2].set_ylabel("speed (mph)")
            gears = axes[2].twinx()
            gears.step(*can_series(self.df, "CAN_GEAR", t0), where="post", color="purple")
            gears.set_ylabel("gear")
        elif speed is not None:
            ax2 = ax.twinx()
            ax2.plot(t, speed, color="green", alpha=0.4)
            ax2.set_ylabel("GPS speed (mph)")
        axes[-1].set_xlabel("time (s)")
        self.canvas.draw()
        self.table.delete(*self.table.get_children())
        cols = list(self.events.columns)
        self.table["columns"] = cols
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=90)
        for row in self.events.itertuples(index=False):
            self.table.insert("", "end", values=[f"{v:.3f}" for v in row])

    def export(self):
        if self.events is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv")
        if path:
            self.events.assign(source_file=self.path, analyzer_version=VERSION,
                               settings=json.dumps(self.used)).to_csv(path, index=False)

    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".json")
        if path:
            with open(path, "w") as f:
                json.dump({k: v.get() for k, v in self.vars.items()}, f, indent=2)

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if path:
            with open(path) as f:
                for k, v in json.load(f).items():
                    if k in self.vars:
                        self.vars[k].set(v)
            self.run()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
