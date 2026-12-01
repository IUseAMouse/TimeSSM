"""
Collectors of the fourth batch, control family: systems where some channels are settings
that somebody or something chose (role "action": a command, a setpoint, a dose) and the
others are the response. A channel is an action only where its source says it was set; a
position or a state that the source reports without saying who set it keeps the role "".
Licences, roles channel by channel and transformations: docs/DATA_d.md.
"""

import io
import pickle
import re
from pathlib import Path

import numpy as np

from collect_common import done, emit_items, fetch, get, hub

SEED = 20261129


# ---------------------------------------------------------------- rows onto a regular grid
def steps_mean(at: np.ndarray, values, n: int) -> np.ndarray:
    """Mean of the rows that fall in each of n steps (`at`: the step of each row), NaN where a
    step has no finite row. values [rows] -> [n], or [rows, k] -> [n, k]."""
    values = np.asarray(values)
    table = values.reshape(len(values), -1)
    inside = (at >= 0) & (at < n)
    grid = np.full((n, table.shape[1]), np.nan, dtype=np.float32)
    for j in range(table.shape[1]):             # a column at a time: the table may be large
        column = table[:, j].astype(np.float64)
        seen = inside & np.isfinite(column)
        count = np.bincount(at[seen], minlength=n)
        total = np.bincount(at[seen], weights=column[seen], minlength=n)
        grid[:, j] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return grid[:, 0] if values.ndim == 1 else grid


def steps_sum(at: np.ndarray, values, n: int) -> np.ndarray:
    """Sum of the rows of each step: 0 where a step has none (an event that did not happen)."""
    values = np.asarray(values, dtype=np.float64)
    seen = (at >= 0) & (at < n) & np.isfinite(values)
    return np.bincount(at[seen], weights=values[seen], minlength=n).astype(np.float32)


def coverage(a, b, step: float, n: int) -> np.ndarray:
    """Share of each of n steps of `step` seconds (the first one starts at 0) that the
    intervals [a, b) cover, in [0, 1]."""
    edges = step * np.arange(n + 1, dtype=np.float64)

    def since(instants):        # time elapsed at each edge since the instants before it, summed
        x = np.sort(np.asarray(instants, dtype=np.float64))
        k = np.searchsorted(x, edges)
        return k * edges - np.concatenate([[0.0], np.cumsum(x)])[k]

    return np.clip(np.diff(since(a) - since(b)) / step, 0.0, 1.0).astype(np.float32)


def paired(opens, closes):
    """Intervals from the instants of 'start' and 'end' events: each end closes the last start
    since the end before it; a start or an end left alone is dropped."""
    opens, closes = np.sort(np.asarray(opens, np.float64)), np.sort(np.asarray(closes, np.float64))
    if not (len(opens) and len(closes)):
        return opens[:0], closes[:0]
    k = np.searchsorted(opens, closes, side="left") - 1
    last = opens[np.maximum(k, 0)]
    ok = (k >= 0) & (last >= np.concatenate([[-np.inf], closes[:-1]]))
    return last[ok], closes[ok]


def _seconds(column, **how) -> np.ndarray:
    """A column of dates -> whole seconds since 1970 (naive clock of the source)."""
    import pandas as pd
    stamps = pd.to_datetime(column, **how)
    if getattr(stamps.dt, "tz", None) is not None:
        stamps = stamps.dt.tz_convert("UTC").dt.tz_localize(None)
    return stamps.astype("datetime64[s]").astype("int64").to_numpy()


def _between(at: np.ndarray, x: np.ndarray) -> np.ndarray:
    """An event series is known from its first to its last recorded event: NaN outside."""
    x = x.astype(np.float32)
    if len(at):
        x[:max(int(at.min()), 0)] = np.nan
        x[max(int(at.max()) + 1, 0):] = np.nan
    else:
        x[:] = np.nan
    return x


# ---------------------------------------------------------------- Mars Express thermal power
MEX_ZIP = "https://zenodo.org/api/records/6327379/files/mars-express-power-3years.zip/content"
MEX_YEARS = ("2008-08-22_2010-07-10", "2010-07-10_2012-05-27", "2012-05-27_2014-04-14")
MEX_ANGLES = ("sa", "sx", "sy", "sz")
# The challenge page gives the solar aspect angles over the year to forecast, with the plans,
# but does not say whether they are flight-dynamics predictions or the attitude flown.
MEX_ANGLE_ROLE = ""
MEX_LONG_TERM = (("sunmars_km", "sun_mars_distance", "km"), ("earthmars_km", "earth_mars_distance", "km"),
                 ("sunmarsearthangle_deg", "sun_mars_earth_angle", "deg"),
                 ("solarconstantmars", "solar_constant", "W/m2"), ("eclipseduration_min", "eclipse_duration", "min"),
                 ("occultationduration_min", "occultation_duration", "min"))
MEX_EVENTS = (("umbra", "MAR_UMBRA_START", "MAR_UMBRA_END"), ("penumbra", "MAR_PENUMBRA_START", "MAR_PENUMBRA_END"),
              ("occultation", "OCC_MARS_START", "OCC_MARS_END")) + tuple(
    (f"below_{h}km", f"{h}_KM_DESCEND", f"{h}_KM_ASCEND") for h in (800, 1200, 2000, 4000))


def mex_items(year: str, power, saaf, ltdata, ftl, evtf, dmop, step: int):
    """One Martian year of Mars Express -> one item on a grid of `step` seconds: the mean
    current of each of the 33 thermal power lines, and what the challenge gives over the year
    to forecast: the solar aspect angles (mean), the daily orbital figures (held over their
    day), the share of each step spent in each pointing mode of the flight-dynamics timeline,
    in eclipse, in occultation and below four altitudes (event file), and the number of
    commands of the operations plan per subsystem (the first four letters of a command; the
    plan's orbit marks, which repeat the event file, are left out)."""
    t = power["ut_ms"].to_numpy(np.int64) // 1000
    t0 = int(t.min()) // step * step
    n = int((t.max() - t0) // step) + 1
    at = lambda ms: (np.asarray(ms, dtype=np.int64) // 1000 - t0) // step
    where = at(power["ut_ms"])
    channels = [(c, steps_mean(where, power[c].to_numpy(), n), "", "target") for c in power.columns if c != "ut_ms"]
    angles = steps_mean(at(saaf["ut_ms"]), saaf[list(MEX_ANGLES)].to_numpy(), n)
    channels += [(f"solar_angle_{c}", angles[:, j], "deg", MEX_ANGLE_ROLE) for j, c in enumerate(MEX_ANGLES)]

    days = ltdata.sort_values("ut_ms")
    day = days["ut_ms"].to_numpy(np.int64) // 1000
    begins = t0 + step * np.arange(n, dtype=np.int64)
    k = np.maximum(np.searchsorted(day, begins, side="right") - 1, 0)
    held = (begins >= day[0]) & (begins - day[k] < 86400) if len(day) else np.zeros(n, bool)
    for col, name, unit in MEX_LONG_TERM:
        channels.append((name, np.where(held, days[col].to_numpy(np.float64)[k], np.nan) if len(day)
                         else np.full(n, np.nan), unit, "known"))

    a, b = ftl["utb_ms"].to_numpy(np.float64) / 1000 - t0, ftl["ute_ms"].to_numpy(np.float64) / 1000 - t0
    mode = ftl["type"].astype(str).to_numpy()
    for name in sorted(set(mode)):
        channels.append((f"pointing_{name}", coverage(a[mode == name], b[mode == name], step, n), "", "known"))
    comms = np.char.upper(ftl["flagcomms"].astype(str).to_numpy().astype(str)) == "TRUE"
    channels.append(("communications", coverage(a[comms], b[comms], step, n), "", "known"))

    what = evtf["description"].astype(str).str.split("_/_").str[0].to_numpy()
    when = evtf["ut_ms"].to_numpy(np.float64) / 1000 - t0
    for name, opens, closes in MEX_EVENTS:
        channels.append((name, coverage(*paired(when[what == opens], when[what == closes]), step, n), "", "known"))

    plan = dmop[~dmop["subsystem"].astype(str).str.contains(".", regex=False)]     # "MAPO.0000010705": an orbit mark
    group = plan["subsystem"].astype(str).str[:4].to_numpy()                        # "ATTTF030A": subsystem ATTT
    where = at(plan["ut_ms"])
    for name in sorted(set(group)):
        mine = group == name
        channels.append((f"dmop_{name}", steps_sum(where[mine], np.ones(int(mine.sum())), n), "", "known"))
    yield {"id": f"mex_{year}", "start": t0, "channels": channels}


def mars_express(raw: Path, out: Path) -> None:
    """Current of the 33 thermal power lines of Mars Express over three Martian years
    (2008-2014), per minute and per hour, with the operations plan, the pointing timeline,
    the orbital events and the solar aspect angles of the ESA power challenge."""
    import zipfile
    import pandas as pd
    for subset, step in (("mars_express_T", 60), ("mars_express_H", 3600)):
        if done(out, subset):
            continue
        path = fetch(MEX_ZIP, raw / "mars_express" / "mars-express-power-3years.zip")

        def items():
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
                read = lambda end: pd.read_csv(z.open(next(n for n in names if "train_set" in n and n.endswith(end))))
                for year in MEX_YEARS:
                    context = [read(f"context--{year}--{kind}.csv") for kind in ("saaf", "ltdata", "ftl", "evtf", "dmop")]
                    yield from mex_items(year, read(f"power--{year}.csv"), *context, step)

        emit_items(out, subset, items(), "T" if step == 60 else "H", "space", "CC-BY-4.0",
                   "https://zenodo.org/records/6327379")


# ---------------------------------------------------------------- ESA Anomaly Dataset
ESA_RECORD = "https://zenodo.org/api/records/15237121/files"
ESA_MISSIONS = (1, 2)                   # Mission3: 44 of its 48 channels are categorical, no telecommand
ESA_CHANNELS = {1: 76, 2: 100}
# From channels.csv of each mission, which Python cannot read in the archive (Deflate64):
# the channels the operators monitor ("Target" YES) and the categorical ones, left out.
ESA_TARGETS = {1: set(range(12, 53)) | set(range(57, 67)) | set(range(70, 77)),
               2: set(range(9, 29)) | {58, 59} | set(range(70, 92)) | {96, 97, 98}}
ESA_CATEGORICAL = {1: set(), 2: {4, 5, 47, 50, 51, 52, 53, 54, 55, 60}}
ESA_T0 = 946684800                      # every mission's clock was shifted to start on 2000-01-01
ESA_STEPS = {60: "T", 300: "5T", 900: "15T"}
ESA_CHUNK = 365 * 86400
ESA_TOP_PRIORITY = 3


class _Part:
    """Stands for any pandas object named by a pickle: it keeps what it was built from."""

    def __new__(cls, *args):
        self = object.__new__(cls)
        self.args, self.state = args, None
        return self

    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        self.state = state


def _frombuffer(buffer, dtype, shape, order):
    return np.frombuffer(buffer, dtype=dtype).reshape(shape, order=order)


class _Frames(pickle.Unpickler):
    """Reads a pickled pandas frame without importing what it names: numpy arrays are built,
    pandas objects become inert parts, anything else is refused."""
    SAFE = {("numpy", "dtype"): np.dtype, ("numpy", "ndarray"): np.ndarray, ("builtins", "slice"): slice}
    for _module in ("numpy.core", "numpy._core"):
        SAFE[(f"{_module}.numeric", "_frombuffer")] = _frombuffer
        SAFE[(f"{_module}.multiarray", "_reconstruct")] = np.ndarray.__new__

    def find_class(self, module, name):
        if (module, name) in self.SAFE:
            return self.SAFE[(module, name)]
        if module.split(".")[0] == "pandas":
            return type(name, (_Part,), {})
        raise pickle.UnpicklingError(f"{module}.{name} is not part of a pickled frame")


def _arrays(node, found: list) -> list:
    if isinstance(node, np.ndarray):
        if node.dtype != object:
            found.append(node)
    elif isinstance(node, _Part):
        _arrays(node.args, found)
        _arrays(node.state, found)
    elif isinstance(node, dict):
        _arrays(list(node.values()), found)
    elif isinstance(node, (list, tuple)):
        for part in node:
            _arrays(part, found)
    return found


def pickled_instants(data: bytes):
    """Seconds since 1970 [n] of the time index of a pickled frame, whatever its columns (the
    frame of a telecommand may hold its instants and nothing numeric)."""
    times = [a for a in _arrays(_Frames(io.BytesIO(data)).load(), []) if a.dtype.kind == "M"]
    if len(times) != 1:
        raise ValueError(f"not one time index: {[(a.dtype, a.shape) for a in times]}")
    return times[0].astype("datetime64[ns]").astype(np.int64) / 1e9


def pickled_series(data: bytes):
    """(seconds since 1970 [n], values [n]) of a pickled frame of one column indexed by time."""
    found = _arrays(_Frames(io.BytesIO(data)).load(), [])
    times = [a for a in found if a.dtype.kind == "M"]
    values = [a for a in found if a.dtype.kind in "fiub"]
    if len(times) != 1 or len(values) != 1 or times[0].size != values[0].size:
        raise ValueError(f"not one column indexed by time: {[(a.dtype, a.shape) for a in found]}")
    return times[0].astype("datetime64[ns]").astype(np.int64) / 1e9, values[0].reshape(-1)


def rate_step(seconds: np.ndarray):
    """The grid of a channel: the finest of 60, 300 and 900 s that holds its median sampling
    step. None for a slower channel, or one too short to tell."""
    gap = np.diff(seconds)
    gap = gap[gap > 0]
    if len(gap) < 2:
        return None
    return next((s for s in ESA_STEPS if float(np.median(gap)) <= 1.05 * s), None)


def esa_items(mission: int, telemetry: dict, commands: dict, step: int):
    """telemetry {name: (grid, role)} and commands {name: instants in seconds of the mission
    clock} -> items of 365 days of that clock: the telemetry, and the number of executions
    of each command per step (role "action")."""
    n = max(len(x) for x, _ in telemetry.values())
    counts = {name: steps_sum((np.asarray(t, np.float64) // step).astype(np.int64), np.ones(len(t)), n)
              for name, t in commands.items()}
    per = ESA_CHUNK // step
    for k, lo in enumerate(range(0, n, per)):
        hi = min(lo + per, n)
        channels = []
        for name, (x, role) in telemetry.items():
            part = np.full(hi - lo, np.nan, dtype=np.float32)
            part[:max(min(len(x), hi) - lo, 0)] = x[lo:hi]
            channels.append((name, part, "", role))
        channels += [(name, c[lo:hi], "", "action") for name, c in counts.items()]
        yield {"id": f"mission{mission}_part{k:02d}", "start": None, "channels": channels}


def esa_anomaly(raw: Path, out: Path) -> None:
    """Telemetry of two ESA missions (anonymised, 14 and 3.5 years of mission clock) with the
    telecommands executed on board: channels on the grid of their own rate (1, 5 or 15 min)."""
    import zipfile
    number = lambda name: int(name.rsplit("_", 1)[1])
    for mission in ESA_MISSIONS:
        if done(out, f"esa_ad_mission{mission}_T"):
            continue
        path = fetch(f"{ESA_RECORD}/ESA-Mission{mission}.zip/content", raw / "esa_ad" / f"ESA-Mission{mission}.zip",
                     timeout=3600)
        with zipfile.ZipFile(path) as outer:
            members = {Path(m).stem: m for m in outer.namelist() if m.endswith(".zip")}

            def series(name):       # each channel is a zip, stored in the archive, of one pickle
                with zipfile.ZipFile(io.BytesIO(outer.read(members[name]))) as inner:
                    return pickled_series(inner.read(inner.namelist()[0]))

            wanted = [f"channel_{c}" for c in range(1, ESA_CHANNELS[mission] + 1) if c not in ESA_CATEGORICAL[mission]]
            present = [c for c in wanted if c in members]
            print(f"esa_ad mission {mission}: {len(present)} of {len(wanted)} channels in the archive", flush=True)
            if len(present) * 5 < len(wanted) * 4:
                raise IOError(f"ESA-Mission{mission}.zip: {len(wanted) - len(present)} channels missing")
            groups = {step: {} for step in ESA_STEPS}
            for name in present:
                try:
                    seconds, values = series(name)
                except ValueError as e:        # a channel whose frame holds no numeric column
                    print(f"esa_ad mission {mission}: {name} left out: {e}", flush=True)
                    continue
                step = rate_step(seconds)
                if step is None:
                    print(f"esa_ad mission {mission}: {name} is sampled too slowly, left out", flush=True)
                    continue
                at = ((seconds - ESA_T0) // step).astype(np.int64)
                role = "target" if number(name) in ESA_TARGETS[mission] else "past"
                groups[step][name] = (steps_mean(at, values, int(at.max()) + 1), role)
            listed = outer.read(next(m for m in outer.namelist() if m.endswith("/telecommands.csv"))).decode()
            priority = {row.split(",")[0]: int(row.split(",")[1]) for row in listed.strip().splitlines()[1:]}
            commands, pooled = {}, {}
            for name in sorted((c for c in priority if c in members), key=number):
                if priority[name] < 1:          # not related to any subsystem of the dataset
                    continue
                with zipfile.ZipFile(io.BytesIO(outer.read(members[name]))) as inner:
                    instants = pickled_instants(inner.read(inner.namelist()[0])) - ESA_T0
                if priority[name] >= ESA_TOP_PRIORITY:
                    commands[name] = instants
                else:
                    pooled.setdefault(priority[name], []).append(instants)
            for level in sorted(pooled):
                commands[f"telecommands_priority_{level}"] = np.concatenate(pooled[level])
        if not groups[60]:
            raise ValueError(f"ESA-Mission{mission}: no channel sampled within a minute")
        for step in sorted(ESA_STEPS, reverse=True):        # the one-minute subset last: it marks the mission done
            if groups[step]:
                emit_items(out, f"esa_ad_mission{mission}_{ESA_STEPS[step]}",
                           esa_items(mission, groups[step], commands, step), ESA_STEPS[step], "space",
                           "CC-BY-3.0-IGO", "https://zenodo.org/records/15237121")


# ---------------------------------------------------------------- Causal Chambers
CHAMBER_ZIP = "https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/{}.zip"
# subset -> (dataset, experiments it must hold); the time-structured experiments only
CHAMBER_SETS = {"causal_chamber_wind_S": (("wt_walks_v1", 28), ("wt_changepoints_v1", 10), ("wt_pressure_control_v1", 1)),
                "causal_chamber_light_S": (("lt_walks_v1", 2),)}
CHAMBER_SKIPPED = ("actuators_white",)      # every actuator drawn afresh at each measurement: no time structure
# Roles from the published ground-truth graphs (causalchamber/ground_truth/adjacencies): a
# variable without parent is set by the experimenter; a sensor with a manipulated parent is a
# response; the ambient barometer has no manipulated parent but its own oversampling.
_set = lambda *names: {name: "action" for name in names}
CHAMBER_ROLES = {
    **_set("hatch", "pot_1", "pot_2", "osr_1", "osr_2", "osr_mic", "osr_in", "osr_out", "osr_upwind", "osr_downwind",
           "osr_ambient", "osr_intake", "v_1", "v_2", "v_mic", "v_in", "v_out", "load_in", "load_out", "res_in",
           "res_out", "input", "output", "gain_p", "gain_i", "gain_d"),
    **{name: "target" for name in ("current_in", "current_out", "rpm_in", "rpm_out", "pressure_upwind",
                                   "pressure_downwind", "pressure_intake", "mic", "signal_1", "signal_2")},
    "pressure_ambient": "past", "error": "past", "delta_error": "past", "sum_error": "past",
    **_set("red", "green", "blue", "osr_c", "v_c", "pol_1", "pol_2", "osr_angle_1", "osr_angle_2", "v_angle_1",
           "v_angle_2", "l_11", "l_12", "l_21", "l_22", "l_31", "l_32", "diode_ir_1", "diode_vis_1", "diode_ir_2",
           "diode_vis_2", "diode_ir_3", "diode_vis_3", "t_ir_1", "t_vis_1", "t_ir_2", "t_vis_2", "t_ir_3", "t_vis_3"),
    **{name: "target" for name in ("current", "angle_1", "angle_2", "ir_1", "vis_1", "ir_2", "vis_2", "ir_3", "vis_3")},
}


def chamber_items(name: str, frame, step: int = 1):
    """One experiment (a measurement after each change of the actuators, 0.15 to 0.6 s apart)
    -> an item on a grid of one second: the mean of the measurements of each second. A clock
    that starts again cuts the experiment in runs; -9999 is the chamber's missing value."""
    t = frame["timestamp"].to_numpy(np.float64)
    cols = [c for c in frame.columns if c in CHAMBER_ROLES]
    values = frame[cols].to_numpy(np.float64)
    values[values == -9999.0] = np.nan
    runs = np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) < 0) + 1)
    for k, rows in enumerate(runs):
        if len(rows) < 2:
            continue
        at = ((t[rows] - t[rows[0]]) // step).astype(np.int64)
        grid = steps_mean(at, values[rows], int(at.max()) + 1)
        yield {"id": name if len(runs) == 1 else f"{name}_run{k}", "start": None,
               "channels": [(c, grid[:, j], "", CHAMBER_ROLES[c]) for j, c in enumerate(cols)]}


def causal_chambers(raw: Path, out: Path) -> None:
    """Wind tunnel and light tunnel of the Causal Chambers: actuators driven along walks,
    waves and steps (and one closed pressure loop), with every sensor, per second."""
    import zipfile
    import pandas as pd
    for subset, sets in CHAMBER_SETS.items():
        if done(out, subset):
            continue

        def items():
            for dataset, expected in sets:
                path = fetch(CHAMBER_ZIP.format(dataset), raw / "causal_chambers" / f"{dataset}.zip")
                with zipfile.ZipFile(path) as z:
                    names = sorted(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n
                                   and Path(n).stem not in CHAMBER_SKIPPED)
                    print(f"{dataset}: {len(names)} experiments of {expected} expected", flush=True)
                    if len(names) * 5 < expected * 4:
                        raise IOError(f"{dataset}: {len(names)} experiments found, {expected} expected")
                    for n in names:
                        yield from chamber_items(f"{dataset}_{Path(n).stem}", pd.read_csv(z.open(n)))

        emit_items(out, subset, items(), "S", "physics", "CC-BY-4.0", "https://github.com/juangamella/causal-chamber")


# ---------------------------------------------------------------- Autonomous Greenhouse Challenge
GH_2018 = "https://data.4tu.nl/file/c362564b-bc9e-40ec-856b-b616bb909183/1f955782-1d4a-4f78-a9cc-d9b17031bdde"
GH_2018_TEAMS = ("AiCU", "Croperators", "DeepGreens", "Reference(Growers)", "Sonoma", "iGrow")
# The second edition is a 7z archive at 4TU; the same csv files sit in this repository.
GH_2019 = ("https://raw.githubusercontent.com/CEAOD/Data/873e10bc43ccff58fc6c5a14afc4e661b241690f/"
           "GH_Tomato/AutonomousGreenhouseChallenge2019/")
GH_2019_TEAMS = ("AICU", "Automatoes", "Digilog", "IUACAAS", "Reference", "TheAutomators")
GH_COLUMNS = {     # column -> (unit, role), from the ReadMe of each edition
    **{c: (u, "target") for c, u in (("Tair", "degC"), ("Rhair", "%"), ("RHair", "%"), ("CO2air", "ppm"),
                                     ("HumDef", "g/m3"), ("Tot_PAR", "umol/m2/s"), ("co2_dos", "kg/ha/h"),
                                     ("water_sup", "min"), ("Cum_irr", "L/m2"))},
    **{c: (u, "action") for c, u in (("VentLee", "%"), ("Ventwind", "%"), ("AssimLight", "%"), ("EnScr", "%"),
                                     ("BlackScr", "%"), ("PipeLow", "degC"), ("PipeGrow", "degC"),
                                     ("Tot_PAR_Lamps", "umol/m2/s"))},
    **{c: (u, "known") for c, u in (("Tout", "degC"), ("Rhout", "%"), ("Iglob", "W/m2"), ("Windsp", "m/s"),
                                    ("RadSum", "J/cm2"), ("Winddir", ""), ("Rain", ""), ("PARout", "umol/m2/s"),
                                    ("Pyrgeo", "W/m2"), ("AbsHumOut", "g/m3"))},
    **{c: (u, "past") for c, u in (("EC_drain_PC", "dS/m"), ("pH_drain_PC", ""), ("EC_slab1", "dS/m"),
                                   ("EC_slab2", "dS/m"), ("WC_slab1", "%"), ("WC_slab2", "%"), ("t_slab1", "degC"),
                                   ("t_slab2", "degC"))},
}
GH_SETPOINT = re.compile(r"_(sp|vip)(_min|_\d+)?$", re.IGNORECASE)      # requested and realised setpoints


def greenhouse_role(column: str):
    """(unit, role) of a column of the challenge tables, None for one that is not kept."""
    column = column.strip()
    if column in GH_COLUMNS:
        return GH_COLUMNS[column]
    return ("", "action") if GH_SETPOINT.search(column) else None


def excel_seconds(serial, step: int = 300) -> np.ndarray:
    """Excel day numbers -> seconds since 1970, on the 5-minute step they were written on."""
    return (np.round((np.asarray(serial, np.float64) - 25569.0) * 86400.0 / step) * step).astype(np.int64)


def greenhouse_items(name: str, tables, step: int = 300):
    """The tables of one compartment, each (seconds of its rows, frame) -> one item on the
    5-minute grid from the first to the last row: indoor climate and resource use (target),
    actuator states and setpoints (action), outside weather (known), root zone (past)."""
    import pandas as pd
    t0 = min(int(s.min()) for s, _ in tables)
    n = max(int(s.max()) for s, _ in tables) // step - t0 // step + 1
    channels = []
    for seconds, frame in tables:
        at = seconds // step - t0 // step
        for col in frame.columns:
            kept = greenhouse_role(col)
            if kept is not None:
                x = pd.to_numeric(frame[col], errors="coerce").to_numpy(np.float64)
                channels.append((col.strip(), steps_mean(at, x, n), kept[0], kept[1]))
    yield {"id": name, "start": t0 // step * step, "channels": channels}


def greenhouse_2018_tables(climate, setpoints, weather):
    """First edition: the climate and setpoint tables carry Excel times; the weather table
    only kept the day of each row ("8/14/2018"), so its rows take the times of the climate
    table, which has the same 5-minute rows; a table of another length or day is refused."""
    import pandas as pd
    seconds = excel_seconds(climate["GHtime"])
    days = pd.to_datetime(weather["time"].iloc[[0, -1]], format="%m/%d/%Y").astype("datetime64[s]").astype("int64")
    if len(weather) != len(climate) or list(days) != list(seconds[[0, -1]] // 86400 * 86400):
        raise ValueError("the weather table does not have the rows of the climate table")
    return [(seconds, climate.drop(columns="GHtime")), (excel_seconds(setpoints["time"]), setpoints.drop(columns="time")),
            (seconds, weather.drop(columns="time"))]


def greenhouse_challenge(raw: Path, out: Path) -> None:
    """Six greenhouse compartments per edition (cucumber 2018, cherry tomato 2019-2020), each
    run by a team's algorithm or by growers: setpoints and actuators, indoor climate, weather."""
    import zipfile
    import pandas as pd
    if not done(out, "greenhouse_challenge_2018_5T"):
        path = fetch(GH_2018, raw / "greenhouse" / "edition1.zip")

        def first():
            with zipfile.ZipFile(path) as z:
                read = lambda name: pd.read_csv(z.open(name))
                for team in GH_2018_TEAMS:
                    tables = greenhouse_2018_tables(read(f"{team}/Greenhouse_climate.csv"), read(f"{team}/vip.csv"),
                                                    read("meteo.csv"))
                    yield from greenhouse_items(f"2018_{team}", tables)

        emit_items(out, "greenhouse_challenge_2018_5T", first(), "5T", "agriculture", "CC0-1.0",
                   "https://data.4tu.nl/articles/_/12717758")
    if not done(out, "greenhouse_challenge_2019_5T"):
        def table(name):
            path = fetch(GH_2019 + name, raw / "greenhouse" / "edition2" / name)
            frame = pd.read_csv(path, skipinitialspace=True)
            frame = frame[pd.to_numeric(frame.iloc[:, 0], errors="coerce").notna()]
            return excel_seconds(frame.iloc[:, 0].astype(np.float64)), frame.iloc[:, 1:]

        def second():
            weather = table("Weather/Weather.csv")
            for team in GH_2019_TEAMS:
                yield from greenhouse_items(f"2019_{team}", [table(f"{team}/GreenhouseClimate.csv"),
                                                             table(f"{team}/GrodanSens.csv"), weather])

        emit_items(out, "greenhouse_challenge_2019_5T", second(), "5T", "agriculture", "CC0-1.0",
                   "https://data.4tu.nl/articles/_/12764777")


# ---------------------------------------------------------------- comma.ai steering control
STEER_REPO = "commaai/commaSteeringControl"
STEER_PLATFORMS, STEER_SEGMENTS = 24, 3000      # car models drawn of 119, segments drawn per model
STEER_STEP = 1.0        # seconds: the frequency vocabulary of the corpus has no unit under the second
STEER_CHANNELS = (("steer", "", "action"), ("steerFiltered", "", "action"), ("latAccelDesired", "m/s2", "action"),
                  ("latAccelSteeringAngle", "m/s2", "target"), ("latAccelLocalizer", "m/s2", "target"),
                  ("steeringAngleDeg", "deg", "past"), ("vEgo", "m/s", "past"), ("aEgo", "m/s2", "past"),
                  ("roll", "rad", "past"), ("latActive", "", "past"), ("steeringPressed", "", "past"))


def steering_platforms(paths):
    """The car models of the repository, sorted: one zip each under data/. SYNTHETIC_V0, which
    is not a car, is left out."""
    return sorted(Path(p).stem for p in paths if p.endswith(".zip") and not Path(p).stem.startswith("SYNTHETIC"))


def steering_items(name: str, frame, step: float = STEER_STEP):
    """One minute of driving sampled at 10 Hz -> an item on a grid of one second (the mean of
    its ten samples): the torque command and the lateral acceleration the planner asks for
    (action), the lateral acceleration obtained (target), speed, road roll and steering angle
    (past), and the share of each second with the system engaged or the driver's hands on."""
    t = frame["t"].to_numpy(np.float64)
    n = int(round(60.0 / step))
    at = (np.round(t * 10) / 10 // step).astype(np.int64)        # 59.99999999994543 is the row of second 60
    cols = [c for c, _, _ in STEER_CHANNELS]
    number = lambda col: (col.to_numpy(np.float64) if col.dtype.kind in "fiub" else
                          col.astype(str).str.lower().map({"true": 1.0, "false": 0.0}).to_numpy(np.float64))
    table = np.stack([number(frame[c]) for c in cols], axis=1)
    grid = steps_mean(at, table, n)
    yield {"id": name, "start": None,
           "channels": [(c, grid[:, j], unit, role) for j, (c, unit, role) in enumerate(STEER_CHANNELS)]}


def comma_steering(raw: Path, out: Path) -> None:
    """Steering under openpilot: 24 car models drawn, up to 3,000 one-minute segments each,
    torque command and requested lateral acceleration against the acceleration obtained."""
    if done(out, "comma_steering_S"):
        return
    import json
    import zipfile
    import pandas as pd
    listed = json.loads(get(f"https://huggingface.co/api/datasets/{STEER_REPO}/tree/main/data?limit=1000"))
    platforms = steering_platforms(e["path"] for e in listed)
    if len(platforms) < 96:
        raise IOError(f"commaSteeringControl: {len(platforms)} car models listed, 119 expected")
    rng = np.random.default_rng(SEED)
    chosen = [platforms[i] for i in sorted(rng.choice(len(platforms), min(STEER_PLATFORMS, len(platforms)), replace=False))]

    def items():
        for platform in chosen:
            with zipfile.ZipFile(hub(STEER_REPO, f"data/{platform}.zip", raw)) as z:
                segments = sorted(n for n in z.namelist() if n.endswith(".csv"))
                for i in sorted(rng.choice(len(segments), min(STEER_SEGMENTS, len(segments)), replace=False)):
                    yield from steering_items(f"{platform}_{Path(segments[i]).stem}", pd.read_csv(z.open(segments[i])))

    print(f"comma_steering: {len(chosen)} car models of {len(platforms)}", flush=True)
    emit_items(out, "comma_steering_S", items(), "S", "vehicles", "MIT",
               "https://huggingface.co/datasets/commaai/commaSteeringControl")


# ---------------------------------------------------------------- VitalDB
VITAL_API = "https://api.vitaldb.net/"
VITAL_CASES, VITAL_STEP = 400, 10       # cases drawn of 6,388; seconds
VITAL_TARGETS = {"Solar8000/HR": "/min", "Solar8000/PLETH_SPO2": "%", "Solar8000/ART_SBP": "mmHg",
                 "Solar8000/ART_DBP": "mmHg", "Solar8000/ART_MBP": "mmHg", "Solar8000/ETCO2": "mmHg",
                 "Solar8000/RR_CO2": "/min", "Solar8000/BT": "degC", "Solar8000/CVP": "mmHg", "BIS/BIS": ""}
VITAL_PAST = {"Primus/MAC": "", "Primus/EXP_SEVO": "", "Primus/EXP_DES": "", "Primus/TV": "", "Primus/FIO2": "",
              "Primus/PIP_MBAR": "mbar", "Primus/PEEP_MBAR": "mbar", "BIS/EMG": ""}


def vital_role(track: str):
    """(unit, role) of a numeric track, None when it is not kept. Actions: what the
    anaesthetist sets on a device, by the name the device gives it: the rate and the target
    concentration of an infusion pump (Orchestra/*_RATE, *_CT), the settings of the
    anaesthesia machine (Primus/SET_*) and of the ventilator (Solar8000/VENT_SET_*)."""
    device, _, name = track.partition("/")
    if ((device == "Orchestra" and name.endswith(("_RATE", "_CT")))
            or (device == "Primus" and name.startswith("SET_") and name != "SET_AGE")
            or (device == "Solar8000" and name.startswith("VENT_SET_"))):
        return "", "action"
    if track in VITAL_TARGETS:
        return VITAL_TARGETS[track], "target"
    return (VITAL_PAST[track], "past") if track in VITAL_PAST else None


def vital_track(data: bytes):
    """(seconds from the start of the case, values) of one track as the API serves it: a
    csv "Time,<device>/<name>", gzipped."""
    import gzip
    import pandas as pd
    frame = pd.read_csv(io.BytesIO(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data))
    return frame.iloc[:, 0].to_numpy(np.float64), pd.to_numeric(frame.iloc[:, 1], errors="coerce").to_numpy(np.float64)


def vital_items(case, tracks: dict, step: int = VITAL_STEP):
    """The tracks of one operation {name: (seconds, values)}, each at its device's rate (1 to
    7 s) -> one item on a grid of 10 s from the start of the recording (mean of each step)."""
    filled = {name: tv for name, tv in tracks.items() if len(tv[0])}
    if not filled:
        return
    n = int(max(t.max() for t, _ in filled.values()) // step) + 1
    channels = []
    for name in sorted(filled):
        t, v = filled[name]
        unit, role = vital_role(name)
        channels.append((name, steps_mean((t // step).astype(np.int64), v, n), unit, role))
    yield {"id": f"case{case}", "start": None, "channels": channels}


def vitaldb(raw: Path, out: Path) -> None:
    """400 surgical operations drawn from VitalDB: infusion-pump rates and ventilator settings
    (action) with heart rate, arterial pressure, SpO2, EtCO2 and BIS (target), every 10 s."""
    if done(out, "vitaldb_10S"):
        return
    import gzip
    import pandas as pd
    index = fetch(VITAL_API + "trks", raw / "vitaldb" / "trks.csv.gz")
    listed = pd.read_csv(io.BytesIO(gzip.decompress(index.read_bytes())))       # caseid, tname, tid
    listed = listed[[vital_role(t) is not None for t in listed["tname"]]]
    cases = np.sort(listed["caseid"].unique())
    chosen = set(cases[np.sort(np.random.default_rng(SEED).choice(len(cases), min(VITAL_CASES, len(cases)), replace=False))])
    listed = listed[listed["caseid"].isin(chosen)].sort_values(["caseid", "tname"])
    asked = came = 0

    def items():
        nonlocal asked, came
        for case, rows in listed.groupby("caseid", sort=True):
            tracks = {}
            for name, tid in zip(rows["tname"], rows["tid"]):
                asked += 1
                try:
                    path = fetch(VITAL_API + tid, raw / "vitaldb" / "tracks" / f"{tid}.csv.gz")
                    tracks[name] = vital_track(path.read_bytes())
                    came += 1
                except Exception as e:
                    print(f"vitaldb: case {case} {name}: {e!r}", flush=True)
            yield from vital_items(case, tracks)
        print(f"vitaldb: {came} of {asked} tracks of {len(chosen)} cases", flush=True)
        if came * 5 < asked * 4:        # raised before emit_items writes anything
            raise IOError(f"vitaldb: {asked - came} of {asked} tracks could not be had")

    emit_items(out, "vitaldb_10S", items(), "10S", "physiology", "CC-BY-4.0", "https://vitaldb.net/dataset/")


# ---------------------------------------------------------------- type 1 diabetes: glucose and insulin
MENDELEY = "https://data.mendeley.com/public-api/datasets/"
HUPA_CHANNELS = (("glucose", "mg/dL", "target"), ("basal_rate", "", "action"), ("bolus_volume_delivered", "U", "action"),
                 ("carb_input", "", "action"), ("heart_rate", "/min", "past"), ("steps", "", "past"),
                 ("calories", "", "past"))
AZT1D_GLUCOSE = ("CGM", "Readings (CGM / BGM)")       # the column's name changes from one person to the next
UOM_ZIP = "https://zenodo.org/api/records/17361905/files/sharpic/ManchesterCSCoordinatedDiabetesStudy-V1.0.4.zip/content"


def hupa_items(patient: str, frame, step: int = 300):
    """HUPA-UCM, the authors' table of one person (one row per 5 minutes: glucose, insulin
    basal rate and bolus, carbohydrates, heart rate, steps, calories) -> one item."""
    seconds = _seconds(frame["time"])
    at = (seconds - seconds.min()) // step
    n = int(at.max()) + 1
    yield {"id": patient, "start": int(seconds.min()),
           "channels": [(c, steps_mean(at, frame[c].to_numpy(np.float64), n), unit, role)
                        for c, unit, role in HUPA_CHANNELS if c in frame.columns]}


def azt1d_items(subject: str, frame, step: int = 300):
    """AZT1D, the record of one person on automated insulin delivery (a row per glucose
    reading, about every 5 minutes, with the pump's basal rate and the boluses and
    carbohydrates entered at that time) -> one item on a 5-minute grid: glucose and basal
    rate as means, bolus and carbohydrates as sums, 0 on a step that has rows and no dose."""
    import pandas as pd
    seconds = _seconds(frame["EventDateTime"])
    at = (seconds - seconds.min()) // step
    n = int(at.max()) + 1
    rows = np.bincount(at, minlength=n) > 0
    number = lambda col: pd.to_numeric(frame[col], errors="coerce").to_numpy(np.float64)
    dose = lambda col: np.where(rows, steps_sum(at, number(col), n), np.nan)
    reading = next(c for c in AZT1D_GLUCOSE if c in frame.columns)
    channels = [("glucose", steps_mean(at, number(reading), n), "mg/dL", "target"),
                ("basal_rate", steps_mean(at, number("Basal"), n), "U/h", "action"),
                ("bolus", dose("TotalBolusInsulinDelivered"), "U", "action"),
                ("carbohydrates", dose("CarbSize"), "g", "action")]
    yield {"id": subject, "start": int(seconds.min()), "channels": channels}


def uom_items(person: str, glucose, bolus=None, basal=None, meals=None, step: int = 300):
    """T1D-UOM, the files of one person (glucose readings, boluses, basal insulin, meals,
    each with its own times, written day first) -> one item on a 5-minute grid over the
    glucose record: glucose (mean), bolus and carbohydrates (sums, 0 between the first and
    the last entry of their file), the pump's basal rate (mean of its records) and the
    long-acting injections (sums). An entry without an hour (a few meals) is left out."""
    import pandas as pd

    def rows(frame, when, col):         # (seconds, values) of the rows that have a time and a number
        stamps = pd.to_datetime(frame[when].astype(str).str.strip(), format="%d/%m/%Y %H:%M", errors="coerce")
        values = pd.to_numeric(frame[col], errors="coerce")
        keep = (stamps.notna() & values.notna()).to_numpy()
        return _seconds(stamps[keep]), values[keep].to_numpy(np.float64)

    seconds, reading = rows(glucose, "bg_ts", "value")
    t0 = int(seconds.min()) // step * step
    n = int((seconds.max() - t0) // step) + 1
    channels = [("glucose", steps_mean((seconds - t0) // step, reading, n), "mmol/L", "target")]

    def events(name, frame, when, col, unit):
        seconds, doses = rows(frame, when, col)
        where = (seconds - t0) // step
        channels.append((name, _between(where, steps_sum(where, doses, n)), unit, "action"))

    if bolus is not None and len(bolus):
        events("bolus", bolus, "bolus_ts", "bolus_dose", "U")
    if basal is not None and len(basal):
        kind = basal["insulin_kind"].astype(str).str.strip()
        if (kind == "R").any():         # the rate of a pump; the file gives its unit as "U or U/h"
            seconds, rate = rows(basal[kind == "R"], "basal_ts", "basal_dose")
            channels.append(("basal_rate", steps_mean((seconds - t0) // step, rate, n), "", "action"))
        if (kind == "L").any():         # injections of long-acting insulin
            events("basal_injection", basal[kind == "L"], "basal_ts", "basal_dose", "U")
    if meals is not None and len(meals):
        events("carbohydrates", meals, "meal_ts", "carbs_g", "g")
    yield {"id": person, "start": t0, "channels": channels}


def t1d_hupa_ucm(raw: Path, out: Path) -> None:
    """HUPA-UCM: 25 people with type 1 diabetes, insulin and carbohydrates (action) against
    continuous glucose (target), with heart rate and steps, every 5 minutes."""
    if done(out, "t1d_hupa_ucm_5T"):
        return
    import json
    import pandas as pd
    record = json.loads(get(MENDELEY + "3hbcscwz44"))
    tables = sorted((f["filename"], f["content_details"]["download_url"]) for f in record["files"]
                    if re.fullmatch(r"HUPA\d+P\.csv", f["filename"]))
    print(f"hupa_ucm: {len(tables)} people of 25 expected", flush=True)
    if len(tables) < 20:
        raise IOError(f"hupa_ucm: {len(tables)} tables listed, 25 expected")
    emit_items(out, "t1d_hupa_ucm_5T",
               (item for name, url in tables
                for item in hupa_items(Path(name).stem, pd.read_csv(fetch(url, raw / "hupa_ucm" / name), sep=";"))),
               "5T", "physiology", "CC-BY-4.0", "https://data.mendeley.com/datasets/3hbcscwz44/1")


def t1d_azt1d(raw: Path, out: Path) -> None:
    """AZT1D: 25 people with type 1 diabetes on automated insulin delivery, basal rate, boluses
    and carbohydrates (action) against continuous glucose (target), every 5 minutes."""
    if done(out, "t1d_azt1d_5T"):
        return
    import json
    import zipfile
    import pandas as pd
    record = json.loads(get(MENDELEY + "gk9m674wcx"))
    url = next(f["content_details"]["download_url"] for f in record["files"] if f["filename"].endswith(".zip"))
    with zipfile.ZipFile(fetch(url, raw / "azt1d" / "AZT1D_2025.zip", timeout=3600)) as z:
        names = sorted(n for n in z.namelist() if "CGM Records/" in n and n.endswith(".csv") and "__MACOSX" not in n)
        print(f"azt1d: {len(names)} people of 25 expected", flush=True)
        if len(names) < 20:
            raise IOError(f"azt1d: {len(names)} records found, 25 expected")
        emit_items(out, "t1d_azt1d_5T",
                   (item for n in names for item in azt1d_items(Path(n).stem.replace(" ", "_"), pd.read_csv(z.open(n)))),
                   "5T", "physiology", "CC-BY-4.0", "https://data.mendeley.com/datasets/gk9m674wcx/1")


def t1d_uom(raw: Path, out: Path) -> None:
    """T1D-UOM: 17 people with type 1 diabetes, bolus and basal insulin and the carbohydrates
    of their meals (action) against continuous glucose (target), every 5 minutes."""
    if done(out, "t1d_uom_5T"):
        return
    import zipfile
    import pandas as pd
    with zipfile.ZipFile(fetch(UOM_ZIP, raw / "t1d_uom" / "ManchesterCSCoordinatedDiabetesStudy-V1.0.4.zip")) as z:
        files = {Path(n).stem: n for n in z.namelist() if n.endswith(".csv")}
        read = lambda stem: pd.read_csv(z.open(files[stem]), encoding="utf-8-sig") if stem in files else None
        people = sorted(s[len("UoMGlucose"):] for s in files if s.startswith("UoMGlucose"))
        print(f"t1d_uom: {len(people)} people of 17 expected", flush=True)
        if len(people) < 14:
            raise IOError(f"t1d_uom: {len(people)} glucose files found, 17 expected")
        emit_items(out, "t1d_uom_5T",
                   (item for p in people for item in uom_items(
                       f"UoM{p}", read(f"UoMGlucose{p}"), read(f"UoMBolus{p}"), read(f"UoMBasal{p}"),
                       read(f"UoMNutrition{p}"))),
                   "5T", "physiology", "CC-BY-4.0", "https://zenodo.org/records/17361905")


# ---------------------------------------------------------------- Petrobras 3W
W3_COMMIT = "bfa7a6480c16fc14c81e64a5139080a1c6b80980"      # dataset 2.0.0
W3_GAP = 3600           # seconds without a row that end an item
W3_INSTANCES = 1119     # instances of real wells at that commit
# Outside, a failed sensor: T-PDG reads -999, -270, 30,000, 2.9e15 and 1.7e38 degC on seven items
# (a window that holds the last overflows float32). The pressures of one well, a thousand times
# those of the others, are left: they vary as the others do.
W3_RANGE = {"degC": (-100.0, 1e3)}
# Variable -> (unit, role), from dataset/dataset.ini. The file calls the chokes' openings and
# the valves' states by those names and never says "command": a state can change on its own
# (the event "spurious closure of DHSV" is one), so these channels keep the role "".
W3_VARIABLES = {
    "ABER-CKGL": ("%", ""), "ABER-CKP": ("%", ""), "ESTADO-DHSV": ("", ""), "ESTADO-M1": ("", ""),
    "ESTADO-M2": ("", ""), "ESTADO-PXO": ("", ""), "ESTADO-SDV-GL": ("", ""), "ESTADO-SDV-P": ("", ""),
    "ESTADO-W1": ("", ""), "ESTADO-W2": ("", ""), "ESTADO-XO": ("", ""),
    "P-ANULAR": ("Pa", "target"), "P-JUS-BS": ("Pa", "target"), "P-JUS-CKGL": ("Pa", "target"),
    "P-JUS-CKP": ("Pa", "target"), "P-MON-CKGL": ("Pa", "target"), "P-MON-CKP": ("Pa", "target"),
    "P-MON-SDV-P": ("Pa", "target"), "P-PDG": ("Pa", "target"), "PT-P": ("Pa", "target"), "P-TPT": ("Pa", "target"),
    "QBS": ("m3/s", "past"), "QGL": ("m3/s", "past"),
    "T-JUS-CKP": ("degC", "target"), "T-MON-CKP": ("degC", "target"), "T-PDG": ("degC", "target"),
    "T-TPT": ("degC", "target"),
}


def w3_real(paths):
    """The instances recorded on real wells, by well: {well: [paths]}. Simulated and
    hand-drawn instances (SIMULATED_*, DRAWN_*) are left out."""
    wells = {}
    for p in sorted(paths):
        found = re.fullmatch(r"dataset/\d+/(WELL-\d+)_\d+\.parquet", p)
        if found:
            wells.setdefault(found.group(1), []).append(p)
    return wells


def well_items(well: str, frames, gap: int = W3_GAP):
    """The instances of one well (frames indexed by time, one row per second; the windows of
    neighbouring instances overlap) -> items without repeated seconds: the rows are merged on
    their time and cut where more than `gap` seconds are missing; inside an item a missing
    second is a hole, and so is a temperature outside W3_RANGE."""
    import pandas as pd
    cols = [c for c in W3_VARIABLES if any(c in f.columns for f in frames)]
    merged = pd.concat([f.reindex(columns=cols).astype(np.float32) for f in frames])
    merged = merged[~merged.index.duplicated()].sort_index()
    seconds = merged.index.astype("datetime64[s]").astype("int64").to_numpy()
    values = merged.to_numpy()
    lo, hi = np.array([W3_RANGE.get(W3_VARIABLES[c][0], (-np.inf, np.inf)) for c in cols]).T
    values = np.where((values < lo) | (values > hi), np.nan, values)
    for rows in np.split(np.arange(len(seconds)), np.flatnonzero(np.diff(seconds) > gap) + 1):
        at = seconds[rows] - seconds[rows[0]]
        grid = steps_mean(at, values[rows], int(at[-1]) + 1)
        stamp = pd.Timestamp(int(seconds[rows[0]]), unit="s").strftime("%Y%m%d%H%M%S")
        yield {"id": f"{well}_{stamp}", "start": int(seconds[rows[0]]),
               "channels": [(c, grid[:, j], *W3_VARIABLES[c]) for j, c in enumerate(cols)]}


def petrobras_3w(raw: Path, out: Path) -> None:
    """Pressures, temperatures, choke openings and valve states of 40 offshore oil wells, per
    second, around normal operation and eight kinds of undesirable events (real instances)."""
    if done(out, "petrobras_3w_S"):
        return
    import json
    import pandas as pd
    tree = json.loads(get(f"https://api.github.com/repos/petrobras/3W/git/trees/{W3_COMMIT}?recursive=1"))
    wells = w3_real(e["path"] for e in tree["tree"] if e["type"] == "blob")
    asked = sum(len(v) for v in wells.values())
    if tree.get("truncated") or asked * 5 < W3_INSTANCES * 4:
        raise IOError(f"3W: {asked} real instances listed, {W3_INSTANCES} expected")
    came = 0

    def items():
        nonlocal came
        for well, paths in wells.items():
            frames = []
            for p in paths:
                try:
                    frames.append(pd.read_parquet(fetch(f"https://raw.githubusercontent.com/petrobras/3W/{W3_COMMIT}/{p}",
                                                        raw / "petrobras_3w" / Path(p).parent.name / Path(p).name)))
                    came += 1
                except Exception as e:
                    print(f"3W: {p}: {e!r}", flush=True)
            if frames:
                yield from well_items(well, frames)
        print(f"3W: {came} of {asked} instances of {len(wells)} wells", flush=True)
        if came * 5 < asked * 4:        # raised before emit_items writes anything
            raise IOError(f"3W: {asked - came} of {asked} instances could not be had")

    emit_items(out, "petrobras_3w_S", items(), "S", "industry", "CC-BY-4.0", "https://github.com/petrobras/3W")


# ---------------------------------------------------------------- M100 supercomputer nodes
M100_RECORD = "https://zenodo.org/api/records/7541722"
M100_RACKS = 6          # racks drawn of 49 (one tar of about thirty nodes each)
# kept name -> (pattern of the columns it is the mean of, unit, role). The record holds the
# IPMI sensors of each node and nothing of the plant: fan speeds are tachometer readings.
M100_CHANNELS = {
    "total_power": (r"total_power_avg", "W", "target"), "p0_power": (r"p0_power_avg", "W", "target"),
    "p1_power": (r"p1_power_avg", "W", "target"), "ps0_input_power": (r"ps0_input_power_avg", "W", "past"),
    "ps1_input_power": (r"ps1_input_power_avg", "W", "past"),
    "p0_core_temp": (r"p0_core\d+_temp_avg", "degC", "target"), "p1_core_temp": (r"p1_core\d+_temp_avg", "degC", "target"),
    **{f"gpu{g}_core_temp": (rf"gpu{g}_core_temp_avg", "degC", "target") for g in range(8)},   # numbered 0, 1, 3, 4
    "dimm_temp": (r"dimm\d+_temp_avg", "degC", "past"), "ambient": (r"ambient_avg", "degC", "past"),
    "pcie": (r"pcie_avg", "degC", "past"), "fan_speed": (r"fan\d+_\d+_avg", "RPM", "past"),
}


def m100_racks(keys):
    """The rack archives of the record ("0.tar" ... "48.tar") in the order of their number;
    "other.tar" holds no node."""
    return sorted((k for k in keys if k.endswith(".tar") and Path(k).stem.isdigit()), key=lambda k: int(Path(k).stem))


def m100_columns(names):
    """{kept name: [columns]} for the columns of a node table that a kept channel is made of."""
    kept = {k: [n for n in names if re.fullmatch(pattern, n)] for k, (pattern, _, _) in M100_CHANNELS.items()}
    return {k: v for k, v in kept.items() if v}


def node_items(node: str, frame, step: int = 900):
    """The table of one node (a row per 15 minutes, the mean of each IPMI sensor over the
    period) -> one item: node and processor power, core and GPU temperatures (mean of a
    processor's cores) as targets; power supplies, memory and inlet temperatures, fan speed
    as channels measured alongside."""
    import warnings
    seconds = _seconds(frame["timestamp"], utc=True)
    at = (seconds - seconds.min()) // step
    n = int(at.max()) + 1
    channels = []
    for name, cols in m100_columns(list(frame.columns)).items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)         # the mean of a row without any value
            x = np.nanmean(frame[cols].to_numpy(np.float64), axis=1)
        channels.append((name, steps_mean(at, x, n), *M100_CHANNELS[name][1:]))
    yield {"id": node, "start": int(seconds.min()), "channels": channels}


def m100_nodes(raw: Path, out: Path) -> None:
    """Power and temperatures of the nodes of 6 racks of the Marconi100 supercomputer, as
    15-minute means over 2.5 years (2020-2022)."""
    if done(out, "m100_nodes_15T"):
        return
    import json
    import tarfile
    import pyarrow.parquet as pq
    racks = m100_racks(f["key"] for f in json.loads(get(M100_RECORD))["files"])
    if len(racks) < 40:
        raise IOError(f"M100: {len(racks)} rack archives listed, 49 expected")
    chosen = [racks[i] for i in sorted(np.random.default_rng(SEED).choice(len(racks), M100_RACKS, replace=False))]

    def items():
        for rack in chosen:
            path = fetch(f"{M100_RECORD}/files/{rack}/content", raw / "m100" / rack, timeout=3600)
            with tarfile.open(path) as tar:
                for member in sorted((m for m in tar.getmembers() if m.name.endswith(".parquet")), key=lambda m: m.name):
                    table = pq.ParquetFile(io.BytesIO(tar.extractfile(member).read()))
                    cols = ["timestamp"] + sum(m100_columns(table.schema_arrow.names).values(), [])
                    yield from node_items(f"rack{Path(rack).stem}_node{Path(member.name).stem}",
                                          table.read(columns=cols).to_pandas())

    emit_items(out, "m100_nodes_15T", items(), "15T", "cloud", "CC-BY-4.0", "https://zenodo.org/records/7541722")


FETCHERS = {f.__name__: f for f in (mars_express, esa_anomaly, causal_chambers, greenhouse_challenge, comma_steering,
                                    vitaldb, t1d_hupa_ucm, t1d_azt1d, t1d_uom, petrobras_3w, m100_nodes)}
