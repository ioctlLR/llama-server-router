import glob
import os
import time
from typing import Any, TypedDict, cast

try:
    import pynvml
except ImportError:
    pynvml = None

WINDOW_SECONDS = 7200  # 2 hours
FLUSH_INTERVAL = 10.0  # flush every 10s for higher resolution


class GpuSnapshot(TypedDict):
    """One GPU's JSON-serializable history, as returned to the dashboard."""
    index: int
    name: str
    total_vram_mb: float
    power_limit_w: float
    util_history: list[tuple[float, float]]
    vram_history: list[tuple[float, float]]
    temp_history: list[tuple[float, float]]
    power_history: list[tuple[float, float]]


class GPUMonitor:
    """
    Samples every NVIDIA GPU's utilization, VRAM, temperature, and power draw
    once per second, keeping a rolling per-GPU window

    Detects all devices via NVML at startup and, for each, buffers per-second
    samples and flushes their maxima every FLUSH_INTERVAL to keep history compact.
    All GPUs flush on one shared cadence so their timestamps stay aligned.
    Temp/power reads are optional per device, so an unsupported sensor leaves
    that history empty.
    """

    def __init__(self):
        if pynvml is None:
            raise RuntimeError("pynvml is not installed")
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        if count == 0:
            raise RuntimeError("no NVIDIA GPUs detected")
        # One state dict per GPU. The _samples lists buffer the current interval.
        self.gpus: list[dict[str, Any]] = []
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            # Name is cosmetic, so never let a pynvml quirk abort the whole monitor.
            try:
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):  # older pynvml returns bytes
                    name = name.decode()
            except Exception:
                name = f"GPU {i}"
            try:
                power_limit_w = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0
            except Exception:
                power_limit_w = 0.0
            self.gpus.append({
                "index": i,
                "handle": handle,
                "name": name,
                "total_vram_mb": int(pynvml.nvmlDeviceGetMemoryInfo(handle).total) / (1024 ** 2),
                "power_limit_w": power_limit_w,
                "util_history": [],   # (unix_ts, percent)
                "vram_history": [],   # (unix_ts, used_mb)
                "temp_history": [],   # (unix_ts, deg_c)
                "power_history": [],  # (unix_ts, watts)
                "_util_samples": [],
                "_vram_samples": [],
                "_temp_samples": [],
                "_power_samples": [],
            })
        self.cpu = _cpu_entry()
        self._last_flush_time: float = time.time()

    @property
    def gpu_count(self) -> int:
        """Returns the number of detected GPUs."""
        return len(self.gpus)

    def poll(self):
        """
        Records one util/VRAM/temp/power sample per GPU, flushing maxima on the interval

        Called every 1s from a background thread; on flush each GPU appends its
        window maxima and drops history older than WINDOW_SECONDS
        """
        self._sample()
        _sample_cpu(self.cpu)

        now = time.time()
        if now - self._last_flush_time >= FLUSH_INTERVAL:
            cutoff = now - WINDOW_SECONDS
            for g in [*self.gpus, self.cpu]:
                for metric in ("util", "vram", "temp", "power"):
                    samples = g[f"_{metric}_samples"]
                    if samples:
                        g[f"{metric}_history"].append((now, round(max(samples), 1)))
                        samples.clear()
                    g[f"{metric}_history"] = [(t, v) for t, v in g[f"{metric}_history"] if t > cutoff]
            self._last_flush_time = now

    def _sample(self):
        """Appends one util/VRAM/temp/power reading per GPU to its sample buffers."""
        assert pynvml is not None  # GPUMonitor is only constructed when pynvml imported
        for g in self.gpus:
            util = pynvml.nvmlDeviceGetUtilizationRates(g["handle"])
            mem = pynvml.nvmlDeviceGetMemoryInfo(g["handle"])
            g["_util_samples"].append(util.gpu)
            g["_vram_samples"].append(int(mem.used) / (1024 ** 2))
            try:
                g["_temp_samples"].append(pynvml.nvmlDeviceGetTemperature(g["handle"], pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                pass  # sensor unsupported on this device
            try:
                g["_power_samples"].append(pynvml.nvmlDeviceGetPowerUsage(g["handle"]) / 1000.0)
            except Exception:
                pass

    def snapshot(self) -> list[GpuSnapshot]:
        """
        Returns the JSON-serializable per-GPU histories for the API

        Returns:
            list[GpuSnapshot]: one entry per GPU with index, name, total_vram_mb,
                power_limit_w, and the rolling windows (NVML handles omitted)
        """
        # self.gpus holds dynamic NVML-derived values, so widen before the cast.
        return [
            cast(GpuSnapshot, cast(object, {
                "index": g["index"],
                "name": g["name"],
                "total_vram_mb": g["total_vram_mb"],
                "power_limit_w": g["power_limit_w"],
                "util_history": g["util_history"],
                "vram_history": g["vram_history"],
                "temp_history": g["temp_history"],
                "power_history": g["power_history"],
            }))
            for g in self.gpus
        ]

    def cpu_snapshot(self) -> dict[str, Any]:
        """Returns the CPU's name and util/temp/power histories, shaped like a GpuSnapshot's."""
        return {k: self.cpu[k] for k in ("name", "util_history", "temp_history", "power_history")}


def _cpu_entry() -> dict[str, Any]:
    """
    Finds the CPU's sensors: /proc/stat for utilization, the k10temp/coretemp
    hwmon (Tctl / package) for temperature, RAPL package energy for power

    A sensor that is missing or unreadable is left None, so its history stays empty.
    """
    name = "CPU"
    try:
        with open("/proc/cpuinfo") as f:
            name = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), name)
    except OSError:
        pass
    temp_path = None
    for hwmon in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        if _read_sysfs(os.path.join(hwmon, "name")) in ("k10temp", "coretemp"):
            labels = {
                _read_sysfs(lbl): lbl.removesuffix("_label") + "_input"
                for lbl in glob.glob(os.path.join(hwmon, "temp*_label"))
            }
            temp_path = labels.get("Tctl") or labels.get("Package id 0") or os.path.join(hwmon, "temp1_input")
            break
    rapl = "/sys/class/powercap/intel-rapl:0"  # package 0; AMD's RAPL is listed under the same name
    energy_path = os.path.join(rapl, "energy_uj")
    return {
        "name": name,
        "temp_path": temp_path,
        "energy_path": energy_path if _read_sysfs_int(energy_path) is not None else None,
        "energy_range": _read_sysfs_int(os.path.join(rapl, "max_energy_range_uj")) or 0,
        "_prev_stat": None,     # (idle, total) jiffies
        "_prev_energy": None,   # (monotonic_s, uj)
        **{f"{m}_history": [] for m in ("util", "vram", "temp", "power")},
        **{f"_{m}_samples": [] for m in ("util", "vram", "temp", "power")},
    }


def _sample_cpu(c: dict[str, Any]):
    """Appends one CPU util/temp/power reading; util and power are deltas, so the first call only primes them."""
    try:
        with open("/proc/stat") as f:
            jiffies = [int(x) for x in f.readline().split()[1:9]]  # guest time is already in user/nice
        idle, total = jiffies[3] + jiffies[4], sum(jiffies)
        prev = c["_prev_stat"]
        if prev and total > prev[1]:
            c["_util_samples"].append(100.0 * (1 - (idle - prev[0]) / (total - prev[1])))
        c["_prev_stat"] = (idle, total)
    except (OSError, ValueError, IndexError):
        pass
    temp = _read_sysfs_int(c["temp_path"]) if c["temp_path"] else None
    if temp is not None:
        c["_temp_samples"].append(temp / 1000.0)
    energy = _read_sysfs_int(c["energy_path"]) if c["energy_path"] else None
    if energy is not None:
        now = time.monotonic()
        prev = c["_prev_energy"]
        if prev and now > prev[0]:
            delta = energy - prev[1]
            if delta < 0:  # the counter wrapped
                delta += c["energy_range"]
            if delta >= 0:
                c["_power_samples"].append(delta / 1e6 / (now - prev[0]))
        c["_prev_energy"] = (now, energy)


def _read_sysfs(path: str) -> str | None:
    """Returns a sysfs attribute's stripped contents, or None if it is missing or unreadable."""
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _read_sysfs_int(path: str) -> int | None:
    """Returns a sysfs attribute parsed as an int, or None if missing or not numeric."""
    raw = _read_sysfs(path)
    try:
        return int(raw) if raw is not None else None
    except ValueError:
        return None


def _amd_marketing_name(device_id: str, revision: str) -> str | None:
    """
    Looks up a GPU's marketing name the way Mesa and amd-smi do

    libdrm's amdgpu.ids is keyed by device id and revision and gives the retail
    name ("AMD Radeon AI PRO R9700"), but it does not list every APU. Those fall
    back to pci.ids, whose entries read "Codename [Product]" and become
    "AMD Product (Codename)".

    Args:
        device_id (str) : The PCI device id, e.g. "7551"
        revision (str)  : The PCI revision, e.g. "c0"

    Returns:
        The name, or None when neither database knows the device
    """
    for path in ("/usr/share/libdrm/amdgpu.ids", "/opt/amdgpu/share/libdrm/amdgpu.ids"):
        try:
            with open(path) as f:
                for line in f:
                    parts = [p.strip() for p in line.split(",", 2)]
                    if len(parts) == 3 and parts[0].lower() == device_id and parts[1].lower() == revision:
                        return parts[2]
        except OSError:
            continue
    for path in ("/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids"):
        try:
            with open(path, errors="replace") as f:
                in_amd = False
                for line in f:
                    if not line.startswith("\t"):
                        in_amd = line.startswith("1002 ")
                    elif in_amd and not line.startswith("\t\t") and line[1:5].lower() == device_id:
                        desc = line[5:].strip()
                        if "[" in desc and desc.endswith("]"):
                            codename, product = desc[:-1].split("[", 1)
                            return f"AMD {product} ({codename.strip()})"
                        return f"AMD {desc}"
        except OSError:
            continue
    return None


class AMDGPUMonitor(GPUMonitor):
    """
    GPUMonitor for AMD GPUs, read from the amdgpu driver's sysfs attributes

    Needs no library: every metric is a file under /sys/class/drm/cardN/device.
    GPUs are indexed in PCI address order, which on a typical desktop puts the
    discrete card(s) before the CPU's integrated GPU.

    An integrated GPU (no mem_info_vram_vendor, since it has no VRAM chips of
    its own) reports its BIOS carve-out plus the system RAM it has mapped (GTT)
    as its memory, since the carve-out alone is only a fraction of what it
    uses. Power is only reported for boards with a power cap: integrated GPUs
    expose a PPT sensor that reads milliwatts on desktop parts, which would
    chart as noise.
    """

    def __init__(self):
        cards: list[tuple[str, str]] = []
        for card in glob.glob("/sys/class/drm/card[0-9]*"):
            dev = os.path.join(card, "device")
            if os.path.basename(card).isalnum() and os.path.basename(os.path.realpath(os.path.join(dev, "driver"))) == "amdgpu":
                cards.append((os.path.basename(os.path.realpath(dev)), dev))
        if not cards:
            raise RuntimeError("no amdgpu devices detected")
        self.gpus = []
        for i, (pci_slot, dev) in enumerate(sorted(cards)):
            device_id = (_read_sysfs(os.path.join(dev, "device")) or "").removeprefix("0x").lower()
            revision = (_read_sysfs(os.path.join(dev, "revision")) or "").removeprefix("0x").lower()
            integrated = not os.path.exists(os.path.join(dev, "mem_info_vram_vendor"))
            hwmon = next(iter(sorted(glob.glob(os.path.join(dev, "hwmon", "hwmon*")))), None)
            # Junction is the hotspot the card throttles on; integrated GPUs only have edge.
            temp_path = None
            if hwmon:
                labels = {
                    _read_sysfs(lbl): lbl.removesuffix("_label") + "_input"
                    for lbl in glob.glob(os.path.join(hwmon, "temp*_label"))
                }
                temp_path = labels.get("junction") or labels.get("edge")
            power_cap = _read_sysfs_int(os.path.join(hwmon, "power1_cap")) if hwmon else None
            power_path = None
            if hwmon and power_cap:
                for name in ("power1_average", "power1_input"):
                    if os.path.exists(os.path.join(hwmon, name)):
                        power_path = os.path.join(hwmon, name)
                        break
            mem_files = ["mem_info_vram_used"] + (["mem_info_gtt_used"] if integrated else [])
            total_files = ["mem_info_vram_total"] + (["mem_info_gtt_total"] if integrated else [])
            total = sum(_read_sysfs_int(os.path.join(dev, f)) or 0 for f in total_files)
            self.gpus.append({
                "index": i,
                "name": _amd_marketing_name(device_id, revision) or f"AMD GPU {pci_slot}",
                "busy_path": os.path.join(dev, "gpu_busy_percent"),
                "mem_paths": [os.path.join(dev, f) for f in mem_files],
                "temp_path": temp_path,
                "power_path": power_path,
                "total_vram_mb": total / (1024 ** 2),
                "power_limit_w": (power_cap or 0) / 1e6,
                "util_history": [],
                "vram_history": [],
                "temp_history": [],
                "power_history": [],
                "_util_samples": [],
                "_vram_samples": [],
                "_temp_samples": [],
                "_power_samples": [],
            })
        self.cpu = _cpu_entry()
        self._last_flush_time = time.time()

    def _sample(self):
        """Appends one util/memory/temp/power reading per GPU; a missing sensor is skipped."""
        for g in self.gpus:
            busy = _read_sysfs_int(g["busy_path"])
            if busy is not None:
                g["_util_samples"].append(busy)
            mem = [_read_sysfs_int(p) for p in g["mem_paths"]]
            if all(m is not None for m in mem):
                g["_vram_samples"].append(sum(cast(list[int], mem)) / (1024 ** 2))
            temp = _read_sysfs_int(g["temp_path"]) if g["temp_path"] else None
            if temp is not None:
                g["_temp_samples"].append(temp / 1000.0)  # millidegrees
            power = _read_sysfs_int(g["power_path"]) if g["power_path"] else None
            if power is not None:
                g["_power_samples"].append(power / 1e6)  # microwatts


class StatusTimeline:
    """
    Records per-GPU router status changes over a rolling window

    Keeps one independent timeline per GPU index. For each GPU it only appends
    when that GPU's status actually changes, dropping entries older than
    WINDOW_SECONDS on each change.
    """

    def __init__(self):
        self.entries: dict[int, list[tuple[float, str]]] = {}  # gpu -> [(unix_ts, status_value), ...]
        self._last_status: dict[int, str] = {}

    def record(self, statuses: dict[int, str]):
        """
        Appends an entry per GPU whose status differs from its previous value

        Args:
            statuses (dict[int, str]): The current {gpu_index: status_value} map
        """
        now = time.time()
        cutoff = now - WINDOW_SECONDS
        for gpu, status_value in statuses.items():
            if status_value != self._last_status.get(gpu):
                lane = self.entries.setdefault(gpu, [])
                lane.append((now, status_value))
                self._last_status[gpu] = status_value
                self.entries[gpu] = [(t, s) for t, s in lane if t > cutoff]
