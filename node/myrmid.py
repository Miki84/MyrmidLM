#!/usr/bin/env python3
"""myrmid: a Linux PC (with its GPUs) in a MyrmidLM cluster of PCs and phones.

  myrmid detect               devices, free memory, bandwidth
  myrmid worker               lend this PC's GPU(s) to a master
  myrmid serve -m model.gguf  run a model here, optionally with
                              phones (or other PCs) as workers, and
                              serve it as an OpenAI-compatible API
  myrmid scan                 list workers and servers on the LAN
  myrmid update               versions and the cluster-wide update

Workers advertise themselves exactly like worker phones do
(_privatelm._tcp, TXT ram/bw/model/id/v), so the app's "Scan nearby" finds a
PC like any other phone. The service types, the privatelm:// QR codes and
the ids keep their PrivateLM names: they are the protocol the app (and
phones running older builds) speak, MyrmidLM is a fork of PrivateLM. Phones and PC must run the same llama.cpp RPC
protocol (rpc12); build.sh builds the commit the app vendors.

The RPC protocol has no authentication: run workers only on a network you
trust (home LAN, or a VPN such as NetBird/WireGuard with --host set to the
VPN address).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

RPC_VERSION = "rpc12"
WORKER_TYPE = "_privatelm._tcp.local."
SERVER_TYPE = "_privatelm-api._tcp.local."
HOST_TYPE = "_privatelm-host._tcp.local."  # PCs that load whole models for a master's router
DEFAULT_RPC_PORT = 50052
DEFAULT_API_PORT = 8080

BIN_DIR = Path(os.environ.get("MYRMID_BIN") or os.environ.get("PRIVATELM_NODE_BIN") or Path(__file__).resolve().parent)


def _data_dir(base: Path) -> Path:
    """base/myrmid. Before the rename this was base/privatelm-node: move it
    over (keys, calibration, model choice), or keep using it if that fails."""
    new, old = base / "myrmid", base / "privatelm-node"
    if not new.exists() and old.is_dir():
        try:
            old.rename(new)
        except OSError:
            return old
    return new


def env(name: str, default: Optional[str] = None) -> Optional[str]:
    """MYRMID_<name>, or the PRIVATELM_<name> it was called before."""
    return os.environ.get(f"MYRMID_{name}") or os.environ.get(f"PRIVATELM_{name}") or default


CACHE_DIR = _data_dir(Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")))
CONFIG_DIR = _data_dir(Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")))
RUN_DIR = env("RUN_DIR", "/run/myrmid")  # RuntimeDirectory of the services: requests to the root helpers

# Share of a device's free memory the planner may fill. Phones: the same
# 0.75 the app uses for workers. GPUs keep room for the KV cache and
# compute buffers; the host keeps room for the OS and llama-server.
GPU_SHARE = 0.95  # of free VRAM; GPU_RESERVE_MB comes off on top
PHONE_SHARE = 0.75
PC_RAM_SHARE = 0.9  # of what a PC RAM worker offers (already minus its reserve)
HOST_SHARE = 0.9
UNKNOWN_PHONE_SPEED = 4.0  # GB/s, as in the app
# Phones measure their memory bandwidth with a copy loop, but llama.cpp on a
# phone CPU is held back by compute and thermal throttling long before that:
# a phone reaching about half of it is typical. Without this a phone looks
# faster than a laptop and gets the whole model.
PHONE_SPEED_FACTOR = 0.5


def log(msg: str) -> None:
    print(f"[myrmid] {msg}", file=sys.stderr, flush=True)


PLAN_FAILED = 2  # the model doesn't fit: restarting won't help (systemd: RestartPreventExitStatus=2)


class PlanTooBig(Exception):
    pass


def die(msg: str, code: int = 1) -> "NoReturn":  # type: ignore[name-defined]
    log(msg)
    sys.exit(code)


def find_bin(name: str) -> str:
    for cand in (BIN_DIR / name, BIN_DIR.parent / "build" / "bin" / name):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    die(f"{name} not found next to myrmid or in PATH. Run build.sh first.")


# ── Devices ──────────────────────────────────────────────────────────────────


@dataclass
class Device:
    name: str
    description: str
    backend: str
    type: str
    free_mb: int
    total_mb: int
    bandwidth: float
    device_id: str = ""

    @property
    def is_gpu(self) -> bool:
        return self.type in ("gpu", "igpu")


# GPUs this PC keeps for something else (a host's embedding model): the planner
# leaves them out, and llama-server gets --device without them.
RESERVED_GPUS: set[str] = set()


def usable_gpus(devices: list[Device], include_reserved: bool = False) -> list[Device]:
    """The GPUs llama.cpp would use, the same way it picks them: each card
    once (a card seen by CUDA and Vulkan, or ROCm and Vulkan, has one PCI ID;
    the first backend wins), and integrated GPUs only without a dedicated
    one. Reserved GPUs (RESERVED_GPUS) are left out unless asked for."""
    if not include_reserved and RESERVED_GPUS:
        # the reserved card also under its other backend (CUDA0 and its Vulkan twin share one PCI ID)
        ids = {d.device_id for d in devices if d.name in RESERVED_GPUS and d.device_id}
        devices = [d for d in devices if d.name not in RESERVED_GPUS and not (d.device_id and d.device_id in ids)]
    gpus: list[Device] = []
    for d in devices:
        if d.type != "gpu":
            continue
        if d.device_id and any(g.device_id == d.device_id for g in gpus):
            continue
        gpus.append(d)
    if gpus:
        return gpus
    igpus = [d for d in devices if d.type == "igpu"]
    return [d for d in igpus if d.backend == igpus[0].backend] if igpus else []


def probe(bench: bool = True, refresh: bool = False) -> list[Device]:
    """Local devices. Bandwidth is measured once and cached; free memory is
    re-read every time."""
    cache = CACHE_DIR / "probe.json"
    cached: dict[str, float] = {}
    if cache.exists() and not refresh:
        try:
            cached = {d["name"]: d["bandwidth_gbps"] for d in json.loads(cache.read_text())["devices"]}
        except (ValueError, KeyError):
            cached = {}
    need_bench = bench and (refresh or not cached)
    args = [find_bin("myrmid-probe")] + ([] if need_bench else ["--no-bench"])
    if need_bench:
        log("Measuring memory bandwidth of each device (a few seconds)...")
    out = subprocess.run(args, check=True, capture_output=True, text=True).stdout
    data = json.loads(out)
    if need_bench:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(out)
    devices = []
    for d in data["devices"]:
        bw = d["bandwidth_gbps"] if need_bench else cached.get(d["name"], d["bandwidth_gbps"])
        devices.append(Device(d["name"], d["description"], d["backend"], d["type"],
                              d["free_mb"], d["total_mb"], bw, d.get("device_id", "")))
    return devices


def host_available_mb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def machine_id() -> str:
    """This PC's lasting worker ID (the app finds a worker again by it when
    its IP changes). MYRMID_MACHINE_ID sets one, e.g. for cloned VMs that
    share /etc/machine-id."""
    if env("MACHINE_ID"):
        return env("MACHINE_ID")
    for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            raw = Path(p).read_text().strip()
            if raw:
                return hashlib.sha1(f"privatelm:{raw}".encode()).hexdigest()[:16]
        except OSError:
            continue
    path = CONFIG_DIR / "id"
    if not path.exists():
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(8))
    return path.read_text().strip()


def lan_address() -> str:
    """The address other devices reach this PC at: its fastest link into
    the LAN (cable before Wi-Fi, see best_link)."""
    try:
        return best_address()
    except Exception:  # noqa: BLE001 - odd interfaces: the default route still works
        return _default_route_address()


def _default_route_address() -> str:
    """The address of the default route's interface."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))  # no packet is sent
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# ── Network: the fastest connection ─────────────────────────────────────────
#
# A PC with cable and Wi-Fi announces the address of its fastest link:
# wired before Wi-Fi, the faster wired one first, but only links into the
# same network as the default route (a second cable to a NAS is no way for
# the master to reach it). A watcher checks every 20 s; when the best link
# changes (cable plugged in or pulled), the mDNS announcements move to the
# new address and the master re-plans onto it.

VIRTUAL_IFACE = re.compile(r"^(lo|docker|br-|virbr|veth|vnet|tun|tap|wg|wt\d|tailscale|zt|ham|vmnet|vboxnet|"
                           r"cni|flannel|cali|kube|lxc|lxd|incus|podman)")
NET_WATCH_S = 20
NET_STATE: dict = {"address": "", "link": ""}  # what this PC announces now, for status pages


def _ifreq_ip(sock, name: str, req: int) -> Optional[str]:
    import fcntl

    try:
        return socket.inet_ntoa(fcntl.ioctl(sock.fileno(), req, struct.pack("256s", name[:15].encode()))[20:24])
    except OSError:
        return None


def local_links() -> list[dict]:
    """IPv4 links that are up: address, interface, wired or Wi-Fi, speed."""
    import ipaddress

    out = []
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for _i, name in socket.if_nameindex():
            if VIRTUAL_IFACE.match(name):
                continue
            base = Path(f"/sys/class/net/{name}")
            if _read(base / "operstate").strip() not in ("up", "unknown") or _read(base / "carrier").strip() == "0":
                continue
            ip = _ifreq_ip(s, name, 0x8915)  # SIOCGIFADDR
            mask = _ifreq_ip(s, name, 0x891B)  # SIOCGIFNETMASK
            if not ip or ip.startswith("127."):
                continue
            wifi = (base / "wireless").exists() or (base / "phy80211").exists()
            try:
                speed = max(0, int(_read(base / "speed").strip() or 0)) if not wifi else 0
            except ValueError:
                speed = 0
            net = ipaddress.ip_network(f"{ip}/{mask or '255.255.255.0'}", strict=False)
            out.append({"ip": ip, "iface": name, "kind": "wifi" if wifi else "wired", "speed": speed, "net": net})
    finally:
        s.close()
    return out


def link_label(link: Optional[dict]) -> str:
    if not link:
        return ""
    if link["kind"] == "wifi":
        return f"WLAN ({link['iface']})"
    sp = link["speed"]
    return f"Kabel ({link['iface']}" + (f", {sp // 1000} Gbit/s)" if sp >= 1000 else f", {sp} Mbit/s)" if sp else ")")


def best_link() -> Optional[dict]:
    """The fastest link into the default route's network."""
    import ipaddress

    links = local_links()
    default = _default_route_address()
    if not links:
        return None
    dnet = next((ln["net"] for ln in links if ln["ip"] == default), None)
    same = [ln for ln in links if dnet is None or ipaddress.ip_address(ln["ip"]) in dnet] or links
    return max(same, key=lambda ln: (ln["kind"] == "wired", ln["speed"], ln["ip"] == default))


def best_address() -> str:
    ln = best_link()
    return ln["ip"] if ln else _default_route_address()


def all_lan_addresses() -> list[str]:
    """Every address of this PC in its LAN (for firewalls on the workers)."""
    import ipaddress

    links = local_links()
    default = _default_route_address()
    dnet = next((ln["net"] for ln in links if ln["ip"] == default), None)
    return [ln["ip"] for ln in links if dnet is None or ipaddress.ip_address(ln["ip"]) in dnet]


class NetWatch:
    """Moves this PC's mDNS announcements to its fastest link when that changes."""

    def __init__(self, advs: list, fixed: bool, on_change=None):
        self.advs, self.fixed, self.on_change = advs, fixed, on_change
        ln = best_link()
        NET_STATE.update(address=ln["ip"] if ln else _default_route_address(), link=link_label(ln))

    def start(self) -> None:
        import threading

        if self.fixed:  # --advertise-ip or --host set: the user chose the address
            return
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self) -> None:
        while True:
            time.sleep(NET_WATCH_S)
            try:
                ln = best_link()
            except Exception:  # noqa: BLE001 - try again next round
                continue
            if not ln or ln["ip"] == NET_STATE["address"]:
                continue
            old = f"{NET_STATE['address']} ({NET_STATE['link'] or '?'})"
            NET_STATE.update(address=ln["ip"], link=link_label(ln))
            log(f"Network: now {ln['ip']} over {NET_STATE['link']} (was {old}); moving the announcements")
            mac, bcast = iface_info(ln["ip"])
            for adv in self.advs:
                txt = dict(adv.txt, link=ln["kind"])
                if mac:  # Wake-on-LAN needs the wired card's MAC
                    txt.update(mac=mac, bcast=bcast)
                adv.move(ln["ip"], txt)
            if self.on_change:
                self.on_change(ln["ip"])


# ── mDNS ─────────────────────────────────────────────────────────────────────


class Advertiser:
    """Registers one DNS-SD service via python-zeroconf, or avahi-publish."""

    def __init__(self, service_type: str, name: str, port: int, txt: dict[str, str], address: str):
        self.service_type, self.name, self.port = service_type, name, port
        self.txt, self.address = txt, address
        self._zc = self._info = self._proc = None

    def start(self) -> bool:
        try:
            from zeroconf import ServiceInfo, Zeroconf  # type: ignore

            self._info = ServiceInfo(
                self.service_type,
                f"{self.name}.{self.service_type}",
                addresses=[socket.inet_aton(self.address)],
                port=self.port,
                properties=self.txt,
                server=f"{socket.gethostname()}.local.",
            )
            self._zc = Zeroconf(interfaces=[self.address])
            self._zc.register_service(self._info, allow_name_change=True)
            return True
        except ImportError:
            pass
        avahi = shutil.which("avahi-publish-service") or shutil.which("avahi-publish")
        if avahi:
            stype = self.service_type.replace(".local.", "").rstrip(".")
            cmd = [avahi] + ([] if avahi.endswith("-service") else ["-s"])
            cmd += [self.name, stype, str(self.port)] + [f"{k}={v}" for k, v in self.txt.items()]
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        log("No mDNS: install python3-zeroconf (or avahi-utils). Pair by QR code or IP instead.")
        return False

    def stop(self) -> None:
        if self._zc and self._info:
            try:
                self._zc.unregister_service(self._info)
            finally:
                self._zc.close()
        if self._proc:
            self._proc.terminate()
        self._zc = self._info = self._proc = None

    def move(self, address: str, txt: Optional[dict] = None) -> None:
        """Announces the service on another address (and TXT) from now on."""
        try:
            self.stop()
        except Exception:  # noqa: BLE001 - the old interface may be gone already
            self._zc = self._info = self._proc = None
        self.address = address
        if txt is not None:
            self.txt = txt
        self.start()


@dataclass
class Peer:
    kind: str  # "worker" or "server"
    name: str
    host: str
    port: int
    txt: dict[str, str] = field(default_factory=dict)

    @property
    def endpoint(self) -> str:
        return f"{self.host}:{self.port}"

    @property
    def ram_mb(self) -> Optional[int]:
        v = self.txt.get("ram")
        return int(v) if v and v.isdigit() else None

    @property
    def bandwidth(self) -> Optional[float]:
        try:
            return float(self.txt["bw"])
        except (KeyError, ValueError):
            return None

    @property
    def is_gpu(self) -> bool:
        return self.txt.get("kind") == "gpu"


def scan(timeout: float = 4.0) -> list[Peer]:
    try:
        from zeroconf import ServiceBrowser, Zeroconf  # type: ignore
    except ImportError:
        return _scan_avahi()

    found: dict[tuple[str, str], Peer] = {}
    zc = Zeroconf()

    class Listener:
        def add_service(self, zc_, type_, name):
            info = zc_.get_service_info(type_, name, timeout=2000)
            if not info:
                return
            addrs = [a for a in info.parsed_addresses() if ":" not in a]
            if not addrs:
                return
            txt = {k.decode(): (v.decode() if v else "") for k, v in info.properties.items()}
            kind = {SERVER_TYPE: "server", HOST_TYPE: "host"}.get(type_, "worker")
            found[(kind, name)] = Peer(kind, name.split("." + type_)[0], addrs[0], info.port, txt)

        def update_service(self, *a):
            pass

        def remove_service(self, *a):
            pass

    browsers = [ServiceBrowser(zc, t, Listener()) for t in (WORKER_TYPE, SERVER_TYPE, HOST_TYPE)]
    try:
        time.sleep(timeout)
    finally:
        for b in browsers:
            b.cancel()
        zc.close()
    return sorted(found.values(), key=lambda p: (p.kind, p.name))


def _scan_avahi() -> list[Peer]:
    if not shutil.which("avahi-browse"):
        die("Scanning needs python3-zeroconf or avahi-utils.")
    peers = []
    for stype, kind in (("_privatelm._tcp", "worker"), ("_privatelm-api._tcp", "server"),
                        ("_privatelm-host._tcp", "host")):
        out = subprocess.run(["avahi-browse", "-rpt", stype], capture_output=True, text=True).stdout
        for line in out.splitlines():
            f = line.split(";")
            if len(f) < 10 or f[0] != "=" or f[2] != "IPv4":
                continue
            txt = dict(re.findall(r'"([^"=]+)=([^"]*)"', f[9]))
            peers.append(Peer(kind, f[3].replace("\\032", " "), f[7], int(f[8]), txt))
    return peers


def worker_qr(host: str, port: int, name: str, ram: int, bw: float, wid: str, kind: str) -> str:
    from urllib.parse import urlencode

    q = urlencode({"host": host, "port": port, "name": name, "ram": ram, "bw": f"{bw:.1f}",
                   "id": wid, "kind": kind, "v": RPC_VERSION})
    return f"privatelm://worker?{q}"


def show_qr(data: str) -> None:
    print(f"\nPairing code (Phone cluster > Add worker > Scan QR):\n  {data}\n")
    try:
        import qrcode  # type: ignore

        qr = qrcode.QRCode(border=1)
        qr.add_data(data)
        qr.print_ascii(invert=True)
    except ImportError:
        if shutil.which("qrencode"):
            subprocess.run(["qrencode", "-t", "ANSIUTF8", data])
        else:
            print("  (pip install qrcode, or apt install qrencode, to show it as a QR code)")


# ── GGUF ─────────────────────────────────────────────────────────────────────


@dataclass
class ModelInfo:
    n_layer: int
    n_embd: int
    n_vocab: int
    layer_mb: float   # weights of one transformer block
    kv_layer_mb: float  # KV cache of one block at the chosen context
    output_mb: float  # output head (or tied token embedding)
    size_mb: float
    embd_mb: float = 0.0  # token embedding: always in this PC's RAM
    tied: bool = False  # output head shares the token embedding
    n_expert: int = 0  # MoE: experts per layer
    n_expert_used: int = 0  # MoE: experts that run per token
    expert_mb: float = 0.0  # MoE: all experts of one layer
    n_nextn: int = 0  # MTP: draft layers at the end of the model
    n_ctx_train: int = 0  # the context the model was trained for (0: unknown)
    arch: str = ""
    ple_mb: float = 0.0  # per-layer n-gram embedding table (Qwen3.8-Flash-Next): read from RAM or SSD, never on a GPU

    def per_layer_mb(self) -> float:
        """Memory per layer: all weights plus KV cache."""
        return self.layer_mb + self.kv_layer_mb

    @property
    def is_moe(self) -> bool:
        return self.n_expert > 1 and self.expert_mb > 0

    def read_mb(self) -> float:
        """Weights read per layer and token: an MoE layer only reads the
        experts that run, which is why experts in RAM are cheap."""
        if not self.is_moe:
            return self.layer_mb
        used = max(1, self.n_expert_used) / self.n_expert
        return self.layer_mb - self.expert_mb + self.expert_mb * used


KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}  # bytes per cached value


def kv_flags(kv: Optional[str]) -> list[str]:
    """llama-server options for a quantized KV cache (needs flash attention)."""
    if not kv or kv == "f16" or kv not in KV_BYTES:
        return []
    return ["-ctk", kv, "-ctv", kv, "-fa", "on"]


PLE_TENSORS = r"per_layer_token_embd|ple_ngram"  # Qwen3.8-Flash-Next's n-gram table: kept off the GPUs


def gguf_shards(path: str) -> list[str]:
    """All files of a split GGUF (name-00001-of-00003.gguf), else just path."""
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(3))
    files = [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, n + 1)]
    return [f for f in files if os.path.isfile(f)] or [path]


def gguf_info(path: str, ctx: int, kv_type: Optional[str] = "f16") -> ModelInfo:
    """Layer count, sizes and KV cache size from the GGUF header and tensor
    table (tensor sizes are exact: taken from the data offsets). A split
    model is read from all its files: big ones put most layers in the others."""
    sizes: dict[str, int] = {}
    kv: dict = {}
    for i, shard in enumerate(gguf_shards(path)):
        skv, shard_sizes = _gguf_read(shard)
        if i == 0:
            kv = skv
        sizes.update(shard_sizes)
    file_size = sum(os.path.getsize(x) for x in gguf_shards(path))
    return _gguf_model(kv, sizes, file_size, ctx, kv_type)


def _gguf_read(path: str) -> tuple[dict, dict[str, int]]:
    """Metadata and tensor sizes (bytes) of one GGUF file."""
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            die(f"{path} is not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version < 2:
            die("GGUF v1 files are not supported")

        def read_str() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def read_val(t: int):
            if t in scalar:
                fmt = "<" + scalar[t]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if t == 8:
                return read_str()
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et in scalar and n <= 1024:  # small ones (per-layer settings) with their values
                    fmt = f"<{n}{scalar[et]}"
                    return ("array", n, struct.unpack(fmt, f.read(struct.calcsize(fmt))))
                if et in scalar:
                    f.seek(struct.calcsize("<" + scalar[et]) * n, 1)
                else:
                    for _ in range(n):
                        read_val(et)
                return ("array", n)
            die(f"Unknown GGUF value type {t}")

        kv: dict = {}
        for _ in range(n_kv):
            key = read_str()
            (t,) = struct.unpack("<I", f.read(4))
            kv[key] = read_val(t)

        tensors = []
        for _ in range(n_tensors):
            name = read_str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            _ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append((offset, name, dims))
        align = kv.get("general.alignment", 32) or 32
        data_start = (f.tell() + align - 1) // align * align

    tensors.sort()
    sizes: dict[str, int] = {}
    for i, (off, name, dims) in enumerate(tensors):
        nxt = tensors[i + 1][0] if i + 1 < len(tensors) else file_size - data_start
        sizes[name] = nxt - off
    return kv, sizes


SWA_PATTERN = {"muse-glimmer": 4, "muse-spark": 4, "gemma3": 6, "gemma2": 2}  # llama.cpp's default when the GGUF has none


def _per_layer(v, n_layer: int) -> list:
    """A per-layer setting (one number or an array) as a list of n_layer ints."""
    if isinstance(v, tuple) and len(v) == 3:
        vals = [int(x) for x in v[2]]
        return (vals + [vals[-1]] * n_layer)[:n_layer] if vals else []
    return [int(v)] * n_layer if isinstance(v, (int, float)) and not isinstance(v, bool) else []


def _swa_layers(kv: dict, arch: str, n_layer: int) -> list:
    """Which layers use the sliding window (True) and which see the whole context."""
    if not isinstance(kv.get(f"{arch}.attention.sliding_window"), int) or not kv[f"{arch}.attention.sliding_window"]:
        return [False] * n_layer
    pat = kv.get(f"{arch}.attention.sliding_window_pattern")
    if isinstance(pat, tuple) and len(pat) == 3:
        vals = [bool(x) for x in pat[2]]
        return (vals + [False] * n_layer)[:n_layer]
    n = pat if isinstance(pat, int) and not isinstance(pat, bool) else SWA_PATTERN.get(arch, 0)
    if not n or n <= 1:
        return [False] * n_layer
    return [i % n < n - 1 for i in range(n_layer)]  # every n-th layer sees everything


def _gguf_model(kv: dict, sizes: dict[str, int], file_size: int, ctx: int, kv_type: Optional[str]) -> ModelInfo:
    arch = kv.get("general.architecture")
    a = lambda k, d=None: kv.get(f"{arch}.{k}", d)  # noqa: E731
    n_layer = a("block_count")
    if not isinstance(n_layer, int) or n_layer <= 0:
        die("Could not read the model's layer count")

    ple = sum(v for k, v in sizes.items() if re.search(PLE_TENSORS, k))
    blk = sum(v for k, v in sizes.items() if k.startswith("blk.") and not re.search(PLE_TENSORS, k))
    out = sizes.get("output.weight", sizes.get("token_embd.weight", 0))

    n_embd = a("embedding_length", 0) or 0
    n_head = _per_layer(a("attention.head_count", 1), n_layer)
    n_head = max(n_head) if n_head and max(n_head) > 0 else 1
    heads_kv = _per_layer(a("attention.head_count_kv", n_head), n_layer)  # a list in some models (0: no attention)
    heads_kv = [h if h >= 0 else n_head for h in heads_kv] if heads_kv else [n_head] * n_layer
    k_dim = a("attention.key_length", n_embd // n_head if n_embd else 128)
    v_dim = a("attention.value_length", k_dim)
    vocab = kv.get("tokenizer.ggml.tokens")
    n_vocab = vocab[1] if isinstance(vocab, tuple) else a("vocab_size", 0) or 0
    # Sliding window attention (Gemma, Muse Glimmer …): most layers keep only the last n_swa tokens in the cache
    swa = _swa_layers(kv, arch, n_layer)
    window = a("attention.sliding_window", 0)
    swa_ctx = min(ctx, window + 512) if isinstance(window, int) and window > 0 else ctx
    kv_layer = sum(h * (swa_ctx if is_swa else ctx) for h, is_swa in zip(heads_kv, swa)) / n_layer \
        * (k_dim + v_dim) * KV_BYTES.get(kv_type or "f16", 2.0)  # K and V, averaged over the layers
    # Hybrid models (Qwen3-Next, Qwen3.x-Flash-Next …): only every n-th layer
    # is attention with a KV cache, the others keep a small fixed state. Spread
    # over all layers, the KV cache is that much smaller per layer.
    # Counted from the tensors (layers with attention K/V weights), else from
    # full_attention_interval.
    attn = {int(mm.group(1)) for k in sizes for mm in [re.match(r"^blk\.(\d+)\.attn_(k|qkv|k_b|kv_a_mqa)\.weight$", k)]
            if mm}
    every = a("full_attention_interval") or next((v for k, v in kv.items()
                                                 if k.endswith(".full_attention_interval")), 0)
    if any(h == 0 for h in heads_kv):
        pass  # the per-layer head counts already say which layers have attention
    elif 0 < len(attn) < n_layer:
        kv_layer *= len(attn) / n_layer
    elif isinstance(every, int) and every > 1:
        kv_layer /= every
    exps = sum(v for k, v in sizes.items() if re.match(r"^blk\.\d+\.ffn_(up|down|gate|gate_up)_(ch|)exps", k))
    n_expert = a("expert_count", 0)
    n_used = a("expert_used_count", 0)
    nextn = a("nextn_predict_layers", 0)
    train = a("context_length", 0)
    return ModelInfo(n_layer, n_embd, n_vocab, blk / n_layer / 2**20, kv_layer / 2**20,
                     out / 2**20, file_size / 2**20,
                     sizes.get("token_embd.weight", 0) / 2**20, "output.weight" not in sizes,
                     n_expert if isinstance(n_expert, int) else 0,
                     n_used if isinstance(n_used, int) else 0,
                     exps / n_layer / 2**20, nextn if isinstance(nextn, int) else 0,
                     train if isinstance(train, int) and train > 0 else 0,
                     str(arch or ""), ple / 2**20)


# ── Planning ─────────────────────────────────────────────────────────────────
#
# llama.cpp runs a split model one device after another: per token, every
# device works through its layers in turn, and every device boundary costs a
# network round trip. So adding a slower device never makes it faster; it
# only buys memory. The planner therefore:
#   - fills the fastest devices first (memory bandwidth = token speed),
#   - leaves room on each GPU for its KV cache and compute buffers,
#   - estimates the time per token and, in "auto" mode, drops each worker
#     whose network hop costs more than it saves,
#   - keeps the output head (n_vocab scores per token) on this PC unless
#     shipping the scores is cheaper, so they don't cross the wire.

GPU_RESERVE_MB = 400  # compute buffers per GPU, beyond weights and KV


def compute_extra_mb(ub: int, ctx: int) -> float:
    """Compute buffer per GPU beyond GPU_RESERVE_MB: it grows with the
    batch (-ub) and, for attention over long prompts, with the context.
    Measured (Qwen3.8-Flash-Next, 2x RTX A2000): -ub 2048 at 8k needs 1.2 GB,
    -ub 1024 at 128k 1.4 GB; -ub 512 up to 32k fits in the base reserve."""
    return max(0, ub - 512) * 0.55 + ub * 7.5e-6 * max(0, ctx - 32768)
MTP_RESERVE_MB = 1300  # MTP: second context and draft buffers, on the output device
HOST_RESERVE_MB = 768
NET_MBPS_PC = 110.0  # 1 Gbit/s Ethernet
NET_MBPS_PHONE = 25.0  # Wi-Fi
HOP_OVERHEAD_S = 0.002  # per worker per token: graph upload, sync (conservative)


@dataclass
class Unit:
    label: str
    capacity_layers: int
    speed: float  # GB/s
    devices: list[str]  # llama.cpp device names; [] for the host CPU
    endpoint: Optional[str] = None  # RPC workers
    rtt_s: float = 0.0
    net_mbps: float = NET_MBPS_PC
    device_caps: list[int] = field(default_factory=list)
    layers: int = 0
    min_layers: int = 0  # e.g. the MTP tail that must stay on this PC
    status_port: int = 0  # worker's monitoring endpoint (0: none, e.g. phones)
    mem_mb: list[float] = field(default_factory=list)  # room per device, for re-planning at another -c
    key: str = ""  # identity for calibration (see Calibration)
    base_speed: float = 0.0  # speed before calibration

    @property
    def remote(self) -> bool:
        return self.endpoint is not None


def fill_fastest_first(units: list[Unit], n_layer: int) -> int:
    """Assigns layers to the fastest units first; returns layers left over."""
    left = n_layer
    for u in units:
        u.layers = min(u.min_layers, u.capacity_layers, left)
        left -= u.layers
    for u in sorted(units, key=lambda u: -u.speed):
        more = min(u.capacity_layers - u.layers, left)
        u.layers += more
        left -= more
    return left


def token_time(units: list[Unit], m: ModelInfo, out_unit: Optional[Unit]) -> float:
    t = 0.0
    for u in units:
        if u.layers:
            t += u.layers * m.read_mb() / 1024 / u.speed
            if u.remote:
                t += 2 * u.rtt_s + HOP_OVERHEAD_S + 2 * m.n_embd * 4 / 2**20 / u.net_mbps
    if out_unit is not None:
        t += m.output_mb / 1024 / out_unit.speed
        if out_unit.remote:
            t += m.n_vocab * 4 / 2**20 / out_unit.net_mbps
    return t


def plan(units: list[Unit], m: ModelInfo, prune: bool) -> list[Unit]:
    """Fills fastest first; with prune, drops workers that don't pay off.
    Returns the units that got layers."""
    active = list(units)
    for u in units:
        u.layers = 0
    if fill_fastest_first(active, m.n_layer) > 0:
        return []
    best = token_time(active, m, None)
    improved = prune
    while improved:
        improved = False
        for u in sorted([u for u in active if u.remote and u.layers], key=lambda u: u.speed):
            trial = [x for x in active if x is not u]
            snapshot = {id(x): x.layers for x in active}
            if fill_fastest_first(trial, m.n_layer) == 0:
                t = token_time(trial, m, None)
                if t < best:
                    u.layers, active, best, improved = 0, trial, t, True
                    break
            for x in active:
                x.layers = snapshot[id(x)]
    return [u for u in active if u.layers]


def split_integer(total: int, weights: list[float]) -> list[int]:
    """total split by weights into integers (largest remainder)."""
    s = sum(weights)
    if total <= 0 or s <= 0:
        return [0] * len(weights)
    raw = [total * w / s for w in weights]
    out = [int(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: out[i] - raw[i])[: total - sum(out)]:
        out[i] += 1
    return out


def measure_rtt(endpoint: str) -> float:
    host, _, port = endpoint.rpartition(":")
    best = 0.05
    for _ in range(3):
        t0 = time.perf_counter()
        try:
            with socket.create_connection((host, int(port)), timeout=2):
                pass
        except OSError:
            return 0.05
        best = min(best, time.perf_counter() - t0)
    return best


def list_devices(rpc: list[str]) -> list[tuple[str, str, int]]:
    """(name, description, free MiB) of the devices llama-server would use,
    in its order: RPC workers first, then local GPUs (llama.cpp puts RPC
    devices in front to keep the output layer, and its large logits, local).
    Free memory of RPC devices comes from the workers themselves."""
    cmd = [find_bin("llama-server")]
    if rpc:
        cmd += ["--rpc", ",".join(rpc)]
    out = subprocess.run(cmd + ["--list-devices"], capture_output=True, text=True, timeout=120).stdout
    devs = [(n, d, int(f)) for n, d, f in
            re.findall(r"^\s+(\S+): (.*) \(\d+ MiB, (\d+) MiB free\)$", out, re.M)]
    return [d for d in devs if d[0].startswith("RPC")] + [d for d in devs if not d[0].startswith("RPC")]


def _on_worker(name: str, description: str, endpoint: str) -> bool:
    """Whether a listed device belongs to the RPC worker at endpoint. RPC
    devices are named RPC<n> per worker, with the endpoint in the
    description (or, in some versions, in the name: RPC<n>[host:port])."""
    return name.startswith("RPC") and (
        name.endswith(f"[{endpoint}]") or description.split(" ")[0] == endpoint)


def reachable(endpoint: str, timeout: float = 2.0) -> bool:
    """llama.cpp aborts on a worker it can't reach, so check first."""
    host, _, port = endpoint.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except (OSError, ValueError):
        return False


# ── Commands ─────────────────────────────────────────────────────────────────


def cmd_detect(args) -> None:
    devices = probe(bench=True, refresh=True)
    print(f"{'Device':<10} {'Backend':<8} {'Type':<6} {'Free':>9} {'Total':>9} {'Bandwidth':>11}  Description")
    for d in devices:
        print(f"{d.name:<10} {d.backend:<8} {d.type:<6} {d.free_mb:>6} MB {d.total_mb:>6} MB "
              f"{d.bandwidth:>7.1f} GB/s  {d.description}")
    print(f"\nHost RAM available: {host_available_mb()} MB · worker ID {machine_id()} · {RPC_VERSION}")


def pick_worker_devices(devices: list[Device], wanted: Optional[str]) -> list[Device]:
    if wanted:
        names = [n.strip() for n in wanted.split(",") if n.strip()]
        by_name = {d.name: d for d in devices}
        missing = [n for n in names if n not in by_name]
        if missing:
            die(f"Unknown device(s) {', '.join(missing)}. Have: {', '.join(by_name)}")
        return [by_name[n] for n in names]
    return usable_gpus(devices) or [d for d in devices if d.type == "cpu"][:1]


def cmd_worker(args) -> None:
    devices = probe(bench=not args.no_bench)
    chosen = pick_worker_devices(devices, args.devices)
    if not chosen:
        die("No usable device found")
    gpu = any(d.is_gpu for d in chosen)
    # What the master may fill: free VRAM, or free RAM for a CPU worker.
    ram_mb = sum(d.free_mb for d in chosen) if gpu else _offered_ram(args)
    # Layers on one worker run one after another on its devices, so the
    # slowest device sets the pace.
    bw = min((d.bandwidth for d in chosen if d.bandwidth > 0), default=0.0)
    address = args.advertise_ip or (args.host if args.host not in ("0.0.0.0", "") else lan_address())
    label = chosen[0].description + (f" x{len(chosen)}" if len(chosen) > 1 else "")
    host = socket.gethostname()
    wid = machine_id()

    log(f"Serving {', '.join(f'{d.name} ({d.description}, {d.free_mb} MB free)' for d in chosen)}")
    log(f"Offering {ram_mb} MB at {bw:.1f} GB/s on {address}:{args.port}")
    procs = [_rpc_server(args, args.port, [d.name for d in chosen])]
    rpc_info = [{"port": args.port, "kind": "gpu" if gpu else "cpu", "offered_mb": ram_mb, "bw": bw,
                 "devices": [{"name": d.name, "description": d.description, "free_mb": d.free_mb,
                              "bandwidth": d.bandwidth} for d in chosen]}]
    advs: list[Advertiser] = []
    txt = {"ram": str(ram_mb), "bw": f"{bw:.1f}", "model": f"{host} · {label}", "v": RPC_VERSION,
           "id": wid, "kind": "gpu" if gpu else "cpu",
           "backend": ",".join(sorted({d.backend for d in chosen}))}
    mac, bcast = iface_info(address)
    if mac:  # for Wake-on-LAN by the master
        txt.update(mac=mac, bcast=bcast)
    ln = next((x for x in local_links() if x["ip"] == address), None)
    if ln:
        txt["link"] = ln["kind"]
        log(f"Network: {address} over {link_label(ln)}")
    pairing = Pairing(read_cluster_key(args.key, args.key_file), args.pair_from)
    if not args.no_status:
        txt["stat"] = str(args.status_port)
        if pairing.waiting:  # the master sees it and gives this PC its key
            txt["pair"] = "1"
            log("No cluster key yet: the first master that sees this PC takes it into its cluster"
                + (f" (only {args.pair_from})" if args.pair_from else " (in the next hour)"))
    _advertise(args, advs, f"MyrmidLM {host}", args.port, txt, address)
    show_qr(worker_qr(address, args.port, f"{host} · {label}", ram_mb, bw, wid, txt["kind"]))

    # The PC's RAM as a second, separate worker: masters weigh each worker
    # by its own speed, so slow RAM never drags down the GPU's share, and
    # phones (which split a worker evenly across its devices) see it as one
    # more device of its own.
    if args.ram:
        cpu = next((d for d in devices if d.type == "cpu"), None)
        if not gpu or cpu is None:
            log("--ram: this worker already serves its CPU/RAM, skipping the second worker")
        else:
            ram_port = args.ram_port or args.port + 1
            offered = _offered_ram(args)
            # An integrated GPU lends the same RAM: offer only what's left.
            offered -= sum(d.free_mb for d in chosen if d.type == "igpu")
        if gpu and cpu is not None and offered < 1024:
            log("--ram: the integrated GPU already lends this PC's RAM; no separate RAM worker")
        elif gpu and cpu is not None:
            log(f"Offering {offered} MB RAM at {cpu.bandwidth:.1f} GB/s on {address}:{ram_port}")
            procs.append(_rpc_server(args, ram_port, ["CPU"]))
            rpc_info.append({"port": ram_port, "kind": "cpu", "offered_mb": offered, "bw": cpu.bandwidth,
                             "devices": [{"name": "CPU", "description": cpu.description,
                                          "free_mb": offered, "bandwidth": cpu.bandwidth}]})
            rtxt = {"ram": str(offered), "bw": f"{cpu.bandwidth:.1f}", "model": f"{host} · RAM",
                    "v": RPC_VERSION, "id": f"{wid}-ram", "kind": "cpu", "backend": "CPU",
                    **({"mac": mac, "bcast": bcast} if mac else {})}
            if not args.no_status:
                rtxt["stat"] = str(args.status_port)
                if pairing.waiting:
                    rtxt["pair"] = "1"
            _advertise(args, advs, f"MyrmidLM {host} RAM", ram_port, rtxt, address)
            show_qr(worker_qr(address, ram_port, f"{host} · RAM", offered, cpu.bandwidth,
                              f"{wid}-ram", "cpu"))
    if not args.no_status:
        start_worker_status(args, rpc_info, procs, devices, pairing, advs)
    NetWatch(advs, fixed=bool(args.advertise_ip) or args.host not in ("0.0.0.0", "")).start()
    _wait(procs, advs)


def _offered_ram(args) -> int:
    """Free RAM this PC lends, minus what it keeps for itself."""
    mb = max(0, host_available_mb() - int(args.ram_reserve * 1024))
    if args.ram_limit:
        mb = min(mb, int(args.ram_limit * 1024))
    return mb


def _rpc_server(args, port: int, devices: list[str]) -> subprocess.Popen:
    cmd = [find_bin("ggml-rpc-server"), "-H", args.host, "-p", str(port), "-d", ",".join(devices)]
    if args.cache:
        cmd.append("-c")
    if args.threads:
        cmd += ["-t", str(args.threads)]
    return subprocess.Popen(cmd)


def _advertise(args, advs: list, name: str, port: int, txt: dict, address: str) -> None:
    if args.no_advertise:
        return
    adv = Advertiser(WORKER_TYPE, name, port, txt, address)
    if adv.start():
        advs.append(adv)
        log(f"Advertised {name} on the LAN (phones: Phone cluster > Find nearby)")


def _find_workers(args) -> list[Peer]:
    workers: list[Peer] = []
    if args.workers not in ("off", "auto", "all"):
        # Workers by address; their speed and kind still come from mDNS
        # when they advertise (a GPU worker is far faster than the default).
        known = {p.endpoint: p for p in scan(min(args.scan_timeout, 3.0)) if p.kind == "worker"}
        for ep in args.workers.split(","):
            h, _, p = ep.strip().rpartition(":")
            peer = Peer("worker", ep.strip(), h or ep.strip(), int(p) if h else DEFAULT_RPC_PORT)
            if peer.endpoint in known:
                peer.txt = dict(known[peer.endpoint].txt)
                peer.name = known[peer.endpoint].name
            workers.append(peer)
    elif args.workers != "off":
        log("Looking for workers on the LAN...")
        me = machine_id()
        for p in scan(args.scan_timeout):
            if p.kind != "worker" or p.txt.get("id") == me:
                continue
            if p.txt.get("v", RPC_VERSION) != RPC_VERSION:
                log(f"Skipping {p.name}: protocol {p.txt.get('v')} (this node speaks {RPC_VERSION})")
                continue
            workers.append(p)
    for w in list(workers):
        if not reachable(w.endpoint):
            log(f"Worker {w.endpoint} not reachable, leaving it out")
            workers.remove(w)
    return workers


def _remote_units(workers: list[Peer], per_layer: float) -> list[Unit]:
    """One unit per worker, with room in layers per device as the workers
    report their free memory over RPC."""
    reported = list_devices([w.endpoint for w in workers]) if workers else []
    remote: list[Unit] = []
    for w in workers:
        devs_w = [(n, f) for n, d, f in reported if _on_worker(n, d, w.endpoint)]
        if not devs_w:
            log(f"Worker {w.endpoint} reported no devices, leaving it out")
            continue
        phone = not w.txt.get("kind")  # PC workers say gpu or cpu
        if w.is_gpu:
            mem = [f * GPU_SHARE - GPU_RESERVE_MB for _, f in devs_w]
        else:
            offered = sum(f for _, f in devs_w)
            if w.ram_mb:
                offered = min(offered, w.ram_mb)
            budget = offered * (PHONE_SHARE if phone else PC_RAM_SHARE)
            total_f = sum(f for _, f in devs_w) or 1
            mem = [budget * f / total_f for _, f in devs_w]
        mem = [max(0.0, x) for x in mem]
        caps = [int(x // per_layer) for x in mem]
        speed = (w.bandwidth * PHONE_SPEED_FACTOR if phone else w.bandwidth) if w.bandwidth else UNKNOWN_PHONE_SPEED
        u = Unit(w.txt.get("model") or w.name, sum(caps), speed, [],
                 endpoint=w.endpoint, rtt_s=measure_rtt(w.endpoint),
                 net_mbps=NET_MBPS_PHONE if phone else NET_MBPS_PC, device_caps=caps,
                 status_port=0 if phone else int(w.txt.get("stat") or STATUS_PORT), mem_mb=mem,
                 key=f"worker/{w.txt.get('id') or w.host}/{w.port}")
        log(f"Worker {u.label} ({w.endpoint}): room for {u.capacity_layers} layers, "
            f"{u.speed:.0f} GB/s{' (phone: half of the measured %.0f)' % w.bandwidth if phone and w.bandwidth else ''}, "
            f"{u.rtt_s*1000:.1f} ms round trip")
        remote.append(u)
    return remote


@dataclass
class MoePlan:
    counts: list[int]  # layers per local GPU, registry order
    n_cpu_moe: int  # experts of the first N layers stay in RAM
    time_s: float
    cache_mb: int = 0  # >0: all experts in RAM (-cmoe), this much GPU memory caches the most used
    cpu_share: float = 0.0  # share of cache misses the CPU computes instead of uploading
    hit_est: float = 0.0


# MoE expert cache (llama.cpp b12191+): with the experts in RAM, the GPU keeps
# the most used ones (LRFU-like) and the CPU computes a share of the misses
# instead of uploading them. Usage is skewed, so a cache holding a fraction f
# of all experts serves more than f of the reads; sqrt(f) is a cautious guess
# (the PR measured 72-89 % hits). myrmid tune-moe measures it.
MOE_CACHE_MARGIN_MB = 256  # per GPU, for compute buffers that grow with the cache
MOE_CACHE_MIN_MB = 512
MOE_CPU_SHARE = 0.5  # default until tune-moe measured this PC (mmap'd experts: the CPU often reads faster)
MOE_TUNE_STATE = CONFIG_DIR / "moe-tune.json"


def moe_tuned(model: str) -> dict:
    try:
        return json.loads(MOE_TUNE_STATE.read_text()).get(str(Path(model).resolve()), {})
    except (OSError, ValueError):
        return {}


def moe_cache_plan(m: ModelInfo, gpus: list[Device], budgets: list[float], host_budget: float,
                   host_speed: float, cpu_share: float, max_mb: Optional[int] = None) -> Optional[MoePlan]:
    """All experts in RAM, attention/shared weights/KV on the GPU(s), the
    GPU memory left over as expert cache."""
    dense = m.layer_mb - m.expert_mb + m.kv_layer_mb
    # llama.cpp splits the cache over the GPUs like the layers (by
    # --tensor-split): each GPU gets layers in proportion to its free memory,
    # so that its part of the cache fits too. (Filling the first GPU with
    # layers and counting the second one's free memory as cache put almost
    # all of the cache on the full GPU: "cudaMalloc failed: out of memory".)
    room = [max(0.0, b - MOE_CACHE_MARGIN_MB) for b in budgets]
    total = sum(room)
    if total <= 0:
        return None
    n = m.n_layer
    raw = [n * r / total for r in room]
    counts = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)[:n - sum(counts)]:
        counts[i] += 1
    if any(c and c * dense > r for c, r in zip(counts, room)):
        return None
    if m.n_layer * m.expert_mb + m.embd_mb > host_budget:
        return None
    # the cache per layer is the same on every GPU: the tightest one decides
    per_layer = min(r / c - dense for c, r in zip(counts, room) if c)
    cache = int(n * max(0.0, per_layer))
    if max_mb is not None:
        cache = min(cache, max_mb)
    if cache < MOE_CACHE_MIN_MB:
        return None
    hit = min(1.0, (cache / max(1.0, m.n_layer * m.expert_mb)) ** 0.5)
    active = m.expert_mb * max(1, m.n_expert_used) / m.n_expert
    sp = min((d.bandwidth or 100.0) for d, c in zip(gpus, counts) if c)
    t = m.n_layer * ((m.layer_mb - m.expert_mb) / 1024 / sp + active / 1024 * (hit / sp + (1 - hit) / host_speed))
    t += m.output_mb / 1024 / (gpus[-1].bandwidth or 100.0)
    return MoePlan(counts, 0, t, cache_mb=cache, cpu_share=cpu_share, hit_est=hit)


def moe_local_plan(m: ModelInfo, gpus: list[Device], budgets: list[float], host_budget: float,
                   host_speed: float) -> Optional[MoePlan]:
    """MoE on this PC alone: attention, shared weights and KV cache of every
    layer on the GPU(s), as many layers' experts as fit too, the rest of the
    experts in RAM. Only the experts that run are read per token, so RAM
    costs little; workers would add a network hop for nothing."""
    if not gpus or not m.is_moe:
        return None
    dense = m.layer_mb - m.expert_mb + m.kv_layer_mb
    for k in range(m.n_layer + 1):
        counts = [0] * len(gpus)
        used = [0.0] * len(gpus)
        g = 0
        ok = True
        for il in range(m.n_layer):
            need = dense + (m.expert_mb if il >= k else 0)
            while g < len(gpus) and used[g] + need > budgets[g]:
                g += 1
            if g == len(gpus):
                ok = False
                break
            used[g] += need
            counts[g] += 1
        if not ok:
            continue
        if k * m.expert_mb + m.embd_mb > host_budget:
            return None
        active = m.expert_mb * max(1, m.n_expert_used) / m.n_expert
        t = 0.0
        il = 0
        for gi, c in enumerate(counts):
            sp = gpus[gi].bandwidth or 100.0
            for _ in range(c):
                t += (m.layer_mb - m.expert_mb) / 1024 / sp
                t += active / 1024 / (host_speed if il < k else sp)
                il += 1
        t += m.output_mb / 1024 / (gpus[-1].bandwidth or 100.0)
        return MoePlan(counts, k, t)
    return None


@dataclass
class ServerPlan:
    cmd: list[str]
    name: str
    key: str
    estimate_tps: float
    info: dict = field(default_factory=dict)  # the plan, for the dashboard
    # For re-planning without touching busy devices: every unit with the
    # room it had before the server started, the model at this -c, and the
    # unit that computes the output head.
    units: list = field(default_factory=list)
    model_info: Optional["ModelInfo"] = None
    out_label: str = ""
    model_path: str = ""

    def endpoints(self) -> list[str]:
        return [ep for mach in self.info.get("machines", []) for ep in mach.get("endpoints", [])]


CTX_STEPS = (8192, 4096, 2048)  # without --ctx: the first that fits
CTX_STATE = CONFIG_DIR / "ctx.json"  # the context chosen in the dashboard
CTX_CHOICES = (8192, 16384, 32768, 65536, 131072)


EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def effort_of(raw: Optional[bytes]) -> str:
    try:
        return str(json.loads(raw).get("reasoning_effort") or "")
    except (ValueError, TypeError, AttributeError):
        return ""


def effort_instead(sent: str, error: str) -> str:
    """The level nearest to the one sent that the error names as supported
    ("Supported types are xhigh (default), medium, and low"), lower on a tie;
    "" (leave it out) when the error doesn't say."""
    if "reasoning" not in error.lower() or "effort" not in error.lower():
        return sent
    m = re.search(r"[Ss]upported[^:.\n]*?(?:are|:)\s*([^.\n\"]+)", error)
    ok = [w for w in re.findall(r"[a-z]+", m.group(1).lower()) if w in EFFORTS] if m else []
    if not ok:
        return ""
    if sent not in EFFORTS:
        return ok[0]
    i = EFFORTS.index(sent)
    return min(ok, key=lambda w: (abs(EFFORTS.index(w) - i), EFFORTS.index(w)))


HOST_EFFORTS = ("none", "low", "medium", "high", "xhigh")  # what the dashboard offers as a model's default


def default_effort(raw: Optional[bytes], path: str, level: str) -> Optional[bytes]:
    """A request that names no thinking level gets the model's default from the dashboard: reasoning_effort
    (chat completions) or reasoning.effort (responses); "none" also turns thinking off in the chat template
    (llama.cpp's Qwen templates know only on and off). Anthropic's /v1/messages and requests that say anything
    about thinking stay as they are."""
    if not raw or not level or not path.split("?", 1)[0].rstrip("/").endswith(("chat/completions", "responses")):
        return raw
    try:
        body = json.loads(raw)
    except (ValueError, TypeError):
        return raw
    if not isinstance(body, dict):
        return raw
    kw = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
    if body.get("reasoning_effort") or (isinstance(body.get("reasoning"), dict) and body["reasoning"].get("effort")) \
            or "enable_thinking" in kw or "thinking" in body:
        return raw
    if path.split("?", 1)[0].rstrip("/").endswith("responses"):
        body["reasoning"] = {**(body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}),
                             "effort": level}
    else:
        body["reasoning_effort"] = level
    if level == "none":
        body["chat_template_kwargs"] = {**kw, "enable_thinking": False}
    return json.dumps(body).encode()


def fix_effort(raw: Optional[bytes], efforts: dict) -> Optional[bytes]:
    """The request with reasoning_effort replaced as learned for this backend."""
    if not raw or not efforts or b"reasoning_effort" not in raw:
        return raw
    try:
        body = json.loads(raw)
        sent = str(body.get("reasoning_effort") or "")
        if sent not in efforts:
            return raw
        if efforts[sent]:
            body["reasoning_effort"] = efforts[sent]
        else:
            body.pop("reasoning_effort", None)
        return json.dumps(body).encode()
    except (ValueError, TypeError, AttributeError):
        return raw


def parse_ctx(v) -> Optional[int]:
    """A context typed in the dashboard: "65536", "65.536", "65 536", "64k".
    None (automatic) for anything else."""
    t = str(v or "").strip().lower().replace(".", "").replace(" ", "").replace("\u202f", "").replace("_", "")
    mult = 1
    if t.endswith("k"):
        t, mult = t[:-1], 1024
    return int(t) * mult if t.isdigit() and int(t) > 0 else None


def ctx_steps(args) -> tuple[int, ...]:
    """The contexts to try, largest first: from the dashboard's maximum (or
    8192) halving down to 2048, never above what the model was trained for."""
    top = int(getattr(args, "ctx_top", 0) or CTX_STEPS[0])
    try:
        train = gguf_info(str(Path(args.model).expanduser().resolve()), CTX_STEPS[-1]).n_ctx_train
    except (OSError, SystemExit, struct.error):
        train = 0
    if train >= CTX_STEPS[-1]:
        top = min(top, train)
    steps = [top]
    while steps[-1] // 2 >= CTX_STEPS[-1]:
        steps.append(steps[-1] // 2)
    return tuple(steps)


def restore_ctx_choice(args) -> None:
    """The dashboard's context and KV cache settings win over --ctx / --kv-cache."""
    try:
        d = json.loads(CTX_STATE.read_text())
        top = int(d.get("max") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return
    if d.get("kv") in KV_BYTES:
        args.kv = d["kv"]
        log(f"KV cache chosen in the dashboard: {args.kv}")
    if "max" not in d:
        return
    if top:
        log(f"Context chosen in the dashboard: up to {top}")
    else:
        log("Context chosen in the dashboard: automatic")
    args.ctx, args.ctx_top = None, top


def build_server_fitting(args, quiet: bool = False, exit_on_fail: bool = True) -> ServerPlan:
    """build_server, halving the context (down to 2048) when the model
    doesn't fit and no --ctx was given: the KV cache is often what's over.
    exit_on_fail=False raises PlanTooBig instead of ending the program."""
    auto = args.ctx is None
    if auto:
        args.ctx = ctx_steps(args)[0]
    while True:
        try:
            return build_server(args, quiet)
        except PlanTooBig as e:
            if not auto or args.ctx // 2 < CTX_STEPS[-1]:
                if auto:
                    args.ctx = None  # the next try starts at the top again
                if not exit_on_fail:
                    raise
                die(str(e) + ("" if auto else " (--ctx was set; leave it out to shrink it automatically)"),
                    PLAN_FAILED)
            log(f"Doesn't fit with -c {args.ctx}; trying -c {args.ctx // 2}.")
            args.ctx //= 2


def build_server(args, quiet: bool = False) -> ServerPlan:
    """Plans the split and returns the llama-server command. A vision model's
    image part (mmproj) goes to the GPU when there is room for it: when it
    would cost the text noticeable speed (it takes VRAM from the layers or the
    expert cache), or doesn't fit at all, it stays in RAM and the CPU encodes
    images (a few seconds each)."""
    args._mmproj_cpu = False
    model = str(Path(args.model).expanduser().resolve())
    mode = str(getattr(args, "mmproj", "auto")).lower()  # auto | cpu (always in RAM) | off (text only)
    if mode == "cpu" and Path(model).is_file() and find_mmproj(model):
        args._mmproj_cpu = True
        return _build_server(args, quiet)
    gpus = [d for d in usable_gpus(probe(bench=False)) if d.type == "gpu"] if Path(model).is_file() else []
    if not gpus or mode == "off" or not find_mmproj(model):
        return _build_server(args, quiet)
    try:
        on_gpu: Optional[ServerPlan] = _build_server(args, True)
    except PlanTooBig:
        on_gpu = None
    args._mmproj_cpu = True
    try:
        on_cpu = _build_server(args, True)
    except PlanTooBig:
        if on_gpu is None:
            raise
        on_cpu = None
    args._mmproj_cpu = bool(on_cpu) and (on_gpu is None or on_gpu.estimate_tps < 0.9 * on_cpu.estimate_tps)
    if not quiet or args._mmproj_cpu:
        log("Vision part (mmproj): " + ("in RAM, the CPU encodes images: VRAM is short"
                                        if args._mmproj_cpu else "on the GPU"))
    return _build_server(args, quiet)


def _build_server(args, quiet: bool = False) -> ServerPlan:
    """Plans the split and returns the llama-server command."""
    say = (lambda *a, **k: None) if quiet else print
    model = str(Path(args.model).expanduser().resolve())
    if not Path(model).is_file():
        die(f"No such model: {model}")
    m = gguf_info(model, args.ctx, getattr(args, "kv", "f16"))
    if m.n_ctx_train and args.ctx and args.ctx > m.n_ctx_train:
        # llama-server caps the slot at the training context anyway ("capping"): planning the KV cache for more
        # only pushes layers off the GPU (131072 for a 32768 model: half the layers in RAM, a sixth of the speed)
        log(f"Context {args.ctx} is more than the model was trained for: {m.n_ctx_train} instead")
        args.ctx = m.n_ctx_train
        m = gguf_info(model, args.ctx, getattr(args, "kv", "f16"))
    args.ple_mb = m.ple_mb
    if m.ple_mb and not quiet:
        log(f"n-gram table {m.ple_mb / 1024:.0f} GB: stays in RAM (or is read from the SSD when RAM is short)")
    if args.mtp and not m.n_nextn:
        die("This model has no MTP layers (nextn_predict_layers = 0). Use a model with MTP, "
            "or leave out --mtp.")
    per_layer = m.per_layer_mb()
    logits_mb = m.n_vocab * 4 * 8 / 2**20  # scores for the last tokens of a batch only
    out_extra = m.output_mb + logits_mb + (MTP_RESERVE_MB if args.mtp else 0)

    devices = probe(bench=True)
    for d in devices:  # memory kept for the router's fast model
        if d.name in getattr(args, "reserve_mb", {}):
            d.free_mb = max(0, int(d.free_mb - args.reserve_mb[d.name]))
        if SHARED_GPU_MB.get(d.name):  # a side model (speech recognition) beside the big one on this GPU
            d.free_mb = max(0, int(d.free_mb - SHARED_GPU_MB[d.name]))
    local_gpus = usable_gpus(devices)
    only = getattr(args, "only_devices", None)
    if only:  # a host with one model per GPU: this model gets its GPU (and its share of the RAM)
        local_gpus = [d for d in local_gpus if d.name in only]
    cpu = next((d for d in devices if d.type == "cpu"), None)
    host_speed = cpu.bandwidth if cpu and cpu.bandwidth else 20.0

    # The output head (and the MTP draft layers, which sit at the tail)
    # stays on this PC: on the last local GPU in llama.cpp's order that has
    # room, so the tail of the model ends here; else in RAM.
    out_gpu = None
    for d in reversed(local_gpus):
        if d.free_mb * GPU_SHARE - GPU_RESERVE_MB >= out_extra + (m.n_nextn * per_layer if args.mtp else 0):
            out_gpu = d
            break
    budgets = [d.free_mb * GPU_SHARE - GPU_RESERVE_MB - (out_extra if d is out_gpu else 0)
               for d in local_gpus]
    if budgets:  # every GPU with layers holds compute buffers for them (seen: 1.3 GB on the second)
        tuned = {} if getattr(args, "no_tune", False) else tune_lookup(model, getattr(args, "tune_slot", ""))
        ub = (tuned.get("flags") or {}).get("-ub") or getattr(args, "ub", None) or 512
        extra = compute_extra_mb(int(ub), int(args.ctx or 0))
        budgets = [b - extra for b in budgets]
    # A vision model's image part goes to llama.cpp's main GPU (the first),
    # with room to encode an image; without a GPU it costs RAM.
    proj = None if str(getattr(args, "mmproj", "auto")).lower() == "off" else find_mmproj(model)
    args._mmproj = str(proj) if proj else ""
    # Beyond its weights, encoding an image (the dashboard sends up to 2048 px)
    # needs about a gigabyte more while it runs.
    proj_mb = proj.stat().st_size / 2**20 + 1024 if proj else 0.0
    proj_cpu = bool(proj) and (not budgets or getattr(args, "_mmproj_cpu", False))
    args._mmproj_where = "" if not proj else ("cpu" if proj_cpu else "gpu")
    if proj and not proj_cpu:
        budgets[0] -= proj_mb
    host_budget = host_available_mb() * HOST_SHARE - HOST_RESERVE_MB
    host_budget -= getattr(args, "reserve_mb", {}).get("__host__", 0)  # router's fast model in RAM
    if proj_cpu:
        host_budget -= proj_mb
    if args.ram_limit is not None:
        host_budget = min(host_budget, args.ram_limit * 1024)
    # An integrated GPU has no memory of its own: what it reports as free is
    # the same RAM the CPU uses. Whatever it gets comes off the RAM budget.
    for i, d in enumerate(local_gpus):
        if d.type == "igpu":
            budgets[i] = max(0.0, min(budgets[i], host_budget))
            host_budget -= budgets[i]
    gpus = [Unit(f"{d.name} {d.description}", max(0, int(b // per_layer)), d.bandwidth or 100.0,
                 [d.name], device_caps=[max(0, int(b // per_layer))],
                 min_layers=m.n_nextn if (args.mtp and d is out_gpu) else 0, mem_mb=[max(0.0, b)])
            for d, b in zip(local_gpus, budgets)]
    host_room = host_budget - m.embd_mb - (0 if out_gpu else out_extra)
    host = Unit("This PC (RAM)", max(0, int(host_room // per_layer)), host_speed, [], mem_mb=[max(0.0, host_room)])

    # MoE on this PC alone (experts in RAM), if it fits and isn't slower.
    moe = None
    if m.is_moe and out_gpu is not None and out_gpu is local_gpus[-1] and args.workers in ("auto", "off"):
        # experts not on the GPU live in RAM: the RAM budget is for them
        moe = moe_local_plan(m, local_gpus, budgets, host_budget, host_speed)
        mode = str(getattr(args, "moe_cache", "auto") or "auto").lower()
        if moe and moe.n_cpu_moe and mode != "off":
            # Some experts have to live in RAM anyway: a cache over all of them
            # beats a fixed split, since usage is skewed (llama.cpp PR #30112, #30966).
            tuned = moe_tuned(model)
            share = getattr(args, "moe_cpu_share", None)
            share = tuned.get("share", MOE_CPU_SHARE) if share is None else share
            cap = int(mode) if mode.isdigit() else tuned.get("mib")
            cached = moe_cache_plan(m, local_gpus, budgets, host_budget, host_speed, share, cap)
            if cached:
                moe = cached

    workers = _find_workers(args) if not (moe and args.workers == "off") else []
    remote = _remote_units(workers, per_layer)
    me = socket.gethostname()
    for d, u in zip(local_gpus, gpus):
        u.key = f"{me}/{d.description}/{d.device_id or d.name}"
    host.key = f"{me}/cpu"
    apply_calibration(gpus + remote + [host], Calibration())
    prune = args.workers == "auto"
    used = plan(gpus + remote + [host], m, prune)
    layer_time = token_time(used, m, host if out_gpu is None else gpus[local_gpus.index(out_gpu)]) \
        if used else float("inf")

    # MoE that fits here (experts in RAM) stays here in auto mode: measured
    # setups show MoE over RPC about even on generation, since only a few
    # experts run per token; the time model would overrate the workers.
    if moe:
        if used and any(u.remote and u.layers for u in used):
            log(f"MoE fits on this PC: staying here (est. {1/moe.time_s:.1f} tokens/s; with workers the "
                f"estimate is {1/layer_time:.1f}). Compare for real: bench with --workers off and all.")
        return _moe_command(args, model, m, local_gpus, moe, say)
    if not used:
        total = sum(u.capacity_layers for u in gpus + remote + [host])
        raise PlanTooBig(f"Model needs {m.n_layer} layers of ~{per_layer:.0f} MB (weights + KV cache at "
                         f"-c {args.ctx}); all devices together have room for {total}. "
                         "Add workers, lower --ctx, or use a smaller quantization.")
    dropped = [u for u in remote if not u.layers]
    if dropped and prune:
        log("Not using (slower with them than without): " + ", ".join(u.label for u in dropped)
            + ". --workers all includes every worker that has room.")
    used_remote = [u for u in remote if u.layers]
    out_unit: Unit = next((g for g in gpus if out_gpu and out_gpu.name in g.devices), host)
    if out_gpu is None and used_remote and not args.mtp:
        # No GPU here: a worker GPU may compute the head faster even after
        # shipping the scores back.
        best_r = max(used_remote, key=lambda u: u.speed)
        here = m.output_mb / 1024 / host.speed
        there = m.output_mb / 1024 / best_r.speed + m.n_vocab * 4 / 2**20 / best_r.net_mbps
        spare = (best_r.capacity_layers - best_r.layers) * per_layer
        if there < here and spare >= m.output_mb + logits_mb:
            out_unit = best_r
    if args.mtp and out_gpu is None:
        log("MTP without a GPU on this PC: the draft layers run on the last worker, "
            "which costs extra network round trips.")
    used_remote.sort(key=lambda u: u is out_unit)  # the worker holding the head goes last
    rpc = [u.endpoint for u in used_remote]

    devs = list_devices(rpc)
    local_names = {d.name for d in local_gpus}
    devs = [d for d in devs if d[0].startswith("RPC") or d[0] in local_names]
    counts: list[int] = []
    owner_of: list[Optional[Unit]] = []
    seen: dict[str, int] = {}
    for name, desc, _free in devs:
        if name.startswith("RPC"):
            u = next((u for u in used_remote if _on_worker(name, desc, u.endpoint)), None)
            if u is None:
                counts.append(0)
                owner_of.append(None)
                continue
            k = seen.get(u.endpoint, 0)
            seen[u.endpoint] = k + 1
            shares = split_integer(u.layers, [float(c) for c in u.device_caps])
            counts.append(shares[k] if k < len(shares) else 0)
            owner_of.append(u)
        else:
            u = next((g for g in gpus if name in g.devices), None)
            counts.append(u.layers if u else 0)
            owner_of.append(u)
    for u in used_remote:
        if seen.get(u.endpoint, 0) != len(u.device_caps):
            die(f"Worker {u.endpoint} changed its devices while planning; start again.")

    # llama.cpp offloads the last -ngl of n_layer + 1 slots, the output layer
    # being the last slot: whenever any layer is offloaded, the output layer
    # goes with it, to the last device. So it gets its own slot there, and
    # -ot pins its weights (and with them its matmul) where it belongs.
    segments = []
    if host.layers:
        segments.append({"machine": "master", "device": "RAM (CPU)", "layers": host.layers})
    for (name, desc, _f), c, own in zip(devs, counts, owner_of):
        if not c:
            continue
        if name.startswith("RPC") and own is not None:
            segments.append({"machine": own.endpoint.rsplit(":", 1)[0], "device": own.label, "layers": c})
        else:
            segments.append({"machine": "master", "device": own.label if own else name, "layers": c})
    n_off = sum(counts)
    extra: list[str] = []
    ngl = 0
    if n_off:
        ngl = n_off + 1
        last = max(i for i, c in enumerate(counts) if c > 0)
        counts[last] += 1
        pattern = "^token_embd\\.weight$" if m.tied else "^output\\.weight$"
        if out_unit is host:
            extra += ["-ot", f"{pattern}=CPU"]
        elif out_unit is not owner_of[last] and out_gpu is not None and not out_unit.remote:
            extra += ["-ot", f"{pattern}={out_gpu.name}"]

    est = token_time(used, m, out_unit)
    hops = len(used_remote)
    net_kb = hops * (2 * m.n_embd * 4) / 1024 + (m.n_vocab * 4 / 1024 if out_unit.remote else 0)
    say("\nPlan (layers split across devices):")
    for u in sorted(used, key=lambda u: -u.speed):
        say(f"  {u.label:<42} {u.layers:>3} layers  {u.layers * per_layer / 1024:5.1f} GB  "
            f"({u.speed:.0f} GB/s{', %.1f ms RTT' % (u.rtt_s * 1000) if u.remote else ''})")
    where = "this PC's RAM" if out_unit is host else out_unit.label
    say(f"  Output head: {where}" + ("  (scores cross the network every token)" if out_unit.remote else ""))
    _say_model(say, m, per_layer, args)
    if moe:
        say(f"  (MoE on this PC alone would give ~{1/moe.time_s:.1f} tokens/s)")
    say(f"  Estimate: ~{1/est:.1f} tokens/s{' before MTP' if args.mtp else ''}, {hops} network hop(s), "
        f"~{net_kb:.0f} KB/token on the wire (check with: myrmid bench)\n")

    cmd = [find_bin("llama-server"), "-m", model, "-c", str(args.ctx), "--fit", "off", "-ngl", str(ngl)]
    if any(counts):
        cmd += ["--tensor-split", ",".join(str(c) for c in counts)]
    cmd += extra
    if rpc:
        cmd += ["--rpc", ",".join(rpc)]
    info = _plan_info(args, model, m, "layers", 1 / est, hops, net_kb, segments, used_remote,
                      {"machine": "master" if not out_unit.remote else out_unit.endpoint.rsplit(":", 1)[0],
                       "label": where})
    sp = _finish_command(args, cmd, model, 1 / est, info)
    sp.units, sp.model_info, sp.out_label, sp.model_path = gpus + remote + [host], m, out_unit.label, model
    return sp


def _plan_info(args, model: str, m: ModelInfo, mode: str, tps: float, hops: int, net_kb: float,
               segments: list[dict], used_remote: list[Unit], output: dict, moe_cpu_layers: int = 0) -> dict:
    machines = [{"id": "master", "role": "master", "host": socket.gethostname(),
                 "layers": sum(s["layers"] for s in segments if s["machine"] == "master")}]
    for u in used_remote:
        hid = u.endpoint.rsplit(":", 1)[0]
        mach = next((x for x in machines if x["id"] == hid), None)
        if mach is None:
            mach = {"id": hid, "role": "worker", "host": hid, "label": u.label, "endpoints": [],
                    "status_port": u.status_port, "phone": not u.status_port, "layers": 0,
                    "rtt_ms": round(u.rtt_s * 1000, 2)}
            machines.append(mach)
        mach["endpoints"].append(u.endpoint)
        mach["layers"] += u.layers
    return {"model": Path(model).stem, "n_layer": m.n_layer, "kind": "moe" if m.is_moe else "dense",
            "n_expert": m.n_expert, "n_expert_used": m.n_expert_used, "mode": mode, "mtp": args.mtp,
            "ctx": args.ctx, "estimate_tps": round(tps, 1), "hops": hops, "net_kb_est": round(net_kb),
            "per_layer_mb": round(m.per_layer_mb()), "size_gb": round(m.size_mb / 1024, 1),
            "segments": segments, "output": output, "moe_cpu_layers": moe_cpu_layers,
            "machines": machines}


def _say_model(say, m: ModelInfo, per_layer: float, args) -> None:
    kind = (f"MoE, {m.n_expert_used} of {m.n_expert} experts per token" if m.is_moe else "dense")
    say(f"  Model: {m.n_layer} layers ({kind}), {per_layer:.0f} MB each incl. KV cache for -c {args.ctx}"
        + (f"; MTP depth {args.mtp}" if args.mtp else (f"; has MTP (try --mtp 1)" if m.n_nextn else "")))


def _moe_command(args, model: str, m: ModelInfo, gpus: list[Device], moe: MoePlan, say) -> ServerPlan:
    say("\nPlan (MoE on this PC: experts that don't fit on the GPU stay in RAM):")
    for d, c in zip(gpus, moe.counts):
        if c:
            say(f"  {d.name} {d.description:<36} {c:>3} layers ({d.bandwidth:.0f} GB/s)")
    if moe.cache_mb:
        say(f"  All experts in RAM ({m.n_layer * m.expert_mb / 1024:.1f} GB); GPU expert cache "
            f"{moe.cache_mb / 1024:.1f} GB (est. {moe.hit_est * 100:.0f} % hits), CPU computes "
            f"{moe.cpu_share:g} of the misses")
    elif moe.n_cpu_moe:
        say(f"  Experts of the first {moe.n_cpu_moe} layers: this PC's RAM "
            f"({moe.n_cpu_moe * m.expert_mb / 1024:.1f} GB)")
    say(f"  Output head: {gpus[-1].name}")
    _say_model(say, m, m.per_layer_mb(), args)
    say(f"  Estimate: ~{1/moe.time_s:.1f} tokens/s{' before MTP' if args.mtp else ''}, no network hops\n")
    segments = [{"machine": "master", "device": f"{d.name} {d.description}", "layers": c}
                for d, c in zip(gpus, moe.counts) if c]
    info = _plan_info(args, model, m, "moe", 1 / moe.time_s, 0, 0, segments, [],
                      {"machine": "master", "label": gpus[-1].name}, moe.n_cpu_moe)
    if moe.cache_mb:
        info["moe_cache"] = {"mib": moe.cache_mb, "cpu_share": moe.cpu_share, "hit_est": round(moe.hit_est, 2),
                             "tuned": bool(moe_tuned(model))}
    counts = list(moe.counts)
    counts[-1] += 1  # output slot on the last GPU
    cmd = [find_bin("llama-server"), "-m", model, "-c", str(args.ctx), "--fit", "off",
           "-ngl", str(m.n_layer + 1)]
    if len(gpus) > 1:
        cmd += ["--tensor-split", ",".join(str(c) for c in counts)]
    if moe.cache_mb:
        cmd += ["--cpu-moe", "--moe-cache-mib", str(moe.cache_mb), "--moe-cache-cpu-share", f"{moe.cpu_share:g}"]
    elif moe.n_cpu_moe:
        cmd += ["--n-cpu-moe", str(moe.n_cpu_moe)]
    return _finish_command(args, cmd, model, 1 / moe.time_s, info)


def _finish_command(args, cmd: list[str], model: str, tps: float, info: Optional[dict] = None) -> ServerPlan:
    cmd += ["--metrics"]  # for the dashboard
    cmd += kv_flags(getattr(args, "kv", "f16"))
    if not getattr(args, "no_tune", False):
        tuned = tune_lookup(model, getattr(args, "tune_slot", ""))
        if tuned:
            apply_tune(cmd, tuned.get("flags") or {})
            if info is not None:
                info["tuned"] = {"flags": tuned.get("flags"), "at": tuned.get("at"), "score": tuned.get("score")}
    if getattr(args, "_mmproj", ""):
        cmd += ["--mmproj", args._mmproj]
        if getattr(args, "_mmproj_where", "") == "cpu":
            cmd += ["--no-mmproj-offload"]
        if info is not None:
            info["vision"] = Path(args._mmproj).name
            info["vision_on"] = getattr(args, "_mmproj_where", "")
    if getattr(args, "ple_mb", 0):
        # The n-gram table is only looked up (a few rows per token): host memory,
        # mmap'd, so with too little RAM the OS reads it from the SSD as needed.
        cmd += ["-ot", f"{PLE_TENSORS}=CPU"]
    if args.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp)]
    elif getattr(args, "draft_opts", None):
        cmd += args.draft_opts
        if info is not None:
            info["draft"] = args.draft_info
    key = args.api_key if args.api_key is not None else _api_key()
    cmd += ["--host", args.host, "--port", str(args.port)]
    if key:
        cmd += ["--api-key", key]
    cmd += args.extra
    return ServerPlan(cmd, Path(model).stem, key, tps, info or {})


MODEL_STATE = CONFIG_DIR / "model.json"


def restore_model_choice(args) -> None:
    """The model picked in the dashboard wins over the service's -m, as long
    as -m is still what it was then (a changed -m is a new decision)."""
    try:
        d = json.loads(MODEL_STATE.read_text())
    except (OSError, ValueError):
        return
    cli = str(Path(args.model).expanduser().resolve())
    if d.get("cli") == cli and d.get("model") and Path(d["model"]).is_file() and d["model"] != cli:
        log(f"Model chosen in the dashboard: {Path(d['model']).name} (the service's -m is {Path(cli).name})")
        args.cli_model = cli
        args.model = d["model"]


MASTER_STATE = CONFIG_DIR / "master.json"  # {"own": bool}: does the master run a model itself?


def master_owns_model(args) -> bool:
    """False: router only (-m none, or switched off in the dashboard); the
    models run on the hosts. The dashboard's choice wins over -m."""
    own = str(args.model).lower() not in ("none", "off", "")
    try:
        own = bool(json.loads(MASTER_STATE.read_text()).get("own", own))
    except (OSError, ValueError, AttributeError):
        pass
    if own and not Path(args.model).expanduser().is_file():
        log(f"No model to load ({args.model}): router only")
        own = False
    return own


def save_master_own(own: bool) -> None:
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        MASTER_STATE.write_text(json.dumps({"own": own}))
    except OSError as e:
        log(f"Could not save the master mode ({e})")


def save_model_choice(args, path: str) -> None:
    cli = getattr(args, "cli_model", None) or str(Path(args.model).expanduser().resolve())
    args.cli_model = cli
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_STATE.write_text(json.dumps({"cli": cli, "model": path}))
    except OSError as e:
        log(f"Could not save the model choice ({e})")


def setup_draft(args) -> None:
    """(Re)computes the draft model for args.model and its memory reserve."""
    args.draft_opts, args.draft_info = [], {}
    reserve = dict(getattr(args, "fast_reserve", None) or {})
    if args.draft_model and args.draft_model.lower() not in ("off", "none", "no", "0"):
        if args.mtp:
            log("--mtp and --draft-model: the model's own MTP layers are used, no draft model")
        else:
            draft = find_draft(args, str(Path(args.model).expanduser().resolve()))
            if draft:
                opts, res, args.draft_info = plan_draft(args, draft, probe(bench=True))
                args.draft_opts = opts
                for k, v in res.items():
                    reserve[k] = reserve.get(k, 0) + v
                log(f"Draft model {args.draft_info['model']} ({args.draft_info['size_gb']} GB) on "
                    f"{args.draft_info['device']}, up to {args.draft_max} tokens ahead")
    args.reserve_mb = reserve


def cmd_serve(args) -> None:
    has_fast = bool(args.fast_model or args.fast_url)
    public_host, public_port = args.host, args.port
    fast_cmd: Optional[list[str]] = None
    fast_info: dict = {}
    if has_fast:
        if args.fast_model:
            fast_cmd, args.reserve_mb, fast_info = plan_fast(args, probe(bench=True))
        else:
            fast_info = {"model": args.fast_url, "device": "eigener Server", "ctx": args.fast_ctx}
    restore_model_choice(args)
    restore_ctx_choice(args)
    args.fast_reserve = dict(getattr(args, "reserve_mb", None) or {})
    own = master_owns_model(args)
    if own:
        setup_draft(args)
    else:
        args.draft_opts, args.draft_info = [], {}
        log("Router only: this PC loads no model; requests go to the hosts (and external servers)")
    # The router takes the public port; the big model listens locally on +1
    # (the fast one on +2). The router is always there: hosts may join later.
    args.host, args.port = "127.0.0.1", public_port + 1

    sup = Supervisor(args, _rebalance_initial(args.rebalance))
    sup.own = own
    if not sup.start_plan(initial=True):
        log(f"{sup.reason} Waiting for workers (checking every {REBALANCE_SCAN_S} s; "
            "the dashboard shows the state).")
    sp = sup.sp
    big_base = f"http://127.0.0.1:{args.port}"
    fast_proc = None
    backends = [Backend("big", big_base, sp.key, sp.name, group=sp.name, where=socket.gethostname(),
                        ctx=args.ctx or 0, est_tps=sp.estimate_tps or 0.0)]
    if has_fast:
        if fast_cmd:
            if sp.key:
                fast_cmd += ["--api-key", sp.key]
            print(f"Fast model: {fast_info['model']} ({fast_info['size_gb']} GB) on {fast_info['device']}, "
                  f"context {args.fast_ctx}\n")
            fast_proc = subprocess.Popen(fast_cmd)
            backends.append(Backend("fast", f"http://127.0.0.1:{fast_info['port']}", sp.key, fast_info["model"],
                                    group=fast_info["model"], where=socket.gethostname(), ctx=args.fast_ctx))
        else:
            url = args.fast_url.rstrip("/")
            backends.append(Backend("fast", url[:-3] if url.endswith("/v1") else url, args.fast_key or "", url,
                                    group="fast-url", where=url, ctx=args.fast_ctx))
        sp.info["fast"] = fast_info
    enabled, mode = _router_initial(args.router, True)
    if args.router_mode:
        mode = args.router_mode
    public_name = args.model_name
    router = Router(backends, args.fast_ctx, enabled, mode, public_name, sp.key)
    router.local_big = backends[0]
    router.set_local(own)
    sup.on_own = router.set_local
    router.on_timings = sup.on_timings
    router.load_external()
    router.embedder = Embedder(public_port + 3)
    if mode == "examples":
        router.embedder.ensure()
    try:
        router.prefer_fast = bool(json.loads(ROUTER_STATE.read_text()).get("prefer_fast"))
    except (OSError, ValueError, AttributeError):
        pass

    def new_model(sp_new) -> None:
        b = router.local_big
        b.label = b.group = sp_new.name
    sup.on_new_model = new_model
    router.port = public_port
    if not router.start(public_host, public_port):
        sup.stop_server()
        die(f"Port {public_port} is busy.")
    log(f"Router on port {public_port}: rules {'on' if enabled else 'off'} ({mode}); model name for clients: "
        f"{public_name}, or a model's own name")
    args.host, args.port = public_host, public_port
    hosts = None
    if sp.key:
        hosts = HostManager(args, router, sp.key, sup.known)
        router.waker = hosts.wake_and_wait
        router.hit_lookup = hosts.expert_hit
        hosts.start()
    elif args.assign or args.hosts:
        die("Hosts need an API key on the master (it is their cluster key); leave out --api-key \"\".")

    address = args.advertise_ip or (args.host if args.host not in ("0.0.0.0", "") else lan_address())
    adv = None
    if not args.no_advertise:
        adv = Advertiser(SERVER_TYPE, f"MyrmidLM {socket.gethostname()}", args.port,
                         {"path": "/v1", "model": public_name, "auth": "1" if sp.key else "0", "v": "1",
                          "id": machine_id(), "addrs": ",".join(all_lan_addresses())[:200]}, address)
        adv.start()
        NetWatch([adv], fixed=bool(args.advertise_ip) or args.host not in ("0.0.0.0", "")).start()
    from urllib.parse import urlencode

    params = {"url": f"http://{address}:{args.port}/v1", "model": public_name, "name": socket.gethostname()}
    if sp.key:
        params["key"] = sp.key
    print(f"\nOpenAI-compatible API: http://{address}:{args.port}/v1  (model: {public_name})")
    dash = None
    if not args.no_dashboard:
        dash = Dashboard(args, sup, probe(bench=False), router=router, big_base=big_base, hosts=hosts)
    updater = UpdateCoordinator(sup, router, hosts, dash, sp.key)
    updater.start()
    if sp.key and args.auto_pair == "on":
        Pairer(sp.key, sup).start()
    if dash:
        dash.updater = updater
        if dash.start():
            print(f"Dashboard:             http://{address}:{args.dashboard_port}/"
                  + ("  (log in with the API key)" if sp.key else ""))
    show_qr(f"privatelm://server?{urlencode(params)}")
    if sup.enabled:
        log("Rebalancing on: new or lost workers lead to a new plan when the server is idle "
            "(--rebalance off or the dashboard switches it off)")
    sup.run([adv] if adv else [], [fast_proc] if fast_proc else [])


# ── Autotune ─────────────────────────────────────────────────────────────────
#
# The planner computes a split; the autotune measures it. It starts the
# planned server a few times with other settings (batch size, CPU threads,
# the CPU's share of the MoE expert cache misses), one setting after the
# other, and keeps what answers a typical agent turn fastest: reading a long
# prompt and writing an answer. Saved per model and slot; every later start
# uses it.
TUNE_STATE = CONFIG_DIR / "tune.json"
TUNE_PROMPT, TUNE_GEN = 3000, 160  # a typical opencode turn: long prompt, short answer


def tune_label(flags: dict) -> str:
    parts = []
    for k, v in flags.items():
        if k == "-sm" and v == "tensor":
            parts.append("Tensor Split")
        elif k == "--numa":
            parts.append("NUMA verteilt")
        elif k == "-lm":
            parts.append({"dio": "Direct I/O", "mlock": "Experten fest im RAM (mlock)",
                          "none": "Modell im RAM (ohne mmap)"}.get(str(v), f"-lm {v}"))
        elif k == "--moe-cache-cpu-share":
            parts.append(f"CPU-Anteil {v}")
        elif k == "--moe-cache-mib":
            parts.append(f"Cache {int(v):,} MB".replace(",", "."))
        elif k == "--tensor-split":
            if flags.get("-sm") != "tensor":
                parts.append("über alle GPUs")
        else:
            parts.append(f"{k} {v}")
    return ", ".join(parts) or "Plan"


def tune_lookup(model: str, slot: str = "") -> dict:
    try:
        return json.loads(TUNE_STATE.read_text()).get(f"{Path(model).resolve()}|{slot}") or {}
    except (OSError, ValueError, AttributeError):
        return {}


def tune_save(model: str, slot: str, entry: Optional[dict]) -> None:
    try:
        data = json.loads(TUNE_STATE.read_text())
    except (OSError, ValueError):
        data = {}
    key = f"{Path(model).resolve()}|{slot}"
    if entry is None:
        data.pop(key, None)
    else:
        data[key] = entry
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    TUNE_STATE.write_text(json.dumps(data, indent=1))


def apply_tune(cmd: list[str], flags: dict) -> list[str]:
    """Sets each flag in the command (replacing its value), skipping flags
    that don't apply to this plan (the CPU share without the expert cache)."""
    for flag, value in flags.items():
        if flag in ("--moe-cache-cpu-share", "-lm") and "--cpu-moe" not in cmd:
            continue
        if flag == "--tensor-split" and len(str(value).split(",")) != len(_gpu_split(cmd) or [0]):
            continue  # the GPUs changed since the autotune
        if flag == "-sm" and not (_gpu_split(cmd) and _tensor_ok(cmd)):
            continue  # the plan no longer fits tensor split (CPU part, KV cache, workers)
        if flag == "--moe-cache-mib" and flag in cmd:
            # Never more than the plan has room for now: the autotune measured
            # without what came since (the image part, a longer context …).
            try:
                value = min(int(value), int(cmd[cmd.index(flag) + 1]))
            except (ValueError, IndexError):
                pass
        if flag in cmd:
            i = cmd.index(flag)
            if i + 1 < len(cmd):
                cmd[i + 1] = str(value)
        else:
            cmd += [flag, str(value)]
    return cmd


def _gpu_split(cmd: list[str]) -> list[int]:
    """The planned layers per local GPU (--tensor-split), [] with workers or one GPU."""
    if "--rpc" in cmd or "--tensor-split" not in cmd:
        return []
    try:
        ts = [int(x) for x in cmd[cmd.index("--tensor-split") + 1].split(",")]
    except (ValueError, IndexError):
        return []
    return ts if len(ts) >= 2 else []


def _tensor_ok(cmd: list[str]) -> bool:
    """llama.cpp's tensor split: all on GPUs, no quantized KV cache, no MoE on the CPU."""
    return not any(f in cmd for f in ("--cpu-moe", "--n-cpu-moe", "-ctk", "--rpc")) and \
        not any(re.search(r"=CPU$", x) and "ple" not in x and "token_embd" not in x and "output" not in x
                for x in cmd)


def _tune_variants(cmd: list[str]) -> list[tuple[str, list]]:
    """Settings to try, each a list of values (None: the plan as it is); a
    value is one flag's value, or a dict of flags set together."""
    dims: list[tuple[str, list]] = []
    ts = _gpu_split(cmd)
    if ts:
        # Several GPUs here. Layer split over all of them reads long prompts
        # faster even when the model fits on one (but writes no faster);
        # tensor split writes 1.2-1.4x faster with dense models on fast PCIe
        # links, reads slower, and hurts MoE models. Measured, not guessed.
        even = ",".join("1" for _ in ts)
        layouts: list = [None]
        if sum(1 for c in ts if c) < len(ts):
            layouts.append({"--tensor-split": even})
        dense = True
        try:
            mi = cmd.index("-m")
            dense = not gguf_info(cmd[mi + 1], 512).is_moe
        except (ValueError, IndexError, OSError, SystemExit, struct.error):
            pass
        if dense and _tensor_ok(cmd):
            layouts.append({"-sm": "tensor", "--tensor-split": even})
        if len(layouts) > 1:
            dims.append(("layout", layouts))
    if "--cpu-moe" in cmd:
        # Experts in RAM feed the GPU's expert cache. Memory-mapped (the
        # default) they aren't pinned and upload slowly; direct I/O or mlock
        # pins them (measured on Qwen3.8-Flash-Next: up to +63 %). The CPU
        # share decides how many cache misses the CPU computes itself.
        # "none" reads the model into RAM (pinned): the best mode in a 12 GB
        # test with llama.cpp 1.0 (writing +63 %, reading +88 %), with CPU
        # share 0. Every one of these needs the whole model in RAM.
        try:
            size_mb = sum(Path(p).stat().st_size for p in gguf_shards(cmd[cmd.index("-m") + 1])) / 2**20
        except Exception:  # noqa: BLE001 - unknown: assume it fits
            size_mb = 0
        if host_available_mb() > size_mb * 1.1 + HOST_RESERVE_MB:
            dims.append(("-lm", [None, "none", "dio", "mlock"]))
        dims.append(("--moe-cache-cpu-share", [None, 0, 0.5, 0.95]))
    dims.append(("-ub", [None, 1024, 2048]))
    cpu_work = "--cpu-moe" in cmd or "--n-cpu-moe" in cmd or \
        ("-ngl" in cmd and cmd[cmd.index("-ngl") + 1] == "0")
    if not cpu_work and "-ngl" in cmd and "-m" in cmd:
        try:  # some layers in RAM (long context leaves fewer on the GPUs): the CPU computes them
            cpu_work = int(cmd[cmd.index("-ngl") + 1]) <= gguf_info(cmd[cmd.index("-m") + 1], 2048).n_layer
        except Exception:  # noqa: BLE001 - only decides which variants to try
            pass
    if cpu_work:
        cores = os.cpu_count() or 4
        phys = max(1, cores // 2)
        dims.append(("-t", [None, phys] + ([cores] if cores != phys else [])))
        # Several NUMA nodes (EPYC Naples always has four, later ones with
        # NPS2/NPS4): threads and memory spread over the nodes can read the
        # experts faster than whatever the kernel does.
        if numa_nodes() > 1:
            dims.append(("--numa", [None, "distribute"]))
    return dims


def numa_nodes() -> int:
    try:
        return len([p for p in Path("/sys/devices/system/node").glob("node[0-9]*")])
    except OSError:
        return 1


def tune_bench(base: str, key: str, timeout: float = 900) -> dict:
    """Reads a long prompt and writes an answer: prompt and generation speed."""
    call = _http(base, key, "big", timeout)
    per = len(call("/tokenize", {"content": FILLER}).get("tokens", [])) or 30
    n_ctx = call("/props").get("default_generation_settings", {}).get("n_ctx", 0) or 4096
    want = max(256, min(TUNE_PROMPT, n_ctx - TUNE_GEN - 64))
    prompt = FILLER * max(1, want // per) + "\nContinue the log with a new entry:"
    call("/completion", {"prompt": "Hello", "n_predict": 4, "cache_prompt": False})  # warm-up
    t = call("/completion", {"prompt": prompt, "n_predict": TUNE_GEN, "ignore_eos": True, "cache_prompt": False,
                             "temperature": 0.7, "seed": 42}).get("timings", {})
    pp, tg = float(t.get("prompt_per_second") or 0), float(t.get("predicted_per_second") or 0)
    n_p, n_g = int(t.get("prompt_n") or want), int(t.get("predicted_n") or TUNE_GEN)
    secs = (n_p / pp if pp else 1e9) + (n_g / tg if tg else 1e9)
    return {"pp": round(pp, 1), "tg": round(tg, 2), "secs": round(secs, 2)}


def _bench_watched(base: str, key: str, limit: float, proc, tail, stop) -> dict:
    """tune_bench, watching the server meanwhile: when it crashes the answer
    never comes (and a crash reporter like Ubuntu's apport can keep the dying
    process around for many minutes while it dumps 80 GB), so it's killed and
    the variant counts as crashed."""
    import threading
    import urllib.request

    out: dict = {}

    def run() -> None:
        try:
            out["r"] = tune_bench(base, key, timeout=limit)
        except (OSError, SystemExit, ValueError) as e:
            out["e"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    fails = 0
    while t.is_alive():
        t.join(5)
        if not t.is_alive():
            break
        if stop():
            proc.kill()
            raise OSError("abgebrochen")
        alive = proc.poll() is None
        if alive:
            try:
                with urllib.request.urlopen(base + "/health", timeout=5):
                    pass
                fails = 0
            except OSError as e:
                fails += 0 if "503" in str(e) else 1  # 503: busy, still alive
        if not alive or fails >= 3:
            proc.kill()
            t.join(10)
            why = server_error(tail)
            raise OSError("abgestürzt" + (f": {why}" if why else ""))
    if "e" in out:
        raise out["e"]
    return out.get("r", {})


def autotune(base_cmd: list[str], key: str, port: int, progress=None, cancelled=None,
             load_timeout: float = 3600) -> dict:
    """Measures the variants one setting at a time, keeping the best of each.
    base_cmd is the planned command (its --port is replaced). Returns
    {"flags", "score", "results"}; raises RuntimeError if nothing ran."""
    say = progress or (lambda *_: None)
    stop = cancelled or (lambda: False)
    moe = None
    if "--cpu-moe" in base_cmd and "-m" in base_cmd:
        # First the expert cache: llama.cpp's own test picks its size and CPU
        # share (6 starts); the variants below build on it.
        say("Experten-Cache: llama.cpp misst Cache-Größe und CPU-Anteil (6 Starts) …", 0, 0)
        try:
            mib, share, _ = moe_cache_tune(base_cmd, base_cmd[base_cmd.index("-m") + 1], cancelled=stop)
            base_cmd = apply_tune(list(base_cmd), {"--moe-cache-mib": mib, "--moe-cache-cpu-share": share})
            moe = {"mib": mib, "share": share}
            log(f"Autotune: expert cache {mib} MiB, CPU share {share:g}")
        except RuntimeError as e:
            if stop():
                raise
            log(f"Autotune: expert cache test skipped ({e})")
            moe = {"error": str(e)[:200]}
    base_cmd = apply_tune(list(base_cmd), {"--port": port, "--host": "127.0.0.1"})
    dims = _tune_variants(base_cmd)
    total = 1 + sum(len(v) - 1 for _, v in dims)
    results: list[dict] = []
    best_flags: dict = {}
    seen: dict[str, dict] = {}

    def trial(flags: dict) -> Optional[dict]:
        r = trial_once(flags)
        # A larger batch (-ub) or pinned experts need more GPU memory than the
        # plan left beside the expert cache: "cudaMalloc failed: out of memory"
        # at the start, or "CUDA error: out of memory" in the first long
        # prompt. Not a slow variant, a too-large cache: try it again with
        # less cache (up to twice) before giving up on it.
        cache = None
        if "--moe-cache-mib" in flags:
            cache = int(flags["--moe-cache-mib"])
        elif "--moe-cache-mib" in base_cmd:
            try:
                cache = int(base_cmd[base_cmd.index("--moe-cache-mib") + 1])
            except (ValueError, IndexError):
                cache = None
        for frac in (0.75, 0.5):
            if not (r and cache and "out of memory" in (r.get("error") or "").lower()) or stop():
                break
            mib = int(cache * frac)
            if mib < MOE_CACHE_MIN_MB:
                break
            r2 = trial_once({**flags, "--moe-cache-mib": mib})
            if r2 and "secs" in r2:
                return r2
            r = r2 or r
        return r

    def trial_once(flags: dict) -> Optional[dict]:
        sig = json.dumps(flags, sort_keys=True)
        if sig in seen:
            return seen[sig]
        n = len(results) + 1
        label = tune_label(flags)
        top = max(total, n)
        say(f"{n}/{top}: {label} – lädt …", n, top)
        cmd = apply_tune(list(base_cmd), flags)
        proc, tail = spawn_logged(cmd)
        r: dict = {"flags": dict(flags), "label": label}
        try:
            if not _wait_healthy(f"http://127.0.0.1:{port}", proc, timeout=load_timeout):
                why = server_error(tail)
                r["error"] = f"startet nicht (Code {proc.poll()})" + (f": {why}" if why else "")
            elif not stop():
                say(f"{n}/{top}: {label} – misst …", n, top)
                # a variant much slower than the plan is not worth waiting for:
                # three times the plan's time (at least 3 minutes), else 15 minutes
                limit = max(180.0, 3 * base_secs[0]) if base_secs else 900.0
                r.update(_bench_watched(f"http://127.0.0.1:{port}", key, limit, proc, tail, stop))
        except (OSError, SystemExit, ValueError) as e:
            r["error"] = ("viel langsamer als der Plan, abgebrochen" if "timed out" in str(e).lower()
                          else str(e)[:200] or "Messung fehlgeschlagen")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        results.append(r)
        seen[sig] = r
        log(f"Autotune {label}: " + (r.get("error") or f"{r['pp']} t/s prompt, {r['tg']} t/s answer, {r['secs']} s"))
        return r

    base_secs: list[float] = []
    base = trial({})
    if base and "secs" in base:
        base_secs.append(base["secs"])
    if stop():
        raise RuntimeError("abgebrochen")
    best = base if base and "secs" in base else None
    for flag, values in dims:
        for v in values[1:]:
            if stop():
                raise RuntimeError("abgebrochen")
            r = trial({**best_flags, **(v if isinstance(v, dict) else {flag: v})})
            if r and "secs" in r and (best is None or r["secs"] < best["secs"] * 0.98):  # 2 %: noise
                best, best_flags = r, dict(r["flags"])
    if best is None:
        raise RuntimeError("keine Variante ist gestartet: " + (results[0].get("error") or ""))
    label = tune_label(best_flags)
    if moe and "mib" in moe and "--moe-cache-mib" not in best_flags:
        label = f"Cache {moe['mib']:,} MB".replace(",", ".") + (f", CPU-Anteil {moe['share']:g}"
                                                                 if "--moe-cache-cpu-share" not in best_flags else "") \
            + ("" if label == "Plan" else ", " + label)
    return {"flags": best_flags, "label": label, "moe": moe, "score": {k: best[k] for k in ("pp", "tg", "secs")},
            "base": {k: base[k] for k in ("pp", "tg", "secs")} if base and "secs" in base else None,
            "results": results, "at": int(time.time())}


def cmd_tune(args) -> None:
    """myrmid tune: the autotune for the model serve would load here (stop
    the service first: the GPU memory is needed)."""
    args.host, args.no_advertise, args.workers, args.no_tune = "127.0.0.1", True, "off", True
    try:
        sp = build_server_fitting(args, quiet=False, exit_on_fail=True)
    except PlanTooBig as e:
        die(str(e), PLAN_FAILED)
    res = autotune(sp.cmd, sp.key, args.port, lambda text, *_: log(text))
    tune_save(args.model, "", res)
    print(f"\nBest: {res['flags'] or 'the plan as it is'} – {res['score']['pp']} t/s prompt, "
          f"{res['score']['tg']} t/s answer. Saved; serve uses it from now on.")


def moe_cache_tune(cmd_full: list[str], model: str, max_mib: Optional[int] = None,
                   cancelled=None) -> tuple[int, float, str]:
    """llama.cpp's moe-cache-tune.py on a planned command: the best expert
    cache size and CPU share for this PC (saved to moe-tune.json, which the
    planner uses). Returns (MiB, share, the script's summary). Raises
    RuntimeError when it can't."""
    try:
        script = find_bin("moe-cache-tune.py")
    except SystemExit:
        raise RuntimeError("moe-cache-tune.py fehlt neben llama-server (build.sh erneut ausführen)") from None
    cmd, skip = [], 0
    for a in cmd_full:  # the script sets cache, share, host and port itself
        if skip:
            skip -= 1
            continue
        if a in ("--moe-cache-mib", "--moe-cache-cpu-share", "--host", "--port", "--api-key"):
            skip = 1
            continue
        cmd.append(a)
    if "--cpu-moe" not in cmd:
        raise RuntimeError("kein MoE-Modell mit Experten im RAM")
    out = CONFIG_DIR / "moe-tune-runs"
    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([sys.executable, script, "--out", str(out)] + (["--max-mib", str(max_mib)] if max_mib else [])
                            + ["--"] + cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    import threading

    outs: dict = {}
    t = threading.Thread(target=lambda: outs.update(zip(("out", "err"), proc.communicate())), daemon=True)
    t.start()
    while t.is_alive():
        t.join(2)
        if cancelled and cancelled():
            try:
                os.killpg(proc.pid, signal.SIGTERM)  # the script and the server it started
            except ProcessLookupError:
                pass
            t.join(30)
            raise RuntimeError("abgebrochen")
    stdout, stderr = outs.get("out", ""), outs.get("err", "")
    if "all experts fit on" in stdout:
        raise RuntimeError("alle Experten passen auf die GPU: kein Cache nötig")
    found = re.search(r"--moe-cache-mib (\d+) --moe-cache-cpu-share ([0-9.]+)", stdout)
    if proc.returncode != 0 or not found:
        raise RuntimeError("Cache-Test fehlgeschlagen: " + (stderr or stdout)[-600:].strip())
    mib, share = int(found.group(1)), float(found.group(2))
    try:
        data = json.loads(MOE_TUNE_STATE.read_text())
    except (OSError, ValueError):
        data = {}
    data[str(Path(model).expanduser().resolve())] = {"mib": mib, "share": share, "at": int(time.time())}
    MOE_TUNE_STATE.write_text(json.dumps(data, indent=1))
    return mib, share, stdout


def cmd_tune_moe(args) -> None:
    """Runs llama.cpp's moe-cache-tune.py on the plan serve would use here:
    it starts the server a few times at two cache sizes and three CPU shares,
    fits this PC's upload and CPU speeds, and recommends both values. serve
    uses them from then on (moe-tune.json)."""
    script = find_bin("moe-cache-tune.py")
    if not Path(script).is_file():
        die("moe-cache-tune.py not found next to llama-server; run build.sh again")
    args.host, args.no_advertise, args.workers = "127.0.0.1", True, "off"
    args.moe_cache, args.moe_cpu_share = "auto", None
    try:
        sp = build_server(args)
    except PlanTooBig as e:
        die(str(e), PLAN_FAILED)
    if "--cpu-moe" not in sp.cmd:
        die("This model doesn't need the MoE cache here: it fits on the GPU(s), or it isn't MoE.")
    log("Tuning the MoE cache: the server starts 6 times, this takes a few minutes (mostly loading)...")
    try:
        mib, share, report = moe_cache_tune(sp.cmd, args.model, args.max_mib)
    except RuntimeError as e:
        die(str(e))
    print(report[-4000:])
    print(f"\nSaved: cache {mib} MiB, CPU share {share:g}. serve uses them for this model from now on "
          "(restart the service).")


def cmd_tune_mtp(args) -> None:
    """Starts the server once per MTP depth and measures it at the
    temperature you actually use: a depth tuned at temperature 0 (what most
    benchmarks run) can be slower at temperature 1, because fewer drafted
    tokens are accepted."""
    depths = [int(x) for x in args.depths.split(",")]
    args.host, args.no_advertise = "127.0.0.1", True
    if any(depths) and not gguf_info(str(Path(args.model).expanduser()), args.ctx).n_nextn:
        die("This model has no MTP layers (nextn_predict_layers = 0); MTP needs a model that ships them.")
    results = []
    for depth in depths:
        args.mtp = depth
        try:
            sp = build_server(args, quiet=depth != depths[0])
        except PlanTooBig as e:
            die(str(e), PLAN_FAILED)
        base = f"http://127.0.0.1:{args.port}"
        log(f"MTP depth {depth}: starting server...")
        proc = subprocess.Popen(sp.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not _wait_healthy(base, proc, timeout=args.load_timeout):
                log(f"depth {depth}: server did not start (try it with myrmid serve --mtp {depth})")
                continue
            r = measure(base, sp.key, None, args.temp, args.tokens, args.context, runs=args.runs)
            results.append((depth, r))
            acc = f", accepted {r['acceptance']*100:.0f}%" if r.get("acceptance") is not None else ""
            log(f"depth {depth}: {r['tps']:.1f} tokens/s{acc}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    if not results:
        die("No depth could be measured.")
    best = max(results, key=lambda x: x[1]["tps"])
    print(f"\nMTP at temperature {args.temp}, context ~{args.context} tokens:")
    for depth, r in results:
        acc = f"{r['acceptance']*100:5.0f}%" if r.get("acceptance") is not None else "    -"
        print(f"  depth {depth}: {r['tps']:6.1f} tokens/s   accepted {acc}" + ("   <- best" if (depth, r) == best else ""))
    print(f"\nUse: myrmid serve -m {args.model} --mtp {best[0]}" if best[0] else
          "\nMTP doesn't pay off at this temperature: serve without --mtp.")


def spawn_logged(cmd: list[str]):
    """Starts llama-server with its output passed on to our log (journal) and
    the last lines kept, so a failed start can say why."""
    import collections
    import threading

    tail: collections.deque = collections.deque(maxlen=300)

    def no_core() -> None:
        # No core dump on a crash: crash reporters (Ubuntu's apport) spent many
        # minutes writing tens of GB for a crashed llama-server while it hung.
        import resource
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (ValueError, OSError):
            pass
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                            bufsize=1, preexec_fn=no_core)

    def pump() -> None:
        for line in proc.stdout:
            tail.append(line.rstrip())
            sys.stderr.write(line)
    threading.Thread(target=pump, daemon=True).start()
    return proc, tail


def server_error(tail) -> str:
    """The lines of llama-server's output that tell why it stopped."""
    generic = ("fit_params", "failed to create context", "failed to create_context", "exiting due to",
               "failed to load model", "error loading model'", "main: exiting")
    seen, out = set(), []
    for x in list(tail):
        if not re.search(r"(^|\s)E\s|error|failed|out of memory|cannot|unable|not enough", x, re.I):
            continue
        if any(g in x for g in generic):
            continue
        t = re.sub(r"^[\d.]+\s+[EWI]\s+", "", x).strip()
        if t not in seen:
            seen.add(t)
            out.append(t)
    if not out:  # only the generic lines: better than nothing
        out = [re.sub(r"^[\d.]+\s+[EWI]\s+", "", x).strip() for x in list(tail) if re.search(r"(^|\s)E\s", x)][-2:]
    return " | ".join(out[:3])[:500]


def _wait_healthy(base: str, proc: subprocess.Popen, timeout: float) -> bool:
    import urllib.request

    t_end = time.time() + timeout
    while time.time() < t_end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(base + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(2)
    return False


def cmd_scan(args) -> None:
    peers = scan(args.timeout)
    if args.json:
        print(json.dumps([{"kind": p.kind, "name": p.name, "host": p.host, "port": p.port, "txt": p.txt}
                          for p in peers]))
        return
    if not peers:
        print("Nothing found. mDNS may be blocked (guest Wi-Fi, client isolation, VPN).")
        return
    for p in peers:
        if p.kind == "worker":
            kind = p.txt.get("kind", "phone")
            note = "" if p.txt.get("v") == RPC_VERSION else \
                f"  !! speaks {p.txt.get('v') or '?'}, this cluster {RPC_VERSION}: " + \
                ("needs the MyrmidLM app of this release" if kind == "phone" else "update it") + " (not used)"
            print(f"worker  {p.endpoint:<22} {kind:<5} {p.ram_mb or '?':>6} MB "
                  f"{p.bandwidth or 0:>6.1f} GB/s  {p.txt.get('model', p.name)}{note}")
        elif p.kind == "host":
            gpu = p.txt.get("gpu") or "?"
            state = "  (waits to be taken into a cluster)" if p.txt.get("pair") == "1" else ""
            print(f"host    {p.endpoint:<22} {p.txt.get('host') or p.name}, {gpu}, "
                  f"models for the router on port {p.txt.get('api', HOST_API_PORT)}{state}")
        else:
            print(f"server  {p.endpoint:<22} http://{p.endpoint}{p.txt.get('path', '/v1')}  "
                  f"model {p.txt.get('model', '?')}")


def _net_bytes(ifaces: Optional[list[str]]) -> tuple[int, int]:
    """(received, sent) bytes over all interfaces but loopback, or the given
    ones. Both directions: a one-way counter misses the scores coming back."""
    rx = tx = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, data = line.split(":", 1)
        name = name.strip()
        if (ifaces and name not in ifaces) or (not ifaces and name == "lo"):
            continue
        f = data.split()
        rx += int(f[0])
        tx += int(f[8])
    return rx, tx


def _http(base: str, key: str, route: str = "auto", timeout: float = 900):
    import urllib.request

    headers = {"Content-Type": "application/json"}
    if route != "auto":
        headers["X-Myrmid-Route"] = route  # with the router: measure this model
    if key:
        headers["Authorization"] = f"Bearer {key}"

    def call(path: str, body: Optional[dict] = None) -> dict:
        import urllib.error

        req = urllib.request.Request(base + path, headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code == 401:
                die("The server wants an API key: --api-key KEY (myrmid serve printed it)")
            die(f"Server answered {e.code} on {path}: {detail}")

    return call


FILLER = ("The lighthouse keeper wrote in his log every evening, noting the weather, the ships "
          "that passed, the state of the lamp and the small events of the island. ")


def measure(base: str, key: str, ifaces: Optional[list[str]], temp: float, tokens: int,
            context: int, runs: int = 1, route: str = "big", timeout: float = 900) -> dict:
    """Generation speed and network traffic per token (both directions:
    the difference between a 1-token and an N-token run, so the prompt's
    traffic drops out). context = rough prompt length in tokens: a full
    context is slower, and that's where workers' extra memory pays off."""
    call = _http(base, key, route, timeout)
    try:
        meta = (call("/v1/models").get("data") or [{}])[0].get("meta") or {}
    except OSError as e:
        die(f"No server at {base}: {e}")
    tail = "\nContinue the log with a new entry:"
    prompt = tail
    if context > 0:
        try:
            n_ctx = call("/props").get("default_generation_settings", {}).get("n_ctx", 0)
        except SystemExit:
            n_ctx = 0
        if n_ctx:
            room = n_ctx - tokens - 64
            if context > room:
                log(f"--context {context} doesn't fit the server's {n_ctx}-token context with "
                    f"{tokens} new tokens; using {max(0, room)}")
                context = max(0, room)
        per = len(call("/tokenize", {"content": FILLER}).get("tokens", [])) or 30
        prompt = FILLER * max(0, context // per) + tail

    def run(n: int) -> tuple[dict, int, int]:
        rx0, tx0 = _net_bytes(ifaces)
        res = call("/completion", {"prompt": prompt, "n_predict": n, "ignore_eos": True,
                                   "cache_prompt": False, "temperature": temp, "seed": 42})
        rx1, tx1 = _net_bytes(ifaces)
        return res.get("timings", {}), rx1 - rx0, tx1 - tx0

    run(4)  # warm-up
    _, rx1, tx1 = run(1)
    tps, per_rx, per_tx, drafted, accepted, n = [], 0.0, 0.0, 0, 0, tokens
    for _ in range(max(1, runs)):
        t, rxn, txn = run(tokens)
        n = t.get("predicted_n") or tokens
        tps.append(t.get("predicted_per_second", 0.0))
        per_rx += max(0, rxn - rx1) / max(1, n - 1)
        per_tx += max(0, txn - tx1) / max(1, n - 1)
        drafted += t.get("draft_n", 0) or 0
        accepted += t.get("draft_n_accepted", 0) or 0
    k = max(1, runs)
    return {"tps": sum(tps) / len(tps), "per_rx": per_rx / k, "per_tx": per_tx / k, "n": n, "timings": t,
            "prompt_tokens": None, "acceptance": (accepted / drafted) if drafted else None,
            "n_vocab": meta.get("n_vocab", 0), "n_embd": meta.get("n_embd", 0)}


def cmd_bench(args) -> None:
    base = args.url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    key = args.api_key if args.api_key is not None else (
        _api_key() if (CONFIG_DIR / "api_key").exists() else "")
    ifaces = args.iface.split(",") if args.iface else None
    log(f"Measuring at temperature {args.temp}, context ~{args.context} tokens...")
    r = measure(base, key, ifaces, args.temp, args.tokens, args.context, args.runs, args.route)
    per = r["per_rx"] + r["per_tx"]
    print(f"Generation:   {r['tps']:.1f} tokens/s ({r['n']} tokens, temperature {args.temp}, "
          f"context ~{args.context})")
    if r["acceptance"] is not None:
        print(f"MTP/draft:    {r['acceptance']*100:.0f}% of drafted tokens accepted "
              "(MTP depth: myrmid tune-mtp; draft model: serve --draft-max)")
    print(f"Network:      {per/1024:.0f} KB per token  (in {r['per_rx']/1024:.0f} KB, out {r['per_tx']/1024:.0f} KB)")
    n_vocab, n_embd = r["n_vocab"], r["n_embd"]
    if not n_vocab:
        return
    logits = n_vocab * 4
    act = max(1, n_embd) * 4
    print(f"Reference:    one hand-off of activations ~{act/1024:.0f} KB, "
          f"output scores {logits/1024:.0f} KB ({n_vocab} tokens x 4 bytes)")
    if per < 2048:
        print("Verdict:      no traffic per token: the model runs on this PC alone.")
    elif r["per_rx"] >= 0.8 * logits:
        print("Verdict:      the output head sits on a worker: its scores come back every token.\n"
              "              Restart with myrmid serve (it keeps the head on this PC),\n"
              "              or give the head's device the last place in -dev / --rpc order.")
    elif per > 64 * act + 256 * 1024:
        print("Verdict:      far more traffic than a few hand-offs: layers are probably\n"
              "              interleaved between machines. Check the device order (-dev).")
    else:
        print("Verdict:      fine: activations hand-offs only, the output head is local.")


def _api_key() -> str:
    path = CONFIG_DIR / "api_key"
    if not path.exists():
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(24))
        path.chmod(0o600)
    return path.read_text().strip()


def _wait(procs, advs, also_stop: Optional[list] = None) -> None:
    """Runs until a child exits or we're stopped, then stops everything
    (also_stop: helpers whose exit doesn't end the run)."""
    if isinstance(procs, subprocess.Popen):
        procs = [procs]
    if advs is None:
        advs = []
    elif isinstance(advs, Advertiser):
        advs = [advs]
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    code = 0
    try:
        while not stopping:
            done = [p for p in procs if p.poll() is not None]
            if done:
                code = done[0].returncode or 1
                break
            time.sleep(0.5)
    finally:
        procs = list(procs) + list(also_stop or [])
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        for a in advs:
            a.stop()
    sys.exit(0 if stopping else code)


# ── Calibration ──────────────────────────────────────────────────────────────
#
# The planner estimates each device's speed from its memory bandwidth. Real
# speed differs (compute, drivers, throttling, the phone's CPU), so the
# master measures: every finished request on its model reports how long one
# pass of the model took (llama-server's timings; with a draft model or MTP
# per verified pass). Per plan that gives one equation
#     measured = network + sum over devices (layers x read / speed) x k
# with one unknown factor k per device. Several plans (rebalancing adds
# them) pin the factors down; ridge regression towards 1 keeps a device's
# factor at its estimate until measurements say otherwise. The planner then
# uses speed / k. Factors live in calibration.json, per device.

CALIB_STATE = CONFIG_DIR / "calibration.json"
CALIB_RIDGE = 0.05  # pull towards the estimate (relative units)
CALIB_MIN_TOKENS = 16  # shorter answers say little
CALIB_K_RANGE = (0.2, 5.0)


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (small systems)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            continue
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c and m[r][c]:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] if abs(m[i][i]) > 1e-12 else 1.0 for i in range(n)]


class Calibration:
    def __init__(self, path: Path = CALIB_STATE):
        import threading

        self.path = path
        self.lock = threading.Lock()
        self.k: dict[str, float] = {}  # device key -> time factor (2: twice as slow as estimated)
        self.labels: dict[str, str] = {}
        self.plans: dict[str, dict] = {}  # plan signature -> a, other, t (smoothed), n, est
        try:
            d = json.loads(path.read_text())
            self.k, self.labels, self.plans = d.get("k", {}), d.get("labels", {}), d.get("plans", {})
        except (OSError, ValueError):
            pass

    def factor(self, key: str) -> float:
        """Speed multiplier for the planner (1/k)."""
        return 1.0 / self.k.get(key, 1.0)

    def save(self) -> None:
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"k": self.k, "labels": self.labels, "plans": self.plans}, indent=1))
        except OSError as e:
            log(f"Calibration: could not save ({e})")

    @staticmethod
    def terms(units: list[Unit], m: ModelInfo, out_label: str) -> tuple[dict[str, float], float]:
        """Per device key: seconds per pass at the estimated speed (a), and
        the part that doesn't depend on device speed (network)."""
        a: dict[str, float] = {}
        other = 0.0
        for u in units:
            if not u.key:
                continue
            base = u.base_speed or u.speed
            if u.layers:
                a[u.key] = a.get(u.key, 0.0) + u.layers * m.read_mb() / 1024 / base
                if u.remote:
                    other += 2 * u.rtt_s + HOP_OVERHEAD_S + 2 * m.n_embd * 4 / 2**20 / u.net_mbps
            if u.label == out_label:
                a[u.key] = a.get(u.key, 0.0) + m.output_mb / 1024 / base
                if u.remote:
                    other += m.n_vocab * 4 / 2**20 / u.net_mbps
        return a, other

    @staticmethod
    def signature(units: list[Unit]) -> str:
        return ",".join(sorted(f"{u.key}={u.layers}" for u in units if u.layers and u.key))

    def predicted(self, units: list[Unit], m: ModelInfo, out_label: str) -> float:
        a, other = self.terms(units, m, out_label)
        return other + sum(v * self.k.get(key, 1.0) for key, v in a.items())

    def observe(self, units: list[Unit], m: ModelInfo, out_label: str, seconds_per_pass: float) -> Optional[dict]:
        """Adds a measurement of the plan that is running; returns the plan's
        record (estimate before, measured) when the factors changed."""
        a, other = self.terms(units, m, out_label)
        if not a or seconds_per_pass <= 0:
            return None
        sig = self.signature(units)
        with self.lock:
            for u in units:
                if u.key:
                    self.labels[u.key] = u.label
            rec = self.plans.get(sig) or {"a": a, "other": other, "t": seconds_per_pass, "n": 0}
            n = rec["n"] + 1
            rec["t"] = rec["t"] + (seconds_per_pass - rec["t"]) / min(n, 20)  # running mean, then smoothing
            rec.update(a=a, other=other, n=n, at=int(time.time()))
            self.plans[sig] = rec
            if len(self.plans) > 30:
                oldest = min(self.plans, key=lambda s: self.plans[s].get("at", 0))
                del self.plans[oldest]
            self._fit()
        return rec

    def _fit(self) -> None:
        keys = sorted({k for rec in self.plans.values() for k in rec["a"]})
        if not keys:
            return
        idx = {k: i for i, k in enumerate(keys)}
        n = len(keys)
        ata = [[0.0] * n for _ in range(n)]
        atb = [0.0] * n
        for rec in self.plans.values():
            t = rec["t"]
            w = min(rec["n"], 10) ** 0.5  # repeated measurements count more, up to a point
            row = [0.0] * n
            for k, v in rec["a"].items():
                row[idx[k]] = v / t
            r = (t - rec["other"]) / t
            for i in range(n):
                if row[i]:
                    atb[i] += w * row[i] * r
                    for j in range(n):
                        ata[i][j] += w * row[i] * row[j]
        for i in range(n):
            ata[i][i] += CALIB_RIDGE
            atb[i] += CALIB_RIDGE * 1.0
        x = _solve(ata, atb)
        lo, hi = CALIB_K_RANGE
        for k, v in zip(keys, x):
            self.k[k] = round(min(hi, max(lo, v)), 3)

    def measured(self, units: list[Unit]) -> Optional[float]:
        rec = self.plans.get(self.signature(units))
        return rec["t"] if rec and rec["n"] >= 3 else None

    def reset(self) -> None:
        with self.lock:
            self.k, self.labels, self.plans = {}, {}, {}
        self.save()


def timings_pass_seconds(t: dict) -> Optional[float]:
    """Seconds per model pass from llama-server's timings: with speculative
    decoding several tokens come out of one pass."""
    n = t.get("predicted_n") or 0
    ms = t.get("predicted_ms") or 0
    if n < CALIB_MIN_TOKENS or ms <= 0:
        return None
    passes = n - (t.get("draft_n_accepted") or 0)
    return ms / 1000 / max(1, passes)


def cmd_calibration(args) -> None:
    c = Calibration()
    if args.reset:
        c.reset()
        print("Calibration reset: the planner uses the estimated speeds again.")
        return
    if not c.k:
        print("No measurements yet. They come from requests to the model (myrmid bench is one).")
        return
    print(f"{'Device':<52} {'measured vs. estimate':>22}")
    for key, k in sorted(c.k.items(), key=lambda x: x[1]):
        print(f"{c.labels.get(key, key)[:52]:<52} {f'{1/k:.2f}x as fast':>22}")
    print(f"\n{len(c.plans)} plan(s) measured. Reset with: myrmid calibration --reset")


# ── Rebalancing ──────────────────────────────────────────────────────────────
#
# The split is planned when llama-server starts. With rebalancing on (the
# default), serve keeps watching the LAN:
#   - a new worker that makes the model faster (by REBALANCE_GAIN) or lets
#     it run with a longer context: new plan as soon as no request runs;
#   - a worker that drops out (llama-server ends when it loses one, or the
#     worker stops answering): new plan with the ones left;
#   - a model that doesn't fit (yet): wait for workers instead of exiting.
# A new plan means reloading the model: workers without a tensor cache
# (phones) get their layers sent again, which over Wi-Fi takes minutes.
# The candidate plan is estimated from the room every device had before the
# server started, so nothing busy is probed while the model is loaded.

REBALANCE_STATE = CONFIG_DIR / "rebalance.json"
REBALANCE_GAIN = 1.15  # estimated speed-up a new plan must bring
REBALANCE_SCAN_S = 30
REBALANCE_MIN_GAP_S = 300  # between switches for speed (lost workers: at once)
REBALANCE_LOST_SCANS = 3  # missed scans before a worker counts as gone
REBALANCE_RETRY_S = 300  # waiting for workers: re-plan at least this often


def _rebalance_initial(arg: str) -> bool:
    if arg in ("on", "off"):
        return arg == "on"
    try:
        return bool(json.loads(REBALANCE_STATE.read_text()).get("enabled", True))
    except (OSError, ValueError):
        return True


def tcp_connected(endpoint: str) -> bool:
    """Whether this PC holds an established TCP connection to host:port
    (llama-server keeps one open to every RPC worker it uses)."""
    host, _, port = endpoint.rpartition(":")
    try:
        want_ip, want_port = socket.inet_aton(socket.gethostbyname(host)), int(port)
    except (OSError, ValueError):
        return False
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        for line in _read(Path(path)).splitlines()[1:]:
            f = line.split()
            if len(f) < 4 or f[3] != "01":
                continue
            ip_hex, _, port_hex = f[2].rpartition(":")
            if int(port_hex, 16) != want_port:
                continue
            if len(ip_hex) == 32 and ip_hex.startswith("0000000000000000FFFF0000"):
                ip_hex = ip_hex[24:]
            if len(ip_hex) == 8 and struct.pack("<I", int(ip_hex, 16)) == want_ip:
                return True
    return False


def apply_calibration(units: list[Unit], calib: "Calibration", quiet: bool = False) -> None:
    """Planner speed = estimated speed x measured factor (see Calibration)."""
    for u in units:
        u.base_speed = u.base_speed or u.speed
        f = calib.factor(u.key) if u.key else 1.0
        u.speed = u.base_speed * f
        if abs(f - 1) > 0.05 and not quiet:
            log(f"Calibration: {u.label} measured at {f:.2f}x its estimate ({u.base_speed:.0f} -> {u.speed:.0f} GB/s)")


def estimate_plan_full(units: list[Unit], model_path: str, ctx: int, out_label: str, prune: bool,
                       calib: Optional["Calibration"] = None,
                       kv: Optional[str] = "f16") -> Optional[tuple[float, list[Unit], ModelInfo]]:
    """(tokens/s the planner expects, the units it would use, the model at
    -c ctx), or None if the model doesn't fit. With calib, speeds use the
    current factors."""
    import dataclasses

    m = gguf_info(model_path, ctx, kv)
    per = m.per_layer_mb()
    trial = []
    for u in units:
        caps = [max(0, int(mb // per)) for mb in u.mem_mb] or [u.capacity_layers]
        trial.append(dataclasses.replace(u, capacity_layers=sum(caps), device_caps=caps, layers=0))
    if calib is not None:
        apply_calibration(trial, calib, quiet=True)
    used = plan(trial, m, prune)
    if not used:
        return None
    out = next((u for u in trial if u.label == out_label and not u.remote), None)
    return 1 / token_time(used, m, out), trial, m


def estimate_plan(units: list[Unit], model_path: str, ctx: int, out_label: str,
                  prune: bool, kv: Optional[str] = "f16") -> Optional[float]:
    """Tokens/s the planner expects for these units at -c ctx, or None if
    the model doesn't fit."""
    r = estimate_plan_full(units, model_path, ctx, out_label, prune, kv=kv)
    return r[0] if r else None


class Supervisor:
    """Owns llama-server for serve: starts it, re-plans when workers come
    or go (if enabled), and waits for workers while the model doesn't fit."""

    def __init__(self, args, enabled: bool):
        import threading

        self.args = args
        self.ctx_auto = args.ctx is None
        self.enabled = enabled
        self.sp: Optional[ServerPlan] = None
        self.proc: Optional[subprocess.Popen] = None
        self.state = "starting"  # running | waiting | switching | stopped
        self.reason = ""
        self.pending: Optional[dict] = None
        self.events: list[dict] = []
        self.lock = threading.RLock()
        self.stopping = False
        self.now_requested = False
        self.last_switch = time.time()
        self.last_scan = 0.0
        self.last_try = 0.0
        self.tried_with: frozenset = frozenset()
        self.evaluated: set = set()  # sets of new workers found not worth a switch
        self.missing: dict[str, int] = {}
        self.lan_seen: set[str] = set()  # worker endpoints in the last scan
        self.ever_seen: set[str] = set()
        self.exit_code = 0
        self.calib = Calibration()
        self.known = Known()
        self.model_job: dict = {}
        self.tune_job: dict = {}  # the autotune running or last run
        self.own = True  # False: router only, no model on this PC
        self.on_own = None  # callback(bool) when that changes
        self.on_new_model = None  # callback(sp) after a model change
        self.last_calib_check = 0.0
        self.last_calib_save = 0.0
        # llama-server's own address (behind the router, if there is one)
        self.big_host, self.big_port = args.host, args.port

    # Events and state -------------------------------------------------------

    def event(self, en: str, de: str) -> None:
        log(en)
        with self.lock:
            self.events.append({"t": int(time.time()), "text": de})
            del self.events[:-20]

    def set_enabled(self, on: bool) -> None:
        with self.lock:
            self.enabled = on
            if not on:
                self.pending = None
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            REBALANCE_STATE.write_text(json.dumps({"enabled": on}))
        except OSError:
            pass
        self.event(f"Rebalancing {'on' if on else 'off'}", f"Automatische Neuverteilung {'an' if on else 'aus'}")

    def api(self, body: dict) -> dict:
        if "enabled" in body:
            self.set_enabled(bool(body["enabled"]))
        if body.get("now"):
            with self.lock:
                if self.state == "waiting":
                    self.last_try = 0.0
                    self.tried_with = frozenset({"?"})
                elif self.state == "running":
                    self.now_requested = True
        return self.info()

    def info(self) -> dict:
        with self.lock:
            return {"enabled": self.enabled, "state": self.state, "reason": self.reason, "own": self.own,
                    "model_job": self.model_progress(),
                    "pending": self.pending, "now_requested": self.now_requested,
                    "events": list(self.events[-8:]), "ctx_auto": self.ctx_auto,
                    "tune_job": self.tune_job or None,
                    "tuned": tune_lookup(self.args.model) or None,
                    "ctx": self.args.ctx, "ctx_max": int(getattr(self.args, "ctx_top", 0) or 0),
                    "ctx_choices": list(CTX_CHOICES), "ctx_train": self._ctx_train(),
                    "kv": getattr(self.args, "kv", "f16"), "kv_choices": list(KV_BYTES),
                    "gain_pct": round((REBALANCE_GAIN - 1) * 100)}

    # Server ------------------------------------------------------------------

    def off_plan(self) -> ServerPlan:
        """Router only: no model here, the key and an empty plan."""
        a = self.args
        key = a.api_key if a.api_key is not None else _api_key()
        return ServerPlan([], "", key, 0.0, {"model": "", "mode": "off", "segments": [], "ctx": 0,
                                             "machines": [{"id": "master", "role": "master",
                                                           "host": socket.gethostname(), "layers": 0}]})

    def master_api(self, body: dict) -> dict:
        """Dashboard: the master's own model on or off (router only)."""
        import threading

        if "own" not in body:
            return self.info()
        on = bool(body["own"])
        with self.lock:
            if self.model_job and self.model_job.get("state") in ("resolving", "downloading", "loading"):
                return {"error": "a model change is running"}
            if self.tune_job.get("state") == "running":
                return {"error": "the autotune is running"}
            if on == self.own:
                return self.info()
            if on and not Path(self.args.model).expanduser().is_file():
                return {"error": "Zuerst unter „Modell“ ein Modell wählen und laden."}
            self.own = on
        save_master_own(on)
        if self.on_own:
            self.on_own(on)
        if on:
            setup_draft(self.args)

            def load() -> None:
                self.replan("Own model on", "Eigenes Modell an, lade es.")
                if self.state == "running" and self.on_new_model:
                    self.on_new_model(self.sp)  # the router learns the model's name
            threading.Thread(target=load, daemon=True).start()
        else:
            self.event("Router only: model unloaded", "Nur Router: eigenes Modell entladen, Anfragen gehen an die Hosts.")
            self.stop_server()
            self.start_plan()
        return self.info()

    def placeholder(self) -> ServerPlan:
        """Plan stand-in while waiting for workers, so router and dashboard run."""
        a = self.args
        model = str(Path(a.model).expanduser().resolve())
        key = a.api_key if a.api_key is not None else _api_key()
        try:
            m = gguf_info(model, a.ctx or CTX_STEPS[-1])
            info = {"model": Path(model).stem, "n_layer": m.n_layer, "kind": "moe" if m.is_moe else "dense",
                    "n_expert": m.n_expert, "n_expert_used": m.n_expert_used, "mode": "waiting",
                    "mtp": a.mtp, "ctx": a.ctx or CTX_STEPS[-1], "estimate_tps": 0, "hops": 0, "net_kb_est": 0,
                    "per_layer_mb": round(m.per_layer_mb()), "size_gb": round(m.size_mb / 1024, 1),
                    "segments": [], "output": {"machine": "master", "label": ""}, "moe_cpu_layers": 0,
                    "machines": [{"id": "master", "role": "master", "host": socket.gethostname(), "layers": 0}]}
        except Exception:  # noqa: BLE001 - a broken file shows up in the log anyway
            info = {"model": Path(model).stem, "mode": "waiting", "segments": [], "machines": []}
        return ServerPlan([], Path(model).stem, key, 0.0, info)

    def start_plan(self, quiet: bool = False, initial: bool = False) -> bool:
        """Plans and starts llama-server; False (state waiting) if the model
        doesn't fit with the workers there are. Only the first plan with
        rebalancing off ends the program instead (exit 2)."""
        a = self.args
        if not self.own:
            with self.lock:
                self.sp = self.off_plan()
                self.state, self.reason, self.proc = "off", "", None
            return True
        if self.ctx_auto:
            a.ctx = None
        public = (a.host, a.port)
        a.host, a.port = self.big_host, self.big_port
        try:
            sp = build_server_fitting(a, quiet, exit_on_fail=initial and not self.enabled)
        except PlanTooBig as e:
            with self.lock:
                if self.sp is None:
                    self.sp = self.placeholder()
                else:
                    self.sp.info = {**self.placeholder().info}
                self.state, self.reason, self.proc = "waiting", str(e), None
            return False
        finally:
            a.host, a.port = public
        log(" ".join(sp.cmd).replace(sp.key, "***") if sp.key else " ".join(sp.cmd))
        proc, self.tail = spawn_logged(sp.cmd)
        with self.lock:
            self.sp, self.proc, self.state, self.reason = sp, proc, "running", ""
            self.pending, self.now_requested = None, False
            self.evaluated, self.missing = set(), {}
        return True

    def stop_server(self) -> None:
        p = self.proc
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

    def busy(self) -> bool:
        """Whether llama-server is answering a request right now."""
        import urllib.request

        sp = self.sp
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{self.big_port}/metrics",
                                         headers={"Authorization": f"Bearer {sp.key}"} if sp and sp.key else {})
            with urllib.request.urlopen(req, timeout=2) as r:
                for line in r.read().decode().splitlines():
                    if line.startswith("llamacpp:requests_processing"):
                        return (_num(line.rpartition(" ")[2]) or 0) > 0
        except OSError:
            pass  # loading or gone: nothing to interrupt
        return False

    def replan(self, en: str, de: str) -> None:
        self.event(en, de)
        with self.lock:
            self.state = "switching"
        self.stop_server()
        self.last_switch = time.time()
        if self.start_plan():
            n = len(self.sp.info.get("machines", [])) - 1
            self.event(f"New plan running: {n} worker(s), ~{self.sp.estimate_tps:.1f} tokens/s estimated, "
                       f"-c {self.args.ctx}",
                       f"Neuer Plan läuft: {n} Worker, geschätzt {self.sp.estimate_tps:.1f} Token/s, "
                       f"Kontext {self.args.ctx}")
        else:
            self.event("Model doesn't fit with the workers left; waiting for workers",
                       "Modell passt mit den verbliebenen Workern nicht. Wartet auf Worker.")

    def _ctx_train(self) -> int:
        try:
            return gguf_info(str(Path(self.args.model).expanduser().resolve()), CTX_STEPS[-1]).n_ctx_train
        except (OSError, SystemExit, struct.error):
            return 0

    def tune_api(self, body: dict) -> dict:
        """Dashboard: start or cancel the autotune, or forget its result."""
        import threading

        action = str(body.get("action") or "start")
        with self.lock:
            running = self.tune_job.get("state") == "running"
            if action == "cancel":
                if running:
                    self.tune_job["cancel"] = True
                return self.info()
            if action == "reset":
                if running:
                    return {"error": "the autotune is running"}
                tune_save(self.args.model, "", None)
                self.tune_job = {}
            elif running:
                return {"error": "the autotune is running"}
            elif self.model_job and self.model_job.get("state") in ("resolving", "downloading", "loading"):
                return {"error": "a model change is running"}
            elif self.state not in ("running", "waiting"):
                return {"error": "the model is not running"}
            else:
                self.tune_job = {"state": "running", "text": "startet …", "step": 0, "total": 0,
                                 "started": int(time.time()), "model": Path(self.args.model).stem}
                threading.Thread(target=self._tune, daemon=True).start()
                return self.info()
        threading.Thread(target=self.replan, args=("Autotune result removed", "Autotune verworfen, lade neu."),
                         daemon=True).start()
        return self.info()

    def _tune(self) -> None:
        """Runs the autotune for the master's model (only when it runs on
        the master alone: with workers the network decides the speed)."""
        a, job = self.args, self.tune_job
        self.event("Autotune started: the model restarts several times", "Autotune gestartet: das Modell startet mehrmals neu.")
        with self.lock:
            self.state = "tuning"
        self.stop_server()
        public = (a.host, a.port)
        a.host, a.port, a.no_tune = "127.0.0.1", self.big_port, True
        if self.ctx_auto:
            a.ctx = None

        def progress(text: str, step: int = 0, total: int = 0) -> None:
            job.update(text=text, step=step, total=total)

        try:
            sp = build_server_fitting(a, True, exit_on_fail=False)
            if any(m.get("role") == "worker" for m in sp.info.get("machines", [])):
                raise RuntimeError("Das Modell läuft mit Workern; der Autotune misst nur Modelle, die auf einem PC laufen.")
            res = autotune(sp.cmd, sp.key, self.big_port, progress, lambda: bool(job.get("cancel")))
            tune_save(a.model, "", res)
            job.update(state="done", text="fertig", result=res)
            sc, b = res["score"], res.get("base") or res["score"]
            self.event(f"Autotune done: {res['flags'] or 'plan unchanged'}",
                       f"Autotune fertig: Antwort {b['tg']} → {sc['tg']} Token/s, Prompt {b['pp']} → {sc['pp']} Token/s.")
        except (RuntimeError, PlanTooBig) as e:
            job.update(state="error", text=str(e)[:300])
            self.event(f"Autotune stopped: {e}", f"Autotune beendet: {e}")
        except Exception as e:  # noqa: BLE001 - the model must come back
            job.update(state="error", text=f"{type(e).__name__}: {e}"[:300])
        finally:
            a.host, a.port = public
            a.no_tune = False
            job["ended"] = int(time.time())
            self.replan("Autotune: loading the model again", "Autotune: lade das Modell wieder.")

    def ctx_api(self, body: dict) -> dict:
        """Dashboard: the largest context the master may use (0: automatic,
        up to 8192). Smaller ones are tried when it doesn't fit."""
        import threading

        kv = body.get("kv") or getattr(self.args, "kv", "f16")
        if kv not in KV_BYTES:
            return {"error": "invalid KV cache type"}
        if "max" not in body:  # only the cache type: the context stays as chosen
            body = {**body, "max": getattr(self.args, "ctx_top", 0) or 0} if self.ctx_auto else {**body, "keep": True}
        try:
            top = int(body.get("max") or 0)
        except (TypeError, ValueError):
            return {"error": "invalid context"}
        if top and not CTX_STEPS[-1] <= top <= 1048576:
            return {"error": "context between 2048 and 1048576"}
        with self.lock:
            if self.model_job and self.model_job.get("state") in ("resolving", "downloading", "loading"):
                return {"error": "a model change is running"}
            self.args.kv = kv
            if not body.get("keep"):  # "keep": --ctx of the service stays fixed
                self.args.ctx_top, self.args.ctx, self.ctx_auto = top, None, True
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            saved = {"kv": kv} if body.get("keep") else {"max": top, "kv": kv}
            CTX_STATE.write_text(json.dumps(saved))
        except OSError as e:
            log(f"Could not save the context choice ({e})")
        label = (f"bis {top}" if top else "automatisch") + f", KV-Cache {kv}"
        threading.Thread(target=self.replan, args=(f"Context: {label}", f"Kontext: {label}, lade neu."),
                         daemon=True).start()
        return self.info()

    # Switching the model ---------------------------------------------------------

    def model_api(self, body: dict) -> dict:
        import threading

        spec = str(body.get("model") or "").strip()
        if not spec:
            return {"error": "model missing"}
        with self.lock:
            if self.model_job and self.model_job.get("state") in ("resolving", "downloading", "loading"):
                return {"error": "a model change is already running"}
            self.model_job = {"state": "resolving", "model": spec, "t": int(time.time())}
        threading.Thread(target=self._switch_model, args=(spec,), daemon=True).start()
        return self.info()

    def _local_model(self, spec: str) -> Optional[Path]:
        p = Path(spec).expanduser()
        if p.is_file():
            return p.resolve()
        want = spec.lower().removesuffix(".gguf")
        dirs = [CONFIG_DIR / "models"]
        cands = [c for d in dirs if d.is_dir() for c in d.glob("*.gguf")] + [Path(m["path"]) for m in local_models()]
        return next((c.resolve() for c in cands if c.stem.lower().split("-00001-of-")[0] == want), None)

    def _switch_model(self, spec: str) -> None:
        a = self.args
        try:
            path = self._local_model(spec)
            if path is None:
                dest = Path("/srv/models") if os.access("/srv/models", os.W_OK) else CONFIG_DIR / "models"

                def resolved(info: dict) -> None:
                    with self.lock:
                        self.model_job.update(state="downloading", files=info["files"], dir=info["dir"],
                                              size_mb=info["size_mb"], name=info["name"])

                path = fetch_model(spec, dest, quiet=True, on_resolved=resolved)
            path = Path(path).resolve()
            with self.lock:
                self.model_job.update(state="loading", path=str(path))
            self.event(f"Switching the model to {path.name}", f"Wechsle das Modell: {path.name}")
            save_model_choice(a, str(path))
            a.model = str(path)
            if not self.own:  # choosing a model for the master means: run it here
                self.own = True
                save_master_own(True)
                if self.on_own:
                    self.on_own(True)
            if a.mtp and not gguf_info(str(path), CTX_STEPS[-1]).n_nextn:
                log("The new model has no MTP layers: MTP off")
                a.mtp = 0
            setup_draft(a)
            self.replan(f"Loading {path.name}", f"Lade {path.name}.")
            with self.lock:
                ok = self.state == "running"
                self.model_job.update(state="done" if ok else "error",
                                      error="" if ok else (self.reason or "doesn't fit"))
            if ok and self.on_new_model:
                self.on_new_model(self.sp)
        except (ModelError, PlanTooBig) as e:
            with self.lock:
                self.model_job.update(state="error", error=str(e))
        except Exception as e:  # noqa: BLE001 - report it in the dashboard
            with self.lock:
                self.model_job.update(state="error", error=f"{type(e).__name__}: {e}")

    def model_progress(self) -> Optional[dict]:
        j = self.model_job
        if not j:
            return None
        out = {k: v for k, v in j.items() if k not in ("files",)}
        if j.get("state") == "downloading" and j.get("files"):
            done = 0
            for f in j["files"]:
                dest = Path(j["dir"]) / Path(f["file"]).name
                part = dest.with_suffix(dest.suffix + ".part")
                done += dest.stat().st_size if dest.exists() else part.stat().st_size if part.exists() else 0
            out["done_mb"] = done // 2**20
        return out

    # Measurements --------------------------------------------------------------

    def on_timings(self, timings: dict) -> None:
        """A request on the big model finished alone: learn from its speed."""
        sp = self.sp
        if self.state != "running" or sp is None or not sp.units or sp.model_info is None:
            return
        spp = timings_pass_seconds(timings)
        if spp is None:
            return
        rec = self.calib.observe(sp.units, sp.model_info, sp.out_label, spp)
        if rec is None:
            return
        now = time.time()
        if now - self.last_calib_save > 60:
            self.last_calib_save = now
            self.calib.save()
        if rec["n"] in (3, 10, 30):
            est = sp.estimate_tps
            self.event(f"Measured {1/rec['t']:.1f} passes/s on this plan (estimate {est:.1f}, {rec['n']} requests)",
                       f"Gemessen: {1/rec['t']:.1f} Durchläufe/s mit diesem Plan (Schätzung {est:.1f}, "
                       f"{rec['n']} Anfragen)")
        if rec["n"] >= 5 and now - self.last_calib_check > 120:
            self.last_calib_check = now
            self.check_calibrated(rec)

    def check_calibrated(self, rec: dict) -> None:
        """Would another split be faster with what the measurements say?"""
        sp, a = self.sp, self.args
        if not self.enabled or self.pending or sp.info.get("mode") != "layers":
            return
        r = estimate_plan_full(sp.units, sp.model_path, a.ctx, sp.out_label, a.workers == "auto", self.calib,
                               kv=getattr(a, "kv", "f16"))
        if r is None:
            return
        tps_new, trial, m = r
        new_sig = Calibration.signature(trial)
        if new_sig == Calibration.signature(sp.units):
            return
        cur = 1 / rec["t"]
        measured_new = self.calib.measured(trial)
        if measured_new:
            tps_new = 1 / measured_new  # tried before: trust the measurement
        else:
            # compare model with model: the fit reproduces this plan's measurement
            tps_new = tps_new * cur * self.calib.predicted(sp.units, sp.model_info, sp.out_label)
        if tps_new < cur * REBALANCE_GAIN:
            return
        with self.lock:
            self.pending = {"kind": "gain", "t": int(time.time()),
                            "text": f"Messung: andere Aufteilung schneller ({cur:.1f} → {tps_new:.1f} Durchläufe/s)"}
        self.event(f"Measurements: another split looks faster ({cur:.1f} -> {tps_new:.1f}); re-planning when idle",
                   f"Messung: Eine andere Aufteilung ist voraussichtlich schneller ({cur:.1f} → {tps_new:.1f}). "
                   "Neuverteilung, sobald der Server frei ist.")

    def calib_info(self) -> dict:
        sp = self.sp
        if sp is None or not sp.units or sp.model_info is None:
            return {}
        a, _ = Calibration.terms(sp.units, sp.model_info, sp.out_label)
        machines: dict[str, list] = {}
        for u in sp.units:
            if u.key in a:
                mid = u.endpoint.rsplit(":", 1)[0] if u.remote else "master"
                machines.setdefault(mid, []).append((a[u.key], self.calib.k.get(u.key, 1.0)))
        rec = self.calib.plans.get(Calibration.signature(sp.units))
        return {"measured_tps": round(1 / rec["t"], 2) if rec else None, "n": rec["n"] if rec else 0,
                "machines": {mid: round(sum(w for w, _ in v) / sum(w * k for w, k in v), 2)
                             for mid, v in machines.items() if sum(w for w, _ in v)}}

    # Watching the LAN --------------------------------------------------------

    def _lan_workers(self) -> Optional[list[Peer]]:
        a = self.args
        try:
            peers = scan(3.0)
        except Exception:  # noqa: BLE001 - mDNS trouble: try again next time
            return None
        me = machine_id()
        peers = [p for p in peers if p.kind == "worker" and p.txt.get("id") != me
                 and p.txt.get("v", RPC_VERSION) == RPC_VERSION]
        if a.workers not in ("auto", "all", "off"):
            wanted = set()
            for ep in a.workers.split(","):
                h, _, port = ep.strip().rpartition(":")
                wanted.add(ep.strip() if h else f"{ep.strip()}:{DEFAULT_RPC_PORT}")
            peers = [p for p in peers if p.endpoint in wanted]
        with self.lock:
            self.lan_seen = {p.endpoint for p in peers}
            self.ever_seen |= self.lan_seen
        for p in peers:
            self.known.note(p.txt.get("id") or p.endpoint, "worker", p.txt.get("model") or p.name, p.host,
                            {**p.txt, "port": p.port, "model": ""})
        return peers

    def wake_workers(self) -> None:
        """Model doesn't fit: wake the known workers that are not in the LAN."""
        seen_hosts = {ep.rsplit(":", 1)[0] for ep in self.lan_seen}
        names = []
        for mid, rec in list(self.known.machines.items()):
            if rec.get("kind") == "worker" and rec.get("ip") not in seen_hosts and self.known.wake(mid):
                names.append(rec.get("name") or rec["ip"])
                seen_hosts.add(rec.get("ip"))  # a PC's GPU and RAM worker share one wake-up
        if names:
            self.event(f"Waking workers (Wake-on-LAN): {', '.join(names)}",
                       f"Wecke Worker per Wake-on-LAN: {', '.join(names)}")

    def _alive(self, ep: str, machines: list[dict]) -> bool:
        import urllib.request

        if ep in self.lan_seen:
            return True
        mach = next((m for m in machines if ep in m.get("endpoints", [])), {})
        if mach.get("status_port"):
            try:
                with urllib.request.urlopen(f"http://{mach['host']}:{mach['status_port']}/status", timeout=3):
                    return True
            except OSError:
                return False
        # a phone given by address, mDNS blocked: llama-server's connection
        return ep not in self.ever_seen and tcp_connected(ep)

    def check_workers(self) -> None:
        a, sp = self.args, self.sp
        if a.workers == "off" or sp is None:
            return
        peers = self._lan_workers()
        if peers is None:
            return
        used = set(sp.endpoints())
        machines = sp.info.get("machines", [])
        # A worker that now announces another address (cable plugged in):
        # re-plan onto it as soon as the server is idle.
        moved = []
        for u in sp.units:
            if not (u.remote and u.layers and u.key.startswith("worker/")):
                continue
            wid, port = u.key.split("/")[1], u.endpoint.rsplit(":", 1)[1]
            peer = next((p for p in peers if (p.txt.get("id") or p.host) == wid and str(p.port) == port), None)
            if peer and peer.endpoint != u.endpoint:
                link = {"wired": "Kabel", "wifi": "WLAN"}.get(peer.txt.get("link", ""), "neue Adresse")
                moved.append(f"{u.label}: {u.endpoint} → {peer.endpoint} ({link})")
        if moved and not self.pending:
            with self.lock:
                self.pending = {"kind": "moved", "t": int(time.time()), "text": "Verbindung gewechselt: " + "; ".join(moved)}
            self.event(f"Worker connection changed: {'; '.join(moved)}; re-planning when idle",
                       f"Verbindung gewechselt: {'; '.join(moved)}. Neuverteilung, sobald der Server frei ist.")
            return
        for ep in used:
            if self._alive(ep, machines):
                self.missing.pop(ep, None)
            else:
                self.missing[ep] = self.missing.get(ep, 0) + 1
        lost = sorted(ep for ep, n in self.missing.items() if n >= REBALANCE_LOST_SCANS)
        if lost and not (self.pending and self.pending.get("lost")):
            with self.lock:
                self.pending = {"kind": "lost", "lost": lost, "t": int(time.time()),
                                "text": f"Worker nicht mehr erreichbar: {', '.join(lost)}"}
            self.event(f"Worker(s) gone: {', '.join(lost)}; re-planning when idle",
                       f"Worker nicht mehr erreichbar: {', '.join(lost)}. Neuverteilung, sobald der Server frei ist.")
            return
        if sp.info.get("mode") != "layers" or not sp.units or self.pending:
            return
        new = [p for p in peers if p.endpoint not in used]
        key = frozenset(p.endpoint for p in new)
        if not new or key in self.evaluated:
            return
        self.evaluated.add(key)
        self.evaluate(new)

    def evaluate(self, new: list[Peer]) -> None:
        sp, a = self.sp, self.args
        extra = [u for u in _remote_units(new, sp.model_info.per_layer_mb()) if u.capacity_layers or any(u.mem_mb)]
        if not extra:
            return
        prune = a.workers == "auto"
        cur_ctx = a.ctx
        cur = estimate_plan(sp.units, sp.model_path, cur_ctx, sp.out_label, prune,
                            getattr(a, "kv", "f16")) or sp.estimate_tps
        names = ", ".join(u.label for u in extra)
        noun = "Neuer Worker" if len(extra) == 1 else "Neue Worker"
        for ctx in (ctx_steps(a) if self.ctx_auto else (cur_ctx,)):
            if ctx < cur_ctx:
                break
            tps = estimate_plan(sp.units + extra, sp.model_path, ctx, sp.out_label, prune, getattr(a, "kv", "f16"))
            if tps is None:
                continue
            if ctx > cur_ctx:
                if tps < cur * 0.8:  # a longer context, but much slower: try a shorter one
                    continue
                why = f"Kontext {cur_ctx} → {ctx}"
            elif tps >= cur * REBALANCE_GAIN:
                why = f"geschätzt {cur:.1f} → {tps:.1f} Token/s"
            else:
                log(f"New worker(s) {names}: ~{tps:.1f} vs {cur:.1f} tokens/s now; not worth a reload")
                return
            with self.lock:
                self.pending = {"kind": "gain", "t": int(time.time()), "workers": [u.endpoint for u in extra],
                                "text": f"{noun} {names}: {why}", "tps": round(tps, 1), "ctx": ctx}
            self.event(f"New worker(s) {names}: {why}; re-planning when idle",
                       f"{noun} {names}: {why}. Neuverteilung, sobald der Server frei ist.")
            return

    # Main loop -----------------------------------------------------------------

    def run(self, advs: list, also_stop: list) -> None:
        def stop(*_):
            self.stopping = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            while not self.stopping:
                now = time.time()
                p = self.proc
                if self.state == "running" and p is not None and p.poll() is not None:
                    if not self.enabled:
                        self.exit_code = p.returncode or 1
                        break
                    time.sleep(3)  # let a lost worker drop out of the listings
                    why = server_error(getattr(self, "tail", []))
                    self.replan(f"llama-server ended (code {p.returncode}); planning again",
                                f"Server beendet (Code {p.returncode}{': ' + why if why else ''}). Plane neu.")
                    continue
                if self.state == "waiting":
                    if now - self.last_scan > REBALANCE_SCAN_S:
                        self.last_scan = now
                        peers = self._lan_workers() or []
                        self.wake_workers()
                        seen = frozenset(p.endpoint for p in peers)
                        if seen != self.tried_with or now - self.last_try > REBALANCE_RETRY_S:
                            self.tried_with, self.last_try = seen, now
                            if self.start_plan(quiet=True):
                                n = len(self.sp.info.get("machines", [])) - 1
                                self.event(f"Model fits now ({n} worker(s)); server started",
                                           f"Modell passt jetzt ({n} Worker). Server gestartet.")
                elif self.state == "running" and self.enabled:
                    if now - self.last_scan > REBALANCE_SCAN_S:
                        self.last_scan = now
                        try:
                            self.check_workers()
                        except Exception as e:  # noqa: BLE001 - watching must not stop serving
                            log(f"Rebalance check: {e}")
                    pend = self.pending
                    due = self.now_requested or (pend and (pend["kind"] in ("lost", "moved")
                                                           or now - self.last_switch > REBALANCE_MIN_GAP_S))
                    if due and not self.busy():
                        if self.now_requested:
                            self.replan("Re-planning (requested)", "Neuverteilung von Hand angestoßen.")
                        else:
                            self.replan(f"Re-planning: {pend['text']}", f"Verteile neu: {pend['text']}")
                elif self.state == "running" and self.now_requested and not self.busy():
                    self.replan("Re-planning (requested)", "Neuverteilung von Hand angestoßen.")
                time.sleep(1)
        finally:
            self.state = "stopped"
            self.calib.save()
            for q in [self.proc] + list(also_stop):
                if q is not None and q.poll() is None:
                    q.terminate()
            for q in [self.proc] + list(also_stop):
                if q is not None:
                    try:
                        q.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        q.kill()
            for adv in advs:
                adv.stop()
        sys.exit(0 if self.stopping else self.exit_code)


# ── Monitoring ───────────────────────────────────────────────────────────────
#
# Workers serve their live stats on a small read-only HTTP endpoint
# (/status, port 50060). The master's dashboard (serve, port 8090) polls
# llama-server's metrics, its own stats and every worker's, keeps ten
# minutes of history and serves dashboard.html plus /api/status.

STATUS_PORT = 50060
DASHBOARD_PORT = 8090
HISTORY_POINTS = 300  # x 2 s = 10 minutes


DISK_FS = {"ext4", "ext3", "xfs", "btrfs", "zfs", "f2fs", "bcachefs", "jfs", "reiserfs", "ntfs", "ntfs3", "exfat", "vfat"}
DISK_SKIP = ("/boot", "/snap", "/var/lib/docker", "/var/lib/containers", "/run", "/proc", "/sys", "/dev")


def disk_usage_list(limit: int = 5) -> list[dict]:
    """The PC's own drives for the host card: every real file system (ext4, xfs, btrfs, zfs ...) once, by device,
    without /boot, snaps and container layers; "/" first, then the largest. Sizes in MiB like the RAM."""
    out, seen = [], set()
    try:
        lines = Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        parts = line.split()
        if len(parts) < 3 or parts[2] not in DISK_FS:
            continue
        mnt = parts[1].replace("\\040", " ")
        if mnt != "/" and mnt.startswith(DISK_SKIP):
            continue
        try:
            dev = os.stat(mnt).st_dev
            v = os.statvfs(mnt)
        except OSError:
            continue
        total = v.f_blocks * v.f_frsize
        if dev in seen or total < 2**30:  # one entry per file system; tiny ones (EFI, recovery) are left out
            continue
        seen.add(dev)
        free = v.f_bavail * v.f_frsize
        out.append({"mount": mnt, "total_mb": total // 2**20, "used_mb": (total - free) // 2**20})
    out.sort(key=lambda d: (d["mount"] != "/", -d["total_mb"]))
    return out[:limit]


class SystemStats:
    """CPU, RAM, network and GPU readings of this PC, with rates computed
    between calls."""

    def __init__(self, devices: Optional[list[Device]] = None):
        self.devices = devices or []
        self.nvidia_error: Optional[dict] = None  # why nvidia-smi gave nothing (driver updated, not rebooted ...)
        self._cpu = self._read_cpu()
        self._net = (time.time(), _net_bytes(None))

    @staticmethod
    def _read_cpu() -> tuple[int, int]:
        f = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
        vals = [int(x) for x in f]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return sum(vals), idle

    def sample(self) -> dict:
        total, idle = self._read_cpu()
        dt, di = total - self._cpu[0], idle - self._cpu[1]
        self._cpu = (total, idle)
        cpu = 100.0 * (1 - di / dt) if dt > 0 else 0.0
        now = time.time()
        rx, tx = _net_bytes(None)
        t0, (rx0, tx0) = self._net
        self._net = (now, (rx, tx))
        span = max(1e-3, now - t0)
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                mem[k] = int(v.split()[0]) // 1024
        return {
            "host": socket.gethostname(),
            "cpu_pct": round(cpu, 1),
            "cpu_name": next((d.description for d in self.devices if d.type == "cpu"), ""),
            "load": os.getloadavg()[0],
            "cpu_temp_c": cpu_temp(),
            "ram_total_mb": mem.get("MemTotal", 0),
            "ram_used_mb": mem.get("MemTotal", 0) - mem.get("MemAvailable", 0),
            "net_rx_kbps": round((rx - rx0) / span / 1024, 1),
            "net_tx_kbps": round((tx - tx0) / span / 1024, 1),
            "net_rx_total": rx,
            "net_tx_total": tx,
            "gpus": self.gpus(),
            "disks": disk_usage_list(),
        }

    def gpus(self) -> list[dict]:
        out: list[dict] = []
        if shutil.which("nvidia-smi"):
            try:
                res = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,"
                     "temperature.gpu,power.draw,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5)
                self.nvidia_error = nvidia_problem(res.stdout + res.stderr) if res.returncode else None
                for line in (res.stdout.strip().splitlines() if not res.returncode else []):
                    f = [x.strip() for x in line.split(",")]
                    out.append({"name": f[0], "vendor": "NVIDIA", "index": len(out), "util_pct": _num(f[1]),
                                "mem_used_mb": _num(f[2]), "mem_total_mb": _num(f[3]),
                                "temp_c": _num(f[4]), "power_w": _num(f[5]),
                                # the slot's link (the generation drops at idle to save power: max is what it can)
                                "pcie_gen": _num(f[6]) if len(f) > 6 else None,
                                "pcie_width": _num(f[7]) if len(f) > 7 else None,
                                "pcie_width_max": _num(f[8]) if len(f) > 8 else None})
            except (OSError, subprocess.SubprocessError, IndexError):
                pass
        names = {d.device_id.lower(): d.description for d in self.devices if d.device_id}
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            dev = card / "device"
            if not (dev / "vendor").exists() or "-" in card.name:
                continue
            vendor = (dev / "vendor").read_text().strip()
            if vendor not in ("0x1002", "0x8086"):
                continue  # NVIDIA comes from nvidia-smi
            slot = ""
            for line in _read(dev / "uevent").splitlines():
                if line.startswith("PCI_SLOT_NAME="):
                    slot = line.split("=", 1)[1].lower()
            g = {"name": names.get(slot, "AMD GPU" if vendor == "0x1002" else "Intel GPU"),
                 "vendor": "AMD" if vendor == "0x1002" else "Intel",
                 "util_pct": _num(_read(dev / "gpu_busy_percent")),
                 "mem_used_mb": _num(_read(dev / "mem_info_vram_used"), 2**20),
                 "mem_total_mb": _num(_read(dev / "mem_info_vram_total"), 2**20),
                 "temp_c": None, "power_w": None,
                 "pcie_gen": PCIE_GEN.get(_read(dev / "max_link_speed").split(" ")[0]),
                 "pcie_width": _num(_read(dev / "current_link_width")),
                 "pcie_width_max": _num(_read(dev / "max_link_width"))}
            for hw in (dev / "hwmon").glob("hwmon*"):
                g["temp_c"] = _num(_read(hw / "temp1_input"), 1000)
                g["power_w"] = _num(_read(hw / "power1_average"), 1e6)
            if g["mem_total_mb"] or g["util_pct"] is not None:
                out.append(g)
        return out


def nvidia_problem(text: str) -> Optional[dict]:
    """Why nvidia-smi gave no values, for the host card. The usual one: the driver was updated (unattended-upgrades)
    while the old kernel module is still loaded; running models go on, nothing new gets a GPU until a reboot."""
    loaded = ""
    try:
        m = re.search(r"Kernel Module(?: for [^ ]+)?\s+([0-9.]+)", Path("/proc/driver/nvidia/version").read_text())
        loaded = m.group(1) if m else ""
    except OSError:
        pass
    if "version mismatch" in text.lower():
        m = re.search(r"NVML library version:\s*([0-9.]+)", text)
        return {"kind": "mismatch", "loaded": loaded, "installed": m.group(1) if m else ""}
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return {"kind": "other", "loaded": loaded, "text": first[:200]} if first else None


PCIE_GEN = {"2.5": 1, "5.0": 2, "8.0": 3, "16.0": 4, "32.0": 5, "64.0": 6}  # GT/s → generation

CPU_SENSORS = ("k10temp", "zenpower", "coretemp", "cpu_thermal", "cpu-thermal", "soc_thermal")


def cpu_temp(sys_root: str = "/sys") -> Optional[float]:
    """The CPU's temperature as a whole (the package, not each core); with
    two sockets the hotter one. None without a sensor (VMs)."""
    best: Optional[float] = None
    for hw in Path(sys_root, "class/hwmon").glob("hwmon*"):
        name = _read(hw / "name")
        if name not in CPU_SENSORS:
            continue
        temps = {}
        for f in hw.glob("temp*_input"):
            label = _read(hw / f.name.replace("_input", "_label")) or f.name
            temps[label] = _num(_read(f), 1000)
        # AMD: Tctl/Tdie is the whole chip; Intel: "Package id N"; else the first sensor
        pick = next((v for k, v in temps.items() if k in ("Tdie", "Tctl") and v), None) \
            or max((v for k, v in temps.items() if k.startswith("Package") and v), default=None) \
            or next((v for k, v in sorted(temps.items()) if v), None)
        if pick is not None and (best is None or pick > best):
            best = pick
    if best is None:
        for z in Path(sys_root, "class/thermal").glob("thermal_zone*"):
            if _read(z / "type") in ("x86_pkg_temp", "cpu-thermal", "cpu_thermal", "soc-thermal"):
                v = _num(_read(z / "temp"), 1000)
                if v is not None and (best is None or v > best):
                    best = v
    return best


def _read(p: Path) -> str:
    try:
        return p.read_text().strip()
    except OSError:
        return ""


def _num(s, div: float = 1.0) -> Optional[float]:
    try:
        return round(float(s) / div, 1)
    except (TypeError, ValueError):
        return None


def tcp_peers(port: int) -> list[str]:
    """IPs with an established connection to this local TCP port."""
    peers = []
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        for line in _read(Path(path)).splitlines()[1:]:
            f = line.split()
            if len(f) < 4 or f[3] != "01":
                continue
            local, remote = f[1], f[2]
            if int(local.rsplit(":", 1)[1], 16) != port:
                continue
            ip_hex = remote.rsplit(":", 1)[0]
            if len(ip_hex) == 8:
                peers.append(socket.inet_ntoa(struct.pack("<I", int(ip_hex, 16))))
            elif ip_hex.startswith("0000000000000000FFFF0000"):
                peers.append(socket.inet_ntoa(struct.pack("<I", int(ip_hex[24:], 16))))
    return sorted(set(peers))


def _start_http(host: str, port: int, handler_cls) -> Optional[object]:
    from http.server import ThreadingHTTPServer
    import threading

    try:
        srv = ThreadingHTTPServer((host, port), handler_cls)
    except OSError as e:
        log(f"Port {port} busy ({e}); no web endpoint")
        return None
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


AUDIT_FILE = CONFIG_DIR / "audit.jsonl"
AUDIT_MAX_BYTES = 4 * 2**20  # then audit.jsonl.1 (the one before) and a new file: two files, about 8 MiB
AUDIT_READONLY = {"/api/requests", "/api/audit"}  # POST routes that only read: not written down
AUDIT_SECRET = re.compile(r"(^|_)(pass(word)?|passwort|pw|pin|secret|token|api_?key|cluster_?key|cookie|auth(orization)?|credentials?)$", re.I)
AUDIT_WHAT = {"/api/keys": "Zugänge", "/api/model": "Modell", "/api/ctx": "Kontext", "/api/tune": "Feineinstellung",
              "/api/master": "Master", "/api/update": "Update", "/api/hosts": "Hosts", "/api/router": "Router",
              "/api/rebalance": "Verteilung", "/api/role": "Rolle", "/api/wake": "Aufwecken", "/api/bench": "Test",
              "/api/cancel": "Anfrage abbrechen"}
_AUDIT_LOCK = threading.Lock()


def _audit_clean(v, depth: int = 0):
    """A request body for the record: secrets out (fields named like one, values that look like a key),
    long text cut, at most a few levels and items."""
    if depth > 3:
        return "…"
    if isinstance(v, dict):
        out = {}
        for k, x in list(v.items())[:40]:
            k = str(k)
            if k.startswith("_"):
                continue
            out[k] = "***" if AUDIT_SECRET.search(k) else _audit_clean(x, depth + 1)
        return out
    if isinstance(v, list):
        return [_audit_clean(x, depth + 1) for x in v[:30]] + (["…"] if len(v) > 30 else [])
    if isinstance(v, str):
        if re.match(r"^(myr-|hf_|sk-|Bearer )", v) or (len(v) >= 32 and re.fullmatch(r"[A-Za-z0-9_\-]{32,}", v)):
            return "***"
        return v if len(v) <= 200 else v[:200] + "…"
    return v


def audit_write(path: str, body: dict, ip: str, agent: str, res) -> None:
    """One line in the master's change record: when, from where (IP, name, browser), what (route, action,
    body without secrets) and how it ended. Never stops the request it records."""
    err = ""
    if isinstance(res, dict):
        err = str(res.get("error") or ("" if res.get("ok", True) is not False else res.get("message") or "fehlgeschlagen"))
    e = {"t": int(time.time()), "ip": ip, "host": client_host(ip) if ip else "", "agent": (agent or "")[:120],
         "path": path, "what": AUDIT_WHAT.get(path, path.rsplit("/", 1)[-1]),
         "action": str(body.get("action") or body.get("act") or "")[:40], "body": _audit_clean(body),
         "ok": not err, "error": err[:300]}
    line = json.dumps(e, ensure_ascii=False)
    try:
        with _AUDIT_LOCK:
            AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
            if AUDIT_FILE.exists() and AUDIT_FILE.stat().st_size > AUDIT_MAX_BYTES:
                os.replace(AUDIT_FILE, AUDIT_FILE.with_suffix(".jsonl.1"))
            with open(AUDIT_FILE, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            os.chmod(AUDIT_FILE, 0o600)
    except OSError as ex:
        log(f"Änderungsprotokoll: {ex}")


def audit_read(body: dict) -> dict:
    """The newest entries (both files), filtered by a text: for the dashboard."""
    try:
        limit = max(1, min(int(body.get("limit") or 300), 2000))
    except (TypeError, ValueError):
        limit = 300
    q = [w for w in str(body.get("q") or "").lower().split() if w]
    out = []
    for f in (AUDIT_FILE, AUDIT_FILE.with_suffix(".jsonl.1")):
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            if q and not all(w in line.lower() for w in q):
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
            if len(out) >= limit:
                return {"entries": out, "more": True}
    return {"entries": out, "more": False}


def _json_handler(get_routes: dict, post_routes: Optional[dict] = None, key: str = "",
                  public: tuple = (), streams: Optional[dict] = None, audit=None):
    """streams: POST paths whose function writes the answer itself
    (fn(handler, raw_body)), e.g. a streamed chat answer. audit: fn(path, body, ip, agent, result) for
    every POST that changes something (the master's change record)."""
    from http.server import BaseHTTPRequestHandler

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _authorized(self, path: str) -> bool:
            k = key() if callable(key) else key  # a worker gets its key while running (pairing)
            if not k or path in public:
                return True
            got = self.headers.get("Authorization", "")
            return secrets.compare_digest(got.encode(), f"Bearer {k}".encode())

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _route(self, routes: dict, post: bool = False) -> None:
            path = self.path.split("?", 1)[0]
            if post and streams and path in streams:
                if not self._authorized(path):
                    return self._send(401, b'{"error":"API key required"}')
                n = int(self.headers.get("Content-Length") or 0)
                return streams[path](self, self.rfile.read(n) if n else b"{}")
            fn = routes.get(path)
            if fn is None:
                return self._send(404, b'{"error":"not found"}')
            if not self._authorized(path):
                return self._send(401, b'{"error":"API key required"}')
            if post:
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(n)) if n else {}
                except ValueError:
                    body = {}
                body = body if isinstance(body, dict) else {}
                if path.endswith("/pair"):  # pairing checks who asks
                    body["_client"] = self.client_address[0]
                shown = dict(body) if audit and path not in AUDIT_READONLY \
                    and str(body.get("action") or "") not in ("get", "list", "status", "info") else None
                try:
                    res = fn(body)
                except Exception as ex:
                    if shown is not None:
                        audit(path, shown, self.client_address[0], self.headers.get("User-Agent", ""),
                              {"error": f"{type(ex).__name__}: {ex}"})
                    raise
                if shown is not None:
                    try:
                        audit(path, shown, self.client_address[0], self.headers.get("User-Agent", ""), res)
                    except Exception as ex:  # noqa: BLE001 - the record never breaks the dashboard
                        log(f"Änderungsprotokoll: {ex}")
            else:
                res = fn()
            if isinstance(res, tuple):
                return self._send(200, res[0], res[1])
            self._send(200, json.dumps(res).encode())

        def do_GET(self):
            self._route(get_routes)

        def do_POST(self):
            self._route(post_routes or {}, post=True)

    return H


def start_worker_status(args, rpc_info: list[dict], procs: list[subprocess.Popen],
                        devices: list[Device], pairing: "Pairing", advs: Optional[list] = None) -> None:
    stats = SystemStats(devices)

    def status() -> dict:
        rpc = []
        for info, p in zip(rpc_info, procs):
            rpc.append(dict(info, alive=p.poll() is None, peers=tcp_peers(info["port"])))
        key = pairing.key
        return {"role": "worker", "host": socket.gethostname(), "version": RPC_VERSION, "release": own_version(),
                "rpc": rpc, "stats": stats.sample(), "address": NET_STATE["address"], "link": NET_STATE["link"],
                "switchable": bool(key) and can_switch_role(), "keyed": bool(key), "update": update_brief(),
                **pairing.status()}

    # Status stays open (no secrets in it); switching the role or updating needs the cluster key.
    keyed = {"/role": lambda body: request_role(str(body.get("role") or "")), "/update": request_update}
    post = dict(keyed) if pairing.key else {"/pair": pairing.pair}

    def paired(_key: str) -> None:  # from now on the master may switch and update this PC
        post.pop("/pair", None)
        post.update(keyed)
        for adv in advs or []:
            adv.move(adv.address, {k: v for k, v in adv.txt.items() if k != "pair"})

    pairing.on_paired = paired
    if _start_http(args.host, args.status_port, _json_handler({"/status": status}, post, key=lambda: pairing.key,
                                                               public=("/status",))):
        log(f"Status for the master's dashboard on port {args.status_port}")


BENCH_TIMEOUT_S = 120  # the dashboard's test, per request


class Dashboard:
    """Collects the cluster's state every 2 s for the master's dashboard."""

    def __init__(self, args, sup: "Supervisor", devices: list[Device],
                 router: Optional["Router"] = None, big_base: Optional[str] = None,
                 hosts: Optional["HostManager"] = None):
        import threading

        self.args, self.sup, self.router, self.hosts = args, sup, router, hosts
        self.api_port = args.port  # the public API (args.port changes while the planner runs)
        self.base = big_base or f"http://127.0.0.1:{args.port}"
        self._fast_last: Optional[tuple[float, float]] = None
        self._fast_tps_last = 0.0
        self.stats = SystemStats(devices)
        self.started = time.time()
        self.lock = threading.Lock()
        self.history: dict[str, list] = {"t": [], "tps": [], "net_kbps": [], "gpu": {}}
        self.state: dict = {}
        self.workers: dict[str, dict] = {}
        self.lan: list[dict] = []
        self.bench: dict = {"running": False}
        self._last_metrics: Optional[tuple[float, float, int]] = None
        self._last_tps = 0.0
        self._kb_per_token: Optional[float] = None
        self.fast_state: dict = {}
        self.updater: Optional["UpdateCoordinator"] = None

    @property
    def sp(self) -> "ServerPlan":
        return self.sup.sp

    @property
    def proc(self) -> Optional[subprocess.Popen]:
        return self.sup.proc

    # Collection ------------------------------------------------------------

    def _llama(self) -> dict:
        import urllib.request

        out = {"status": "starting", "metrics": {}}
        if self.sup.state in ("waiting", "switching"):
            out["status"] = self.sup.state
            return out
        if self.proc is None or self.proc.poll() is not None:
            out["status"] = "stopped"
            return out
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                out["status"] = "ready" if r.status == 200 else "loading"
        except OSError as e:
            out["status"] = "loading" if "503" in str(e) else "starting"
            return out
        try:
            req = urllib.request.Request(self.base + "/metrics",
                                         headers={"Authorization": f"Bearer {self.sp.key}"} if self.sp.key else {})
            with urllib.request.urlopen(req, timeout=2) as r:
                for line in r.read().decode().splitlines():
                    if line and not line.startswith("#"):
                        k, _, v = line.rpartition(" ")
                        out["metrics"][k.replace("llamacpp:", "")] = _num(v)
        except OSError:
            pass
        return out

    def _worker(self, w: dict) -> dict:
        import urllib.request

        if not w.get("status_port"):
            # Phones have no status endpoint, and probing their RPC port
            # doesn't work while the master is connected (it serves one
            # client at a time). llama-server's connection and mDNS tell.
            connected = any(tcp_connected(ep) for ep in w["endpoints"])
            listed = any(ep in self.sup.lan_seen for ep in w["endpoints"])
            return {"online": connected or listed, "connected": connected, "phone": True, "rtt_ms": None}
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(f"http://{w['host']}:{w['status_port']}/status", timeout=1.5) as r:
                data = json.loads(r.read())
            return {"online": True, "rtt_ms": round((time.perf_counter() - t0) * 1000, 1), **data,
                    "ctl": f"{w['host']}:{w['status_port']}"}
        except (OSError, ValueError):
            rpc_ok = any(reachable(ep, 1.0) for ep in w["endpoints"])
            return {"online": rpc_ok, "status_missing": rpc_ok, "rtt_ms": None}

    def collect(self) -> None:
        llama = self._llama()
        stats = self.stats.sample()
        m = llama["metrics"]
        now = time.time()
        predicted = m.get("tokens_predicted_total")
        net_total = stats["net_rx_total"] + stats["net_tx_total"]
        tps = 0.0
        if predicted is not None:
            if self._last_metrics:
                t0, p0, n0 = self._last_metrics
                dp = predicted - p0
                if dp > 0:
                    tps = dp / max(1e-3, now - t0)
                    self._last_tps = tps
                    self._kb_per_token = (net_total - n0) / dp / 1024
            self._last_metrics = (now, predicted, net_total)
        self.fast_state = self._fast() if self.router and self.router.fast else {}
        workers = {}
        for w in self.sp.info.get("machines", []):
            if w["role"] == "worker":
                workers[w["id"]] = {**w, **self._worker(w)}
        with self.lock:
            self.state = {"llama": llama, "stats": stats, "tps_now": round(tps, 2),
                          "tps_last": round(self._last_tps, 2),
                          "kb_per_token": None if self._kb_per_token is None else round(self._kb_per_token, 1)}
            self.workers = workers
            h = self.history
            h["t"].append(int(now))
            h["tps"].append(round(tps, 2))
            h.setdefault("tps_fast", [None] * (len(h["t"]) - 1)).append(
                round(self.fast_state.get("tps_now", 0.0), 2) if self.fast_state else None)
            h["net_kbps"].append(round(stats["net_rx_kbps"] + stats["net_tx_kbps"], 1))
            gpu_now = {"master": [g.get("util_pct") for g in stats["gpus"]]}
            for wid, w in workers.items():
                gpu_now[wid] = [g.get("util_pct") for g in (w.get("stats") or {}).get("gpus", [])]
            for k, v in gpu_now.items():
                vals = [x for x in v if x is not None]
                h["gpu"].setdefault(k, [None] * (len(h["t"]) - 1)).append(max(vals) if vals else None)
            for k in h["gpu"]:
                if len(h["gpu"][k]) < len(h["t"]):
                    h["gpu"][k].append(None)
            for k in ("t", "tps", "net_kbps", "tps_fast"):
                del h[k][:-HISTORY_POINTS]
            for k in h["gpu"]:
                del h["gpu"][k][:-HISTORY_POINTS]

    def _is_me(self, p: Peer) -> bool:
        """This master's own announcements: its workers (same machine id)
        and its own API (by id, or by address and port from older versions)."""
        if p.txt.get("id") == machine_id():
            return True
        return p.kind == "server" and p.port == self.args.port and p.host in (
            "127.0.0.1", self.args.advertise_ip, lan_address())

    def scan_lan(self) -> None:
        used = {ep for w in self.sp.info.get("machines", []) for ep in w.get("endpoints", [])}
        try:
            peers = scan(3.0)
        except Exception:  # noqa: BLE001 - mDNS problems must not stop the dashboard
            return
        lan = [{"kind": p.kind, "name": p.txt.get("model") or p.name, "endpoint": p.endpoint,
                "ram_mb": p.ram_mb, "bw": p.bandwidth, "type": p.txt.get("kind", "phone" if p.kind == "worker" else ""),
                "in_use": p.endpoint in used, "compatible": p.txt.get("v", RPC_VERSION) == RPC_VERSION,
                "ctl": f"{p.host}:{p.txt['stat']}" if p.txt.get("stat") else ""}
               for p in peers if not self._is_me(p) and p.kind != "host"]  # hosts have their own panel
        seen_ips = {p.host for p in peers}
        used_ips = {ep.rsplit(":", 1)[0] for ep in used}
        if self.hosts:
            # A PC that became a host: its old worker entry is not a sleeping worker
            host_info = self.hosts.info()["hosts"]
            seen_ips |= {h["addr"].rsplit(":", 1)[0] for h in host_info}
            host_macs = {(self.sup.known.machines.get(h["id"]) or {}).get("mac") for h in host_info} - {None, ""}
            self.hosts.worker_ips = {p.host for p in peers if p.kind == "worker" and p.txt.get("stat")}
        else:
            host_macs = set()
        for mid, rec in self.sup.known.machines.items():
            if rec.get("kind") == "worker" and rec.get("mac") and rec.get("mac") in host_macs:
                continue
            if rec.get("kind") == "worker" and rec.get("ip") not in seen_ips and rec.get("ip") not in used_ips:
                seen_ips.add(rec.get("ip"))  # GPU and RAM worker of one PC: one row, one wake-up
                lan.append({"kind": "worker", "name": rec.get("name") or rec["ip"], "endpoint": rec["ip"],
                            "ram_mb": 0, "bw": 0, "type": "off", "in_use": False, "compatible": True,
                            "wake_id": mid, "waking": self.sup.known.recently_woken(mid)})
        with self.lock:
            self.lan = lan

    def loop(self) -> None:
        last_scan = 0.0
        while not self.sup.stopping:
            try:
                self.collect()
                if time.time() - last_scan > 30:
                    last_scan = time.time()
                    import threading
                    threading.Thread(target=self.scan_lan, daemon=True).start()
            except Exception as e:  # noqa: BLE001 - keep monitoring alive
                log(f"Dashboard: {e}")
            time.sleep(2)

    # API ---------------------------------------------------------------------

    def set_router(self, body: dict) -> dict:
        if not self.router:
            return {"available": False}
        return self.router.set(body)

    def _fast(self) -> dict:
        """The router's fast model: status and generation speed."""
        import urllib.request

        r = self.router
        out = {"status": r.fast.status, "tps_now": 0.0, "tps_last": self._fast_tps_last, "tokens": None}
        try:
            req = urllib.request.Request(r.fast.base + "/metrics",
                                         headers={"Authorization": f"Bearer {r.fast.key}"} if r.fast.key else {})
            with urllib.request.urlopen(req, timeout=2) as resp:
                for line in resp.read().decode().splitlines():
                    if line.startswith("llamacpp:tokens_predicted_total"):
                        out["tokens"] = _num(line.rpartition(" ")[2])
        except OSError:
            return out
        now = time.time()
        if out["tokens"] is not None:
            if self._fast_last and out["tokens"] > self._fast_last[1]:
                out["tps_now"] = (out["tokens"] - self._fast_last[1]) / max(1e-3, now - self._fast_last[0])
                self._fast_tps_last = out["tps_now"]
                out["tps_last"] = self._fast_tps_last
            self._fast_last = (now, out["tokens"])
        return out

    def status(self) -> dict:
        router = None
        if self.router:
            router = {**self.router.info(), **{"fast_live": self.fast_state}}
        with self.lock:
            self._bench_watchdog()
            return {"router": router or {"available": False}, "rebalance": self.sup.info(),
                    "calibration": self.sup.calib_info(),
                    "hosts": self.hosts.info() if self.hosts else {"hosts": [], "catalog": [], "off": True},
                    "plan": self.sp.info, "master": {**self.state, "uptime_s": int(time.time() - self.started),
                                                      "host": socket.gethostname()},
                    "workers": self.workers, "lan": self.lan, "history": self.history,
                    "bench": self.bench, "models": self.models_list(),
                    "update": self.updater.info() if self.updater
                    else {"installed": False, "release": own_version(), "rpc": RPC_VERSION}}

    def run_bench(self) -> dict:
        import threading

        with self.lock:
            self._bench_watchdog()
            if self.bench.get("running"):
                return self.bench
            if self.sup.state != "running" or (self.state.get("llama") or {}).get("status") != "ready":
                self.bench = {"running": False, "error": "Der Server ist gerade nicht bereit (lädt oder verteilt neu)."}
                return self.bench
            self.bench = {"running": True, "started": int(time.time())}

        def go():
            try:
                r = measure(self.base, self.sp.key, None, 0.7, 64, 0, 1, timeout=BENCH_TIMEOUT_S)
                self.sup.on_timings(r.get("timings") or {})  # the test goes past the router: learn from it here
                res = {"running": False, "finished": int(time.time()), "tps": round(r["tps"], 1),
                       "kb_per_token": round((r["per_rx"] + r["per_tx"]) / 1024, 1),
                       "acceptance": r["acceptance"]}
            except BaseException as e:  # noqa: BLE001 - any failure must end "running", or the button stays grey
                why = "Server antwortet nicht" if isinstance(e, OSError) else "Messung fehlgeschlagen"
                res = {"running": False, "finished": int(time.time()), "error": f"{why} ({type(e).__name__})."}
                log(f"Dashboard test: {type(e).__name__}: {e}")
            with self.lock:
                self.bench = res

        threading.Thread(target=go, daemon=True).start()
        return self.bench

    def switch_role(self, body: dict) -> dict:
        """Asks a worker or host PC to change its role (it needs the
        installer's switch; the request carries the cluster key)."""
        import urllib.error
        import urllib.request

        ctl, role = str(body.get("ctl") or ""), str(body.get("role") or "")
        allowed = {w.get("ctl") for w in self.workers.values() if w.get("ctl")}
        allowed |= {d.get("ctl") for d in self.lan if d.get("ctl")}
        if self.hosts:
            allowed |= {h["addr"] for h in self.hosts.info()["hosts"]}
        if ctl not in allowed:
            return {"ok": False, "error": "unknown machine"}
        try:
            req = urllib.request.Request(f"http://{ctl}/role", data=json.dumps({"role": role}).encode(),
                                         headers={"Authorization": f"Bearer {self.sp.key}",
                                                  "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as r:
                res = json.loads(r.read())
        except urllib.error.HTTPError as e:
            res = {"ok": False, "error": "the machine has another key (or none): run the install script on it "
                                         "with this master's key" if e.code in (401, 404) else f"HTTP {e.code}"}
        except (OSError, ValueError) as e:
            res = {"ok": False, "error": f"not reachable: {e}"}
        if res.get("ok"):
            self.sup.event(f"{ctl} switches to {role}", f"{ctl} wird {'Host' if role == 'host' else 'Worker'}.")
        return res

    def models_list(self) -> dict:
        """Models to offer in the dashboard: on this PC and from the catalog (cached for a minute)."""
        now = time.time()
        if now - getattr(self, "_models_at", 0) > 60:
            self._models_at = now
            try:
                local = [{"name": Path(m["path"]).stem, "path": m["path"], "size_gb": round(m["size_mb"] / 1024, 1)}
                         for m in local_models()]
                extra = CONFIG_DIR / "models"
                if extra.is_dir():
                    local += [{"name": p.stem, "path": str(p), "size_gb": round(p.stat().st_size / 2**30, 1)}
                              for p in extra.glob("*.gguf") if not any(m["path"] == str(p) for m in local)]
            except Exception:  # noqa: BLE001
                local = []
            self._models = {"local": local, "catalog": [{"key": k, "desc": d} for k, _r, _q, d in CATALOG]}
        return self._models

    def chat(self, h, raw: bytes) -> None:
        """The dashboard's test chat: passes the request to the cluster's own
        API (router and all, like any client) and streams the answer back,
        with the router's decision in the headers."""
        import http.client

        try:
            body = json.loads(raw)
            route = str(body.pop("_route", "") or "")
        except ValueError:
            return h._send(400, b'{"error":"bad request"}')
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.sp.key}"}
        if route:
            headers["X-Myrmid-Route"] = route
        conn = http.client.HTTPConnection("127.0.0.1", self.api_port, timeout=900)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
            r = conn.getresponse()
            h.send_response(r.status)
            for k in ("Content-Type", "X-Myrmid-Backend-Utf8", "X-Myrmid-Reason-Utf8"):
                if r.getheader(k):
                    h.send_header(k, r.getheader(k))
            h.send_header("Cache-Control", "no-store")
            h.end_headers()
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(4096)
                if not chunk:
                    break
                h.wfile.write(chunk)
                h.wfile.flush()
        except (OSError, http.client.HTTPException) as e:
            try:
                h._send(502, json.dumps({"error": {"message": f"Keine Antwort vom Router: {e}"}}).encode())
            except OSError:
                pass
        finally:
            conn.close()

    def _bench_watchdog(self) -> None:
        """A test that hangs (server stuck) frees the button after a while."""
        b = self.bench
        if b.get("running") and time.time() - b.get("started", 0) > 3 * BENCH_TIMEOUT_S:
            self.bench = {"running": False, "finished": int(time.time()), "error": "Test abgebrochen: keine Antwort."}

    def start(self) -> Optional[str]:
        import threading

        html_path = next((p for p in (BIN_DIR / "dashboard.html", Path(__file__).resolve().parent / "dashboard.html")
                          if p.exists()), None)
        page = html_path.read_bytes() if html_path else b"<p>dashboard.html missing</p>"
        handler = _json_handler({"/": lambda: (page, "text/html; charset=utf-8"),
                                 "/api/status": self.status,
                                 "/api/monitor": lambda: self.router.monitor() if self.router else {"requests": []},
                                 "/api/keys": lambda: self.router.keys_list() if self.router else {"keys": []},
                                 "/api/stats": lambda: self.router.stats_report() if self.router else {"ranges": {}},
                                 "/api/changelog": changelog_report},
                                {"/api/bench": lambda body: self.run_bench(),
                                 "/api/router": self.set_router,
                                 "/api/rebalance": self.sup.api,
                                 "/api/role": self.switch_role,
                                 "/api/model": self.sup.model_api,
                                 "/api/ctx": self.sup.ctx_api,
                                 "/api/tune": self.sup.tune_api,
                                 "/api/master": self.sup.master_api,
                                 "/api/update": lambda b: self.updater.api(b) if self.updater else {"ok": False},
                                 "/api/wake": lambda b: {"ok": self.sup.known.wake(str(b.get("id") or ""), force=True)},
                                 "/api/hosts": self.hosts.api if self.hosts else (lambda b: {"error": "no hosts"}),
                                 "/api/keys": lambda b: self.router.keys_api(b) if self.router else {"error": "kein Router"},
                                 "/api/cancel": lambda b: self.router.cancel(b) if self.router else {"ok": False},
                                 "/api/requests": lambda b: self.router.requests_all() if self.router else {"requests": []},
                                 "/api/audit": audit_read,
                                 "/api/sampling": lambda b: self.router.sampling.api(
                                     b, sorted({x.group or x.label for x in self.router.backends})) if self.router else {"error": "kein Router"},
                                 "/api/guard": lambda b: self.router.guard.api(b, self.router.keys) if self.router else {"error": "kein Router"}},
                                key=self.sp.key, public=("/",), streams={"/api/chat": self.chat}, audit=audit_write)
        if not _start_http(self.args.host, self.args.dashboard_port, handler):
            return None
        threading.Thread(target=self.loop, daemon=True).start()
        return f"{self.args.dashboard_port}"


# ── Wake-on-LAN and sleep ────────────────────────────────────────────────────
#
# Workers and hosts announce their MAC address; the master remembers every
# machine it has seen (known.json), so it can wake one that is off or
# asleep: a worker when the model doesn't fit without it, a host when a
# request asks for its model. Hosts can sleep after a while without
# requests: the master tells them to, they stop llama-server and suspend
# (through a small root unit, see myrmid-suspend.path), and after
# waking up they load their model again.

KNOWN_STATE = CONFIG_DIR / "known.json"
WAKE_RETRY_S = 600  # a host that didn't wake: not tried again for this long
WAKE_WAIT_S = 240  # how long a request waits for a host to wake up and load
WAKE_REPEAT_S = 300  # don't wake the same machine more often (unless asked)
SUSPEND_FILE = f"{RUN_DIR}/suspend"


def iface_info(ip: str) -> tuple[str, str]:
    """(MAC, broadcast address) of the interface that has this IPv4 address."""
    import fcntl

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for _i, name in socket.if_nameindex():
            req = struct.pack("256s", name[:15].encode())
            try:
                addr = socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, req)[20:24])  # SIOCGIFADDR
            except OSError:
                continue
            if addr != ip:
                continue
            mac = _read(Path(f"/sys/class/net/{name}/address")).strip()
            try:
                bcast = socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8919, req)[20:24])  # SIOCGIFBRDADDR
            except OSError:
                bcast = ""
            wired = not Path(f"/sys/class/net/{name}/wireless").exists()
            return (mac if mac and mac != "00:00:00:00:00:00" and wired else ""), bcast
    finally:
        s.close()
    return "", ""


def send_magic(mac: str, ip: str = "", bcast: str = "") -> bool:
    """Wake-on-LAN: the magic packet to the subnet's broadcast, the global
    broadcast and the last address (ports 9 and 7)."""
    hexmac = re.sub(r"[^0-9a-fA-F]", "", mac)
    if len(hexmac) != 12:
        return False
    packet = b"\xff" * 6 + bytes.fromhex(hexmac) * 16
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sent = False
    for target in [t for t in (bcast, "255.255.255.255", ip) if t]:
        for port in (9, 7):
            try:
                s.sendto(packet, (target, port))
                sent = True
            except OSError:
                pass
    s.close()
    return sent


class Known:
    """Machines the master has seen, with what it takes to wake them."""

    def __init__(self):
        import threading

        self.lock = threading.Lock()
        self.machines: dict[str, dict] = {}
        self.woken: dict[str, float] = {}
        try:
            self.machines = json.loads(KNOWN_STATE.read_text()).get("machines", {})
        except (OSError, ValueError):
            pass

    def note(self, mid: str, kind: str, name: str, ip: str, txt_or_status: dict) -> None:
        mac = txt_or_status.get("mac") or ""
        if not mac:
            return
        rec = {"kind": kind, "name": name, "ip": ip, "mac": mac, "bcast": txt_or_status.get("bcast") or "",
               "seen": int(time.time()), "port": txt_or_status.get("port"),
               "model": txt_or_status.get("model") or "", "api_port": txt_or_status.get("api_port"),
               "path": txt_or_status.get("path") or "", "pc": txt_or_status.get("pc") or ""}
        with self.lock:
            old = self.machines.get(mid)
            changed = not old or any(old.get(k) != rec[k]
                                     for k in ("mac", "ip", "name", "bcast", "port", "model", "path", "pc"))
            if changed or rec["seen"] - old.get("seen", 0) > 3600:
                self.machines[mid] = rec
                self._save()

    def _save(self) -> None:
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            KNOWN_STATE.write_text(json.dumps({"machines": self.machines}, indent=1))
        except OSError:
            pass

    def forget(self, mid: str) -> None:
        with self.lock:
            if self.machines.pop(mid, None) is not None:
                self._save()

    def wake(self, mid: str, force: bool = False) -> bool:
        rec = self.machines.get(mid)
        if not rec:
            return False
        now = time.time()
        if not force and now - self.woken.get(mid, 0) < WAKE_REPEAT_S:
            return False
        self.woken[mid] = now
        ok = send_magic(rec["mac"], rec.get("ip", ""), rec.get("bcast", ""))
        if ok:
            log(f"Wake-on-LAN sent to {rec['name']} ({rec['mac']})")
        return ok

    def recently_woken(self, mid: str) -> bool:
        return time.time() - self.woken.get(mid, 0) < WAKE_WAIT_S


def request_suspend() -> tuple[bool, str]:
    """Suspends this PC: through the root helper unit (a file it watches),
    or directly when allowed (root, or a desktop session)."""
    custom = env("SUSPEND_CMD")  # e.g. "systemctl hibernate"
    if custom:
        import shlex

        r = subprocess.run(shlex.split(custom), capture_output=True, text=True)
        return r.returncode == 0, (r.stderr.strip() or custom)[:200]
    p = Path(SUSPEND_FILE)
    if p.parent.is_dir() and os.access(p.parent, os.W_OK) and \
            Path("/etc/systemd/system/myrmid-suspend.path").exists():
        p.write_text(str(int(time.time())))
        return True, "helper"
    r = subprocess.run(["systemctl", "suspend"], capture_output=True, text=True)
    if r.returncode == 0:
        return True, "systemctl"
    return False, (r.stderr.strip() or "systemctl suspend failed")[:200]


# ── Switching a PC between worker and host ─────────────────────────────────
#
# Both services are installed on a node PC; one runs. The master asks the
# running one (authenticated with the cluster key) to switch; the service has
# no root rights, so it leaves the wanted role in a file that a small root
# unit watches (myrmid-role.path): it stops one service and starts the other.

ROLE_FILE = f"{RUN_DIR}/role"
ROLE_HELPER = Path("/etc/systemd/system/myrmid-role.path")


def can_switch_role() -> bool:
    d = Path(ROLE_FILE).parent
    return ROLE_HELPER.exists() and d.is_dir() and os.access(d, os.W_OK)


def request_role(role: str) -> dict:
    if role not in ("worker", "host"):
        return {"ok": False, "error": "role must be worker or host"}
    if not can_switch_role():
        return {"ok": False, "error": "this PC can't switch roles yet: run the install script on it once "
                                      "(it sets up both services and the switch)"}
    Path(ROLE_FILE).write_text(role)
    log(f"Switching this PC to {role} (the other service starts in a moment)")
    return {"ok": True, "role": role}


# ── Power limits of the NVIDIA cards ───────────────────────────────────────
#
# The host card shows each card's limit (nvidia-smi -pl) and sets it through
# the root helper (action "gpu-power"). The wanted limits are kept by PCI
# address in /etc/myrmid/gpu-power.json; myrmid-gpu-power.service (oneshot,
# at boot) sets them again: the driver forgets them on every start.

GPU_POWER_UNIT = "myrmid-gpu-power.service"
_GPU_POWER_CACHE: dict = {"at": 0.0, "cards": []}


def gpu_power_conf_path() -> Path:
    return UPDATE_CONF.parent / "gpu-power.json"


def gpu_power_saved() -> dict[str, int]:
    try:
        raw = json.loads(gpu_power_conf_path().read_text()).get("limits") or {}
        return {str(k).lower(): int(v) for k, v in raw.items() if v}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def gpu_power_cards(fresh: bool = False) -> list[dict]:
    """Each NVIDIA card's power limits (W), as nvidia-smi numbers them; cached a little (the host card polls)."""
    if not fresh and time.time() - _GPU_POWER_CACHE["at"] < 20:
        return _GPU_POWER_CACHE["cards"]
    cards: list[dict] = []
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,pci.bus_id,name,power.limit,power.default_limit,"
                 "power.min_limit,power.max_limit,power.draw", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10).stdout
            for line in res.strip().splitlines():
                f = [x.strip() for x in line.split(",")]
                if len(f) < 8:
                    continue
                cards.append({"index": int(f[0]), "bus": f[1].lower(), "name": f[2], "limit_w": _num(f[3]),
                              "default_w": _num(f[4]), "min_w": _num(f[5]), "max_w": _num(f[6]),
                              "draw_w": _num(f[7])})
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    _GPU_POWER_CACHE.update(at=time.time(), cards=cards)
    return cards


def gpu_power_info() -> dict:
    """For the host card: the cards, what is saved, and whether this PC can set it from the dashboard."""
    saved = gpu_power_saved()
    cards = [{**c, "saved_w": saved.get(c["bus"])} for c in gpu_power_cards()]
    return {"cards": cards, "possible": UPDATE_HELPER.exists() and os.access(RUN_DIR, os.W_OK),
            "service": (UNIT_DIR / GPU_POWER_UNIT).exists(),
            # the one-off unit suggested before MyrmidLM could do this would fight with ours
            "foreign": (UNIT_DIR / "gpu-powerlimit.service").exists()}


def _gpu_power_set(bus: str, watts: int) -> str:
    """Sets one card (root); returns an error text or ""."""
    subprocess.run(["nvidia-smi", "-i", bus, "-pm", "1"], capture_output=True, text=True, timeout=30)
    r = subprocess.run(["nvidia-smi", "-i", bus, "-pl", str(watts)], capture_output=True, text=True, timeout=30)
    return "" if r.returncode == 0 else (r.stderr or r.stdout).strip()[-200:] or f"nvidia-smi exit {r.returncode}"


def gpu_power_apply() -> list[str]:
    """At boot (myrmid-gpu-power.service): sets the saved limits again. Cards no longer there are skipped."""
    errors: list[str] = []
    cards = {c["bus"]: c for c in gpu_power_cards(fresh=True)}
    for bus, w in gpu_power_saved().items():
        c = cards.get(bus)
        if not c:
            log(f"Power limit: no card at {bus} (left out)")
            continue
        err = _gpu_power_set(bus, w)
        log(f"Power limit: GPU {c['index']} {c['name']} -> {w} W" + (f" failed: {err}" if err else ""))
        if err:
            errors.append(f"GPU {c['index']}: {err}")
    return errors


def _gpu_power_unit_text() -> str:
    return f"""[Unit]
Description=MyrmidLM: power limits of the NVIDIA cards (set in the dashboard, kept in {gpu_power_conf_path()})
After=nvidia-persistenced.service systemd-modules-load.service
Before=myrmid-host.service myrmid-worker.service myrmid-server.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart={PREFIX / "current" / "bin" / "myrmid"} gpu-power apply

[Install]
WantedBy=multi-user.target
"""


def gpu_power_apply_request(req: dict) -> dict:
    """The dashboard's power limits (root): {"limits": {pci-address: watts, or 0/None = back to the default}}."""
    want = req.get("limits")
    if not isinstance(want, dict) or not want:
        raise UpdateError("power limit: no cards given")
    cards = {c["bus"]: c for c in gpu_power_cards(fresh=True)}
    saved = gpu_power_saved()
    errors: list[str] = []
    for bus, w in want.items():
        bus = str(bus).lower()
        c = cards.get(bus)
        if not c:
            raise UpdateError(f"power limit: no NVIDIA card at {bus}")
        try:
            w = int(round(float(w))) if w not in (None, "", 0, "0") else 0
        except (TypeError, ValueError):
            raise UpdateError(f"power limit: not a number: {w!r}")
        if w and c["min_w"] is not None and c["max_w"] is not None and not c["min_w"] <= w <= c["max_w"]:
            raise UpdateError(f"power limit GPU {c['index']}: {w} W is outside {c['min_w']:.0f}-{c['max_w']:.0f} W")
        target = w or int(round(c["default_w"] or 0))
        if not target:
            raise UpdateError(f"power limit GPU {c['index']}: this card can't be limited")
        err = _gpu_power_set(bus, target)
        if err:
            errors.append(f"GPU {c['index']}: {err}")
            continue
        if w and w != c["default_w"]:
            saved[bus] = w
        else:
            saved.pop(bus, None)
        log(f"Power limit: GPU {c['index']} {c['name']} -> {target} W" + ("" if w else " (default)"))
    p = gpu_power_conf_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"limits": saved}, indent=1) + "\n")
    os.chmod(p, 0o644)
    unit = UNIT_DIR / GPU_POWER_UNIT
    if saved:
        unit.write_text(_gpu_power_unit_text())
        _systemctl("daemon-reload")
        _systemctl("enable", GPU_POWER_UNIT)
    elif unit.exists():
        _systemctl("disable", GPU_POWER_UNIT)
        unit.unlink()
        _systemctl("daemon-reload")
    _GPU_POWER_CACHE["at"] = 0.0
    if errors:
        raise UpdateError("power limit: " + "; ".join(errors))
    return {"ok": True, "limits": saved}


def cmd_gpu_power(args) -> None:
    if args.what == "status":
        cards = gpu_power_info()["cards"]
        if not cards:
            die("no NVIDIA card found (nvidia-smi)")
        for c in cards:
            rng = f"{c['min_w']:.0f}-{c['max_w']:.0f} W" if c["min_w"] is not None and c["max_w"] is not None else "?"
            lim = f"{c['limit_w']:.0f} W" if c["limit_w"] is not None else "?"
            print(f"GPU {c['index']} {c['name']} ({c['bus']}): limit {lim}, range {rng}, "
                  f"default {c['default_w'] or 0:.0f} W" + (f", saved {c['saved_w']} W" if c["saved_w"] else ""))
        print(f"Boot service {GPU_POWER_UNIT}: {'on' if _unit_enabled(GPU_POWER_UNIT) else 'off'}")
        return
    if os.geteuid() != 0:
        die("power limits need root: run it with sudo")
    try:
        if args.what == "apply":
            errors = gpu_power_apply()
            if errors:
                die("; ".join(errors))
            return
        if args.gpu is None or args.watts is None:
            die("myrmid gpu-power set GPU WATT (0 = the card's default)")
        cards = gpu_power_cards(fresh=True)
        c = next((c for c in cards if args.gpu.lower() in (str(c["index"]), c["bus"])), None)
        if not c:
            die(f"no NVIDIA card {args.gpu}: myrmid gpu-power status lists them")
        gpu_power_apply_request({"limits": {c["bus"]: args.watts}})
        print(f"GPU {c['index']} {c['name']}: " + (f"{args.watts} W, kept across reboots" if args.watts not in ("0", "")
                                                    else "back to the default"))
    except UpdateError as e:
        die(str(e))


def request_gpu_power(body: dict) -> dict:
    """The host's /power (from the master): hands the limits to the root helper and waits a moment for it."""
    limits = body.get("limits")
    if not isinstance(limits, dict) or not limits:
        return {"ok": False, "error": "keine Karte angegeben"}
    res = request_update({"action": "gpu-power", "limits": limits})
    if not res.get("ok"):
        return res
    for _ in range(40):  # nvidia-smi takes a second or two per card
        time.sleep(0.25)
        if not Path(UPDATE_REQUEST).exists():
            break
    time.sleep(0.5)
    _GPU_POWER_CACHE["at"] = 0.0
    cards = {c["bus"]: c for c in gpu_power_cards(fresh=True)}
    wrong = []
    for b, w in limits.items():
        c, w = cards.get(str(b).lower()), _num(str(w or 0)) or 0
        target = w or (c or {}).get("default_w")
        if c and target and c["limit_w"] is not None and abs(c["limit_w"] - target) > 1:
            wrong.append(f"GPU {c['index']}")
    if wrong:
        return {"ok": False, "error": f"Power-Limit nicht übernommen ({', '.join(wrong)}): "
                                      "Details mit journalctl -u myrmid-update-request"}
    return {"ok": True}


# ── Model storage: list and delete models, move them to another drive ─────────
#
# The root helper (actions "models-scan", "model-delete", "storage-set") looks
# into each engine's model folder: llama.cpp's GGUFs of the host service,
# Strata's and PolyStrata's data folder, Maya's models folder, ninfer's models,
# vLLM's Hugging Face cache. A model is "in use" when a process has one of its
# files open or mapped. Deleting takes only what a fresh scan lists, by its id.
#
# Another drive: each engine's model folder moves to <drive>/myrmid-models/<engine>
# and a symlink stays in its place, so the engines (and their downloads) use the
# new drive without any setting of their own. The host service may write there
# (a drop-in with ReadWritePaths and an owner fix before it starts).

STORAGE_CONF = Path(env("STORAGE_CONF", "/etc/myrmid/storage.json"))
STORAGE_SCAN = Path(f"{RUN_DIR}/models.json")         # the last scan, for the host's status (no secrets in it)
STORAGE_MOVE = Path(f"{RUN_DIR}/storage-move.json")   # progress of a move
STORAGE_RESULT = Path(f"{RUN_DIR}/storage-result.json")  # how the last request ended
STORAGE_UNIT = "myrmid-storage-move"
STORAGE_SUB = "myrmid-models"
STORAGE_MIN_FREE_GB = 20
HOST_MODELS = (Path("/var/lib/private/myrmid/models"), Path("/var/lib/myrmid/models"))
HOST_STORAGE_DROPIN = Path(env("UNIT_DIR", "/etc/systemd/system")) / "myrmid-host.service.d" / "storage.conf"
SYSTEM_MOUNTS = ("/", "/boot", "/boot/efi", "/var", "/usr", "/home", "/opt", "/srv", "/tmp")


def _storage_result(action: str, ok: bool, error: str, res: dict) -> None:
    tmp = STORAGE_RESULT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"at": time.time(), "action": action, "ok": ok, "error": error,
                               **{k: v for k, v in res.items() if k in ("deleted", "freed_gb", "note", "to")}},
                              ensure_ascii=False))
    os.chmod(tmp, 0o644)
    os.replace(tmp, STORAGE_RESULT)


def storage_conf() -> dict:
    try:
        d = json.loads(STORAGE_CONF.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _home_of(user: str) -> Optional[Path]:
    import pwd
    try:
        return Path(pwd.getpwnam(user).pw_dir)
    except KeyError:
        return None


def model_roots() -> list[dict]:
    """Every engine's model folder on this PC: {engine, label, kind, root, owner (user or "")}."""
    out = []
    host = next((p for p in HOST_MODELS if p.exists() or p.is_symlink()), None)
    if host:
        out.append({"engine": "llama", "label": "llama.cpp", "kind": "llama", "root": host, "models": host, "owner": ""})
    for x in EXTS.values():
        conf = strata_conf(x)
        if not conf:
            continue
        d, user = Path(conf["dir"]), str(conf.get("user") or "")
        home = _home_of(user) if user else None
        roots: list[Path] = []
        if x.kind == "strata":
            data = None
            if home and x.key == "strata":
                try:
                    data = json.loads((home / ".config" / "strata" / "settings.json").read_text()).get("data_dir")
                except (OSError, ValueError, AttributeError):
                    data = None
            cands = [Path(data)] if data else []
            cands += [d.parent / f"{n}-data" for n in (x.label, *x.dir_names)]
            # the whole data folder moves (Strata checks the free space there), the models are in its models/
            roots = [next((c for c in cands if (c / "models").exists()), cands[0])]
        elif x.kind == "maya":
            seen = set()
            for cfg in sorted(d.glob("maya-*.json")):
                try:
                    md = (json.loads(cfg.read_text()).get("installer") or {}).get("models_dir")
                except (OSError, ValueError, AttributeError):
                    md = None
                if md and md not in seen:
                    seen.add(md)
                    roots.append(Path(md))
            if not roots:
                roots = [d.parent / "Maya-data" / "models"]
        elif x.kind == "ninfer":
            roots = [d / "models"]
        elif x.kind == "vllm" and home:
            roots = [home / ".cache" / "huggingface" / "hub"]
        for i, r in enumerate(roots):
            out.append({"engine": x.key + (f"-{i}" if i else ""), "label": x.label, "kind": x.kind, "root": r,
                        "models": r / "models" if x.kind == "strata" else r, "owner": user})
    return out


def _du(p: Path) -> tuple[int, int, float]:
    """(bytes on disk, files, newest mtime) of a file or folder, symlinks followed once at the top."""
    try:
        real = p.resolve()
        if real.is_file():
            st = real.stat()
            return st.st_blocks * 512, 1, st.st_mtime
    except OSError:
        return 0, 0, 0.0
    size, n, newest = 0, 0, 0.0
    for dirpath, _dirs, files in os.walk(real):
        for f in files:
            try:
                st = os.lstat(os.path.join(dirpath, f))
            except OSError:
                continue
            size += st.st_blocks * 512
            n += 1
            newest = max(newest, st.st_mtime)
    return size, n, newest


def _units(root: dict) -> list[dict]:
    """The models in one engine folder: what a person would call one model, with its paths."""
    r: Path = root["models"]
    try:
        base = r.resolve()
        if not base.is_dir():
            return []
    except OSError:
        return []
    units: list[dict] = []
    kind = root["kind"]
    if kind == "llama":  # one folder of GGUFs: a model is its shards (and nothing else)
        groups: dict[str, list[Path]] = {}
        for f in sorted(base.iterdir()):
            if f.is_file() and f.name.lower().endswith((".gguf", ".gguf.part", ".part")):
                stem = SPLIT_RE.sub("", f.name).removesuffix(".part")
                stem = re.sub(r"\.gguf$", "", stem, flags=re.I)
                groups.setdefault(stem, []).append(f)
        for name, files in groups.items():
            units.append({"name": name, "paths": files, "partial": any(f.name.endswith(".part") for f in files)})
    elif kind == "strata":  # a folder per model (models/<family>/<…>/<model>) holding its GGUFs
        for dirpath, dirs, files in os.walk(base):
            depth = Path(dirpath).relative_to(base).parts
            if len(depth) > 5:
                dirs[:] = []
                continue
            if Path(dirpath) != base and any(f.lower().endswith((".gguf", ".gguf.part")) for f in files):
                rel = Path(dirpath).relative_to(base)
                units.append({"name": str(rel), "paths": [Path(dirpath)], "partial": any(f.endswith(".part") for f in files)})
                dirs[:] = []  # its sub-folders belong to it
        units += [{"name": f.name, "paths": [f], "partial": f.name.endswith(".part")} for f in sorted(base.iterdir())
                  if f.is_file() and f.name.lower().endswith((".gguf", ".gguf.part"))]
    elif kind == "vllm":
        units = [{"name": p.name[len("models--"):].replace("--", "/"), "paths": [p], "partial": False}
                 for p in sorted(base.iterdir()) if p.is_dir() and p.name.startswith("models--")]
    else:  # Maya, ninfer: every entry of the models folder
        units = [{"name": p.name, "paths": [p], "partial": p.name.endswith(".part")}
                 for p in sorted(base.iterdir()) if not p.name.startswith(".")]
    return units


def _open_files() -> dict[str, str]:
    """Paths that a process has open or mapped -> that process (name and pid)."""
    out: dict[str, str] = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            name = Path(f"/proc/{pid}/comm").read_text().strip()
        except OSError:
            continue
        who = f"{name} ({pid})"
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    t = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if t.startswith("/"):
                    out.setdefault(t, who)
        except OSError:
            pass
        try:
            with open(f"/proc/{pid}/maps") as f:
                for line in f:
                    p = line.split(None, 5)
                    if len(p) == 6 and p[5].startswith("/"):
                        out.setdefault(p[5].strip(), who)
        except OSError:
            pass
    return out


def _mount_of(p: Path, disks: list[dict]) -> str:
    try:
        real = str(p.resolve())
    except OSError:
        return ""
    best = ""
    for d in disks:
        m = d["mount"]
        if (real == m or real.startswith(m.rstrip("/") + "/")) and len(m) > len(best):
            best = m
    return best


def _unit_id(paths: list[Path]) -> str:
    return hashlib.sha1("\0".join(sorted(str(p) for p in paths)).encode()).hexdigest()[:16]


def models_scan() -> dict:
    """All models of all engines, with size, drive and whether something uses them; written for the host."""
    disks = disk_usage_list(limit=12)
    opened = _open_files()
    roots_out, units_out = [], []
    for root in model_roots():
        r = root["root"]
        try:
            link = r.is_symlink()
            real = r.resolve()
        except OSError:
            link, real = False, r
        roots_out.append({"engine": root["engine"], "label": root["label"], "path": str(r), "real": str(real),
                          "moved": link, "mount": _mount_of(r, disks), "exists": real.exists()})
        for u in _units(root):
            size = files = 0
            newest = 0.0
            for p in u["paths"]:
                s, n, m = _du(p)
                size, files, newest = size + s, files + n, max(newest, m)
            reals = [str(p.resolve()) for p in u["paths"]]
            user = next((who for path, who in opened.items()
                         if any(path == rp or path.startswith(rp.rstrip("/") + "/") for rp in reals)), "")
            units_out.append({"id": _unit_id(u["paths"]), "engine": root["engine"], "label": root["label"],
                              "name": u["name"], "bytes": size, "files": files, "changed": int(newest),
                              "partial": bool(u["partial"]), "mount": _mount_of(u["paths"][0], disks),
                              "in_use": user, "paths": [str(p) for p in u["paths"]]})
    units_out.sort(key=lambda u: (-u["bytes"]))
    res = {"at": int(time.time()), "roots": roots_out, "units": units_out, "disks": disks,
           "target": storage_conf(), "candidates": storage_candidates(disks)}
    tmp = STORAGE_SCAN.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False))
    os.chmod(tmp, 0o644)
    os.replace(tmp, STORAGE_SCAN)
    return res


def model_delete(uid: str) -> dict:
    """Deletes one model a fresh scan lists (by id), unless a process uses it."""
    if not re.fullmatch(r"[0-9a-f]{16}", uid or ""):
        raise UpdateError("unbekanntes Modell")
    scan = models_scan()
    u = next((x for x in scan["units"] if x["id"] == uid), None)
    if not u:
        raise UpdateError("Modell nicht (mehr) gefunden: Liste neu laden")
    if u["in_use"]:
        raise UpdateError(f"{u['name']} wird gerade benutzt ({u['in_use']}): erst das Modell entladen oder die Engine stoppen")
    roots = {r["engine"]: Path(r["real"]) for r in scan["roots"]}
    base = roots.get(u["engine"])
    for p in map(Path, u["paths"]):
        real = p.resolve()
        if base is None or not str(real).startswith(str(base).rstrip("/") + "/") or real == base:
            raise UpdateError(f"{p} liegt nicht im Modellordner von {u['label']}: nicht gelöscht")
    freed = u["bytes"]
    for p in map(Path, u["paths"]):
        real = p.resolve()
        if real.is_dir():
            shutil.rmtree(real)
        elif real.exists():
            real.unlink()
        if p.is_symlink():
            p.unlink()
    log(f"Models: deleted {u['label']} {u['name']} ({freed / 2**30:.1f} GB)")
    models_scan()
    return {"ok": True, "deleted": u["name"], "freed_gb": round(freed / 2**30, 1)}


def storage_candidates(disks: Optional[list] = None) -> list[dict]:
    """Drives that can take the models: real file systems apart from the system's (/, /boot, /home ...),
    writable, with room."""
    out = []
    for d in disks if disks is not None else disk_usage_list(limit=12):
        if d["mount"] in SYSTEM_MOUNTS:
            continue
        free_gb = (d["total_mb"] - d["used_mb"]) / 1024
        out.append({**d, "free_gb": round(free_gb, 1), "ok": free_gb >= STORAGE_MIN_FREE_GB})
    return out


def _storage_owner(root: dict) -> tuple[int, int]:
    """Who the files must belong to: the engine's user, or the host service's (dynamic) user."""
    import pwd
    if root["owner"]:
        pw = pwd.getpwnam(root["owner"])
        return pw.pw_uid, pw.pw_gid
    for p in (Path("/var/lib/private/myrmid"), Path("/var/lib/myrmid")):
        try:
            st = p.stat()
            return st.st_uid, st.st_gid
        except OSError:
            continue
    return 0, 0


def _chown_tree(p: Path, uid: int, gid: int) -> None:
    for dirpath, dirs, files in os.walk(p):
        for n in [dirpath] + [os.path.join(dirpath, f) for f in files]:
            try:
                os.lchown(n, uid, gid)
            except OSError:
                pass


def _move_progress(**kw) -> None:
    st = {}
    try:
        st = json.loads(STORAGE_MOVE.read_text())
    except (OSError, ValueError):
        pass
    st.update(kw, at=int(time.time()))
    tmp = STORAGE_MOVE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False))
    os.chmod(tmp, 0o644)
    os.replace(tmp, STORAGE_MOVE)


def _copy_tree(src: Path, dst: Path, done: list) -> None:
    """Copies src into dst (files keep their times), counting the bytes for the progress."""
    for dirpath, dirs, files in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in files:
            s, t = Path(dirpath) / f, dst / rel / f
            if s.is_symlink():
                if not t.exists():
                    os.symlink(os.readlink(s), t)
                continue
            if t.exists() and t.stat().st_size == s.stat().st_size:
                done[0] += s.stat().st_size
                continue
            shutil.copy2(s, t)
            done[0] += s.stat().st_size
            if time.time() - done[1] > 2:
                done[1] = time.time()
                _move_progress(done_bytes=done[0], current=str(rel / f))


def _host_dropin(target: Optional[Path]) -> None:
    """The host service may write to the models on the other drive (and their files are its own again
    before it starts: a dynamic user's id can change)."""
    if target is None:
        if HOST_STORAGE_DROPIN.exists():
            HOST_STORAGE_DROPIN.unlink()
            _systemctl("daemon-reload")
        return
    HOST_STORAGE_DROPIN.parent.mkdir(parents=True, exist_ok=True)
    HOST_STORAGE_DROPIN.write_text(
        "# MyrmidLM: the models are on another drive (dashboard, Modellablage)\n[Service]\n"
        f"ReadWritePaths={target}\nExecPaths=-{target}\n"
        f"ExecStartPre=+{PREFIX / 'current' / 'bin' / 'myrmid'} storage fix-owner\n")
    _systemctl("daemon-reload")


def storage_move(to: str) -> dict:
    """Moves every engine's model folder to <to>/myrmid-models/<engine> (or back to the system drive with
    "system"), leaving a symlink in its place. Runs as its own unit (myrmid storage move)."""
    _move_progress(running=True, phase="Vorbereitung", error="", done_bytes=0, total_bytes=0, current="", to=to,
                   started=int(time.time()), finished=0)
    try:
        roots = model_roots()
        if to != "system":
            dest_base = Path(to) / STORAGE_SUB
            mount = next((c for c in storage_candidates() if c["mount"] == to), None)
            if not mount:
                raise UpdateError(f"{to} ist kein geeignetes Laufwerk (eigenes Dateisystem, nicht das System)")
        total = sum(_du(r["root"])[0] for r in roots if r["root"].exists() and not (
            to != "system" and r["root"].is_symlink() and str(r["root"].resolve()).startswith(str(Path(to)))))
        if to != "system":
            free = shutil.disk_usage(to).free
            if free < total + STORAGE_MIN_FREE_GB * 2**30:
                raise UpdateError(f"zu wenig Platz auf {to}: {free / 2**30:.0f} GB frei, gebraucht "
                                  f"{total / 2**30:.0f} GB und {STORAGE_MIN_FREE_GB} GB Reserve")
        _move_progress(total_bytes=total, phase="Kopieren")
        done = [0, time.time()]
        host_target = None
        for r in roots:
            p: Path = r["root"]
            uid, gid = _storage_owner(r)
            if to == "system":  # back: the link's target into a real folder at the old place
                if not p.is_symlink():
                    continue
                src = p.resolve()
                tmp = p.with_name(p.name + ".myrmid-back")
                _copy_tree(src, tmp, done)
                _chown_tree(tmp, uid, gid)
                p.unlink()
                os.replace(tmp, p)
                shutil.rmtree(src, ignore_errors=True)
                log(f"Storage: {r['label']} models back in {p}")
                continue
            dest = dest_base / r["engine"]
            if p.is_symlink() and p.resolve() == dest.resolve():
                if r["kind"] == "llama":
                    host_target = dest
                continue
            src = p.resolve() if p.exists() else None
            dest.mkdir(parents=True, exist_ok=True)
            if src and src.is_dir():
                _copy_tree(src, dest, done)
            _chown_tree(dest_base if dest_base.exists() else dest, *(_storage_owner(r)))
            os.chown(dest, uid, gid)
            old = p.with_name(p.name + ".myrmid-old")
            if p.is_symlink():
                p.unlink()
            elif p.exists():
                os.replace(p, old)
            p.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(dest, p)
            if old.exists():
                shutil.rmtree(old, ignore_errors=True)
            if src and p != src and src.exists() and src != dest.resolve() and not str(src).startswith(str(dest_base)):
                shutil.rmtree(src, ignore_errors=True)  # an earlier move's folder on a third drive
            if r["kind"] == "llama":
                host_target = dest
            log(f"Storage: {r['label']} models now on {dest}")
        os.chmod(dest_base, 0o755) if to != "system" and dest_base.exists() else None
        _host_dropin(host_target)
        conf = storage_conf()
        conf.update(mount="" if to == "system" else to, moved_at=int(time.time()))
        STORAGE_CONF.parent.mkdir(parents=True, exist_ok=True)
        STORAGE_CONF.write_text(json.dumps(conf, indent=1) + "\n")
        if _unit_active("myrmid-host"):
            _systemctl("restart", "myrmid-host")
        _move_progress(running=False, phase="fertig", finished=int(time.time()), done_bytes=done[0])
        models_scan()
        return {"ok": True}
    except Exception as e:  # noqa: BLE001 - shown in the dashboard
        log(f"Storage: move failed: {e}")
        _move_progress(running=False, phase="Fehler", error=str(e)[:400], finished=int(time.time()))
        return {"ok": False, "error": str(e)}


def storage_set(req: dict) -> dict:
    """The dashboard's Modellablage: mode "system", "disk" (with mount) or "auto" (the drive with the most
    room). A move runs as its own unit."""
    mode = str(req.get("mode") or "")
    if mode not in ("system", "disk", "auto"):
        raise UpdateError("Modellablage: system, disk oder auto")
    to = "system"
    if mode == "disk":
        to = str(req.get("mount") or "")
        if not any(c["mount"] == to and c["ok"] for c in storage_candidates()):
            raise UpdateError(f"{to or '?'} ist kein geeignetes Laufwerk (mindestens {STORAGE_MIN_FREE_GB} GB frei)")
    elif mode == "auto":
        cands = [c for c in storage_candidates() if c["ok"]]
        if not cands:
            conf = {**storage_conf(), "mode": "auto"}
            STORAGE_CONF.parent.mkdir(parents=True, exist_ok=True)
            STORAGE_CONF.write_text(json.dumps(conf, indent=1) + "\n")
            return {"ok": True, "note": "Noch kein weiteres Laufwerk: Myrmid verschiebt, sobald eines eingebunden ist"}
        to = max(cands, key=lambda c: c["free_gb"])["mount"]
    conf = {**storage_conf(), "mode": mode}
    STORAGE_CONF.parent.mkdir(parents=True, exist_ok=True)
    STORAGE_CONF.write_text(json.dumps(conf, indent=1) + "\n")
    if (conf.get("mount") or "system") == to:
        return {"ok": True, "note": "schon so"}
    try:
        if json.loads(STORAGE_MOVE.read_text()).get("running"):
            raise UpdateError("es wird schon verschoben")
    except (OSError, ValueError):
        pass
    r = subprocess.run(["systemd-run", f"--unit={STORAGE_UNIT}", "--collect", "--quiet", "-p", "TimeoutStartSec=24h",
                        str(PREFIX / "current" / "bin" / "myrmid"), "storage", "move", "--to", to],
                       capture_output=True, text=True, timeout=30)
    if r.returncode:
        raise UpdateError(f"systemd-run: {(r.stderr or r.stdout).strip()[:300]}")
    _move_progress(running=True, phase="startet", to=to, error="", done_bytes=0, total_bytes=0)
    return {"ok": True, "to": to}


def storage_auto_check() -> None:
    """The daily timer: with "auto", a drive that came since takes the models; with a drive chosen, an engine
    installed since moves its models there too."""
    conf = storage_conf()
    try:
        if json.loads(STORAGE_MOVE.read_text()).get("running"):
            return
    except (OSError, ValueError):
        pass
    mount = conf.get("mount") or ""
    try:
        if mount and os.path.ismount(mount):
            dest = Path(mount) / STORAGE_SUB
            behind = [r for r in model_roots() if r["root"].exists() and not (
                r["root"].is_symlink() and str(r["root"].resolve()).startswith(str(dest)))]
            if behind:
                log(f"Storage: {', '.join(r['label'] for r in behind)} not yet on {mount}: moving")
                subprocess.run(["systemd-run", f"--unit={STORAGE_UNIT}", "--collect", "--quiet", "-p",
                                "TimeoutStartSec=24h", str(PREFIX / "current" / "bin" / "myrmid"), "storage", "move",
                                "--to", mount], capture_output=True, text=True, timeout=30)
            return
        if conf.get("mode") == "auto" and not mount and any(c["ok"] for c in storage_candidates()):
            storage_set({"mode": "auto"})
    except UpdateError as e:
        log(f"Storage: {e}")


def storage_fix_owner() -> None:
    """ExecStartPre of the host service (as root): its models on the other drive belong to its user again."""
    for r in model_roots():
        if r["kind"] == "llama" and r["root"].is_symlink():
            uid, gid = _storage_owner(r)
            _chown_tree(r["root"].resolve(), uid, gid)


def cmd_storage(args) -> None:
    if args.what == "scan":
        print(json.dumps(models_scan(), indent=1, ensure_ascii=False, default=str))
    elif args.what == "move":
        res = storage_move(args.to or "system")
        if not res.get("ok"):
            die(res.get("error") or "move failed")
    elif args.what == "fix-owner":
        storage_fix_owner()
    elif args.what == "auto":
        storage_auto_check()


def request_models(body: dict) -> dict:
    """The host's /models (from the master): scan, delete or the Modellablage, through the root helper."""
    act = str(body.get("action") or "scan")
    if act == "status":
        return storage_status()
    req = {"scan": {"action": "models-scan"}, "delete": {"action": "model-delete", "id": str(body.get("id") or "")},
           "storage": {"action": "storage-set", "mode": str(body.get("mode") or ""), "mount": str(body.get("mount") or "")}
           }.get(act)
    if not req:
        return {"ok": False, "error": "unbekannte Aktion"}
    before = time.time()
    res = request_update(req)
    if not res.get("ok"):
        return res
    done = {}
    for _ in range(480):  # a scan of large folders, or deleting a big model, takes a few seconds
        time.sleep(0.25)
        try:
            done = json.loads(STORAGE_RESULT.read_text())
            if float(done.get("at") or 0) >= before - 1 and done.get("action") == req["action"]:
                break
        except (OSError, ValueError):
            pass
        done = {}
    st = storage_status()
    if not done:
        st["error"] = "Keine Antwort vom Root-Helfer (journalctl -u myrmid-update-request)"
    elif not done.get("ok"):
        st["error"] = done.get("error") or "fehlgeschlagen"
    else:
        st["result"] = {k: v for k, v in done.items() if k not in ("at", "action", "ok", "error")}
    return st


def storage_status() -> dict:
    try:
        scan = json.loads(STORAGE_SCAN.read_text())
    except (OSError, ValueError):
        scan = {}
    try:
        move = json.loads(STORAGE_MOVE.read_text())
    except (OSError, ValueError):
        move = {}
    return {"ok": True, **scan, "move": move}


# ── Updates ──────────────────────────────────────────────────────────────────
#
# Releases are the git tags vX.Y.Z of the MyrmidLM repo (llama.cpp moves only
# with a release: LLAMA_CPP_COMMIT is part of it). Each PC builds a new
# release in the background into /opt/myrmid/releases/X.Y.Z while its
# services keep running the old one, then switches the link
# /opt/myrmid/current and restarts them. If they don't come up, it switches
# back. The master switches its cluster together, once every PC has the
# release built and no request is running: a master and its workers must
# speak the same RPC protocol, phones included (they get the new app from
# the same GitHub release).
#
# Building and switching need root: myrmid-update.timer (daily) runs
# "myrmid update auto"; the services, without root, ask with a request file
# in /run/myrmid that myrmid-update-request.path hands to a root service.

PREFIX = Path(env("PREFIX", "/opt/myrmid"))
UPDATE_DIR = Path(env("UPDATE_DIR", "/var/lib/myrmid-update"))
UPDATE_STATE = UPDATE_DIR / "state.json"
UPDATE_LOG = UPDATE_DIR / "build.log"
UPDATE_CONF = Path(env("CONF", "/etc/myrmid/myrmid.conf"))
UPDATE_REQUEST = f"{RUN_DIR}/update"
UNIT_DIR = Path(env("UNIT_DIR", "/etc/systemd/system"))
UPDATE_HELPER = UNIT_DIR / "myrmid-update-request.path"
# The master as a Docker container (Dockerfile): no updater of its own, a new
# image is the update; the other PCs follow it to its release.
IN_CONTAINER = env("CONTAINER") == "1"
CONTAINER_HINT = ("Der Master läuft im Docker-Container. Neue Version: Installer erneut starten oder "
                  "docker pull ghcr.io/miki84/myrmidlm:latest und den Container neu erstellen. "
                  "Hosts und Worker stellt er danach von selbst auf seine Version um.")
CLUSTER_KEY_FILE = Path(env("CLUSTER_KEY_FILE", "/etc/myrmid/cluster_key"))
DEFAULT_REPO = "https://github.com/Miki84/MyrmidLM.git"
SERVICES = ("myrmid-server", "myrmid-worker", "myrmid-host")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
RELEASE_RE = re.compile(r"^(\d+\.\d+\.\d+|main-[0-9a-f]{7,40})$")
UPDATE_ACTIONS = ("check", "prepare", "activate", "rollback", "auto", "strata-install", "maya-install",
                  "polystrata-install", "ninfer-install", "vllm-install", "gpu-power", "models-scan", "model-delete",
                  "storage-set")
UPDATE_HEALTH_S = 30  # services must stay up this long after a switch
UPDATE_SELF_AFTER_S = 7 * 86400  # a worker whose master never asks switches itself after a week
MIN_BUILD_FREE_GB = 3


class UpdateError(Exception):
    pass


def own_version() -> str:
    """The release this program belongs to (VERSION next to it, or in the checkout)."""
    for p in (BIN_DIR / "VERSION", Path(__file__).resolve().parent.parent / "VERSION"):
        try:
            v = p.read_text().strip()
            if v:
                return v
        except OSError:
            pass
    return "dev"


def vkey(v: Optional[str]) -> tuple:
    return tuple(int(x) for x in v.split(".")) if v and VERSION_RE.match(v) else (-1,)


def is_newer(a: Optional[str], b: Optional[str]) -> bool:
    """a newer than b: by number for releases; a build of main is newer when it differs."""
    if not a:
        return False
    if VERSION_RE.match(a) and b and VERSION_RE.match(b):
        return vkey(a) > vkey(b)
    return a != b


def read_conf() -> dict:
    conf = {"REPO": DEFAULT_REPO, "CHANNEL": "stable", "AUTO": "on", "BACKENDS": "auto",
            "CUDA_BIN": "", "ROCM_TARGETS": "", "LLAMA_CPP_REPO": "", "BUILD": "native", "BUILD_IMAGE": ""}
    try:
        for line in UPDATE_CONF.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k and not k.startswith("#"):
                conf[k.strip()] = v.strip().strip('"')
    except OSError:
        pass
    return conf


def write_conf_value(key: str, value: str) -> None:
    lines = []
    try:
        lines = UPDATE_CONF.read_text().splitlines()
    except OSError:
        pass
    lines = [ln for ln in lines if ln.split("=", 1)[0].strip() != key] + [f"{key}={value}"]
    UPDATE_CONF.parent.mkdir(parents=True, exist_ok=True)
    UPDATE_CONF.write_text("\n".join(lines) + "\n")


def read_update_state() -> dict:
    try:
        st = json.loads(UPDATE_STATE.read_text())
        return st if isinstance(st, dict) else {}
    except (OSError, ValueError):
        return {}


def write_update_state(**kw) -> dict:
    """Merges kw into the state (a build and a request may write at the same time)."""
    import fcntl

    UPDATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(UPDATE_DIR / "state.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        st = read_update_state()
        st.update(kw)
        st["at"] = int(time.time())
        st["auto"] = read_conf()["AUTO"] == "on"
        tmp = UPDATE_STATE.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(st, indent=1))
        os.chmod(tmp, 0o644)  # the services (without root) read it
        tmp.replace(UPDATE_STATE)
    return st


def is_bad(st: dict, v: Optional[str]) -> bool:
    """A release that failed here or was rolled back: never switched to automatically again."""
    return bool(v) and (v == st.get("bad") or v in (st.get("bad_all") or []))


def mark_bad(v: str) -> dict:
    st = read_update_state()
    return write_update_state(bad=v, bad_all=sorted(set(st.get("bad_all") or []) | {v}))


def update_brief() -> dict:
    """What a PC tells its master about updates (in /status)."""
    st = read_update_state()
    out = {k: st.get(k) for k in ("current", "latest", "prepared", "phase", "error", "bad", "bad_all", "auto")}
    out["release"] = own_version()
    out["can_update"] = UPDATE_HELPER.exists() and os.access(RUN_DIR, os.W_OK)
    return out


def current_release() -> str:
    link = PREFIX / "current"
    if link.is_symlink():
        return Path(os.readlink(link)).name
    return own_version()


def _releases() -> list[str]:
    d = PREFIX / "releases"
    return sorted((p.name for p in d.iterdir() if p.is_dir() and RELEASE_RE.match(p.name)),
                  key=lambda v: (vkey(v), v)) if d.is_dir() else []


def _git(*a: str, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(PREFIX / "src"), *a], capture_output=True, text=True, timeout=900)
    if check and r.returncode:
        raise UpdateError(f"git {' '.join(a)}: {(r.stderr or r.stdout).strip()[-300:]}")
    return r.stdout.strip()


def _systemctl(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", *a], capture_output=True, text=True)


def _unit_active(u: str) -> bool:
    return shutil.which("systemctl") is not None and _systemctl("is-active", "--quiet", u).returncode == 0


def _unit_enabled(u: str) -> bool:
    return shutil.which("systemctl") is not None and _systemctl("is-enabled", "--quiet", u).returncode == 0


def _lock(name: str):
    """An exclusive lock (None when another update holds it)."""
    import fcntl

    UPDATE_DIR.mkdir(parents=True, exist_ok=True)
    f = open(UPDATE_DIR / f"{name}.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def update_check() -> dict:
    """Asks the repo for the newest release (tags vX.Y.Z, or main with CHANNEL=main)."""
    conf = read_conf()
    if not (PREFIX / "src" / ".git").is_dir():
        raise UpdateError(f"{PREFIX / 'src'} is not a git checkout: install with install.sh")
    st = read_update_state()
    write_update_state(phase="checking" if st.get("phase") != "building" else "building")
    try:
        _git("remote", "set-url", "origin", conf["REPO"])
        if conf["CHANNEL"] == "main":
            _git("fetch", "--quiet", "--force", "origin", "+main:refs/remotes/origin/main")
            ref = "origin/main"
            latest = "main-" + _git("rev-parse", "--short=8", ref)
        else:
            _git("fetch", "--quiet", "--force", "--tags", "origin")
            tags = [t[1:] for t in _git("tag", "-l", "v*").split() if VERSION_RE.match(t[1:])]
            latest = max(tags, key=vkey, default=None)
            ref = f"v{latest}" if latest else None
    except (UpdateError, OSError, subprocess.TimeoutExpired) as e:
        write_update_state(phase="idle" if st.get("phase") != "building" else "building",
                           error=f"Prüfen fehlgeschlagen: {e}")
        raise UpdateError(str(e)) from e
    rpc = None
    if ref:
        m = re.search(r'^RPC_VERSION = "([^"]+)"', _git("show", f"{ref}:node/myrmid.py", check=False), re.M)
        rpc = m.group(1) if m else None
        try:  # what the newest version changes, for the dashboard (before it is built)
            text = _git("show", f"{ref}:node/CHANGELOG.md", check=False)
            if text.strip():
                (UPDATE_DIR / "changelog-latest.md").write_text(text)
                os.chmod(UPDATE_DIR / "changelog-latest.md", 0o644)
        except (OSError, UpdateError):
            pass
    cur = current_release()
    phase = read_update_state().get("phase")
    return write_update_state(phase="building" if phase == "building" else "idle", latest=latest, latest_rpc=rpc,
                              latest_ref=ref, checked=int(time.time()), current=cur, error="",
                              newer=is_newer(latest, cur), channel=conf["CHANNEL"])


def changelog_sections(text: str) -> list[dict]:
    """The changelog's "## X.Y.Z (date)" sections with their "- " lines."""
    out, cur = [], None
    for line in text.splitlines():
        m = re.match(r"^##\s+(\d+\.\d+\.\d+)\s*(?:\((.*?)\))?\s*$", line)
        if m:
            cur = {"version": m.group(1), "date": m.group(2) or "", "items": []}
            out.append(cur)
        elif cur is not None and line.startswith("- "):
            cur["items"].append(line[2:].strip())
        elif cur is not None and line.startswith("  ") and cur["items"]:
            cur["items"][-1] += " " + line.strip()
    return out


def changelog_report() -> dict:
    """The running version's changes and those of the newest one (from the last check), newest first."""
    own = ""
    for p in (BIN_DIR / "CHANGELOG.md", Path(__file__).resolve().parent / "CHANGELOG.md"):
        try:
            own = p.read_text()
            break
        except OSError:
            continue
    try:
        latest = (UPDATE_DIR / "changelog-latest.md").read_text()
    except OSError:
        latest = ""
    secs = {s["version"]: s for s in changelog_sections(own)}
    for s in changelog_sections(latest):
        secs.setdefault(s["version"], s)
    cur = own_version()
    st = read_update_state()
    ordered = sorted(secs.values(), key=lambda s: vkey(s["version"]), reverse=True)
    return {"current": cur, "latest": st.get("latest"), "sections": ordered[:60],
            "newer": [s["version"] for s in ordered if VERSION_RE.match(cur or "") and vkey(s["version"]) > vkey(cur)]}


def update_prepare(version: Optional[str] = None) -> dict:
    """Builds a release next to the running one (the services keep running)."""
    conf = read_conf()
    st = read_update_state()
    if not version:
        st = update_check()
        if not st.get("newer"):
            return st
        version = st["latest"]
    if not RELEASE_RE.match(version):
        raise UpdateError(f"not a release: {version}")
    dest = PREFIX / "releases" / version
    if dest.is_dir():
        return write_update_state(prepared=version, prepared_at=st.get("prepared_at") or int(time.time()),
                                  phase="idle", error="")
    lock = _lock("build")
    if lock is None:
        return write_update_state()  # another build runs
    try:
        ref = f"v{version}" if VERSION_RE.match(version) else (st.get("latest_ref") or "origin/main")
        if not _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False):
            _git("fetch", "--quiet", "--force", "--tags", "origin")  # a release the master knows, not yet here
            if not _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False):
                raise UpdateError(f"release {version} is not in {read_conf()['REPO']}")
        if version.startswith("main-") and not _git("rev-parse", "--short=8", ref).startswith(version[5:]):
            raise UpdateError(f"{version} is no longer the newest commit on main: check again")
        free_gb = shutil.disk_usage(PREFIX).free / 2**30
        if free_gb < MIN_BUILD_FREE_GB:
            raise UpdateError(f"only {free_gb:.1f} GB free under {PREFIX}; building needs {MIN_BUILD_FREE_GB} GB")
        write_update_state(phase="building", building=version, build_started=int(time.time()), error="")
        log(f"Update: building {version} (log: {UPDATE_LOG})")
        _git("checkout", "--quiet", "--force", "--detach", ref)
        _git("clean", "-fdq")  # leaves the ignored build tree: only what changed is built again
        part = dest.with_name(version + ".part")
        shutil.rmtree(part, ignore_errors=True)
        envp = dict(os.environ)
        if conf["CUDA_BIN"]:
            envp["PATH"] = f"{conf['CUDA_BIN']}:{envp.get('PATH', '')}"
        if conf["LLAMA_CPP_REPO"]:
            envp["LLAMA_CPP_REPO"] = conf["LLAMA_CPP_REPO"]
        cmd = ["nice", "-n", "19"] + (["ionice", "-c3"] if shutil.which("ionice") else [])
        if conf["BUILD"] == "docker":  # in NVIDIA's CUDA container (install.sh: no toolkit on this PC)
            cmd += ["bash", str(PREFIX / "src" / "node" / "docker-build.sh"), "--backends", conf["BACKENDS"],
                    "--install", str(part)]
            if conf["BUILD_IMAGE"]:
                cmd += ["--image", conf["BUILD_IMAGE"]]
        else:
            cmd += ["bash", str(PREFIX / "src" / "node" / "build.sh"), "--backends", conf["BACKENDS"],
                    "--install", str(part)]
        if conf["ROCM_TARGETS"] and conf["BUILD"] != "docker":
            cmd += ["--rocm-targets", conf["ROCM_TARGETS"]]
        with open(UPDATE_LOG, "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=envp, cwd=str(PREFIX / "src")).returncode
        if rc:
            raise UpdateError(f"Bauen von {version} fehlgeschlagen (Log: {UPDATE_LOG})")
        (part / "bin" / "VERSION").write_text(version + "\n")
        part.rename(dest)
        log(f"Update: {version} is built and ready")
        return write_update_state(prepared=version, prepared_at=int(time.time()), phase="idle", building=None,
                                  error="")
    except (UpdateError, OSError, subprocess.SubprocessError) as e:
        write_update_state(phase="failed", building=None, error=str(e))
        raise UpdateError(str(e)) from e
    finally:
        lock.close()


def _switch_link(version: str) -> None:
    link, tmp = PREFIX / "current", PREFIX / ".current.tmp"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(f"releases/{version}", tmp)
    os.replace(tmp, link)  # atomic: a service starting now gets the old or the new release, never none


# Maxwell, Pascal and Volta (compute capability below 7.5): NVIDIA's last driver branch for them is 580. With such
# a card in the PC, apt must not move to a newer branch (590+ would leave it without a driver after the next boot);
# updates inside 580 stay allowed. Written on install and on every update (root), removed when no such card is left.
NVIDIA_PIN = Path("/etc/apt/preferences.d/myrmid-nvidia-580")
NVIDIA_PIN_TEXT = """# MyrmidLM: this PC has an NVIDIA card older than Turing (Maxwell, Pascal, Volta). Their last driver
# branch is 580: newer branches (590 and up) are kept out, updates within 580 still come.
# Remove this file only when no such card is left in the PC.
Package: /^(nvidia|libnvidia|xserver-xorg-video-nvidia|linux-(modules|objects|signatures)-nvidia)-([a-z0-9]+-)*(59[0-9]|[6-9][0-9][0-9])(-.*)?$/
Pin: release *
Pin-Priority: -1
"""


def nvidia_old_cards() -> Optional[list[str]]:
    """The NVIDIA cards older than Turing ([] for none), or None when nvidia-smi can't tell (no driver, mismatch)."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode:
        return None
    old = []
    for line in r.stdout.splitlines():
        name, _, cc = line.rpartition(",")
        try:
            if float(cc.strip()) < 7.5:
                old.append(name.strip())
        except ValueError:
            continue
    return old


def nvidia_driver_pin() -> None:
    """Keeps apt on driver branch 580 while an older card is in the PC (root; apt systems only)."""
    if not Path("/etc/apt/preferences.d").is_dir():
        return
    old = nvidia_old_cards()
    if old is None:
        return  # can't tell right now: leave it as it is
    if old:
        if not NVIDIA_PIN.exists() or NVIDIA_PIN.read_text() != NVIDIA_PIN_TEXT:
            NVIDIA_PIN.write_text(NVIDIA_PIN_TEXT)
            log(f"NVIDIA: driver kept on branch 580 for {', '.join(sorted(set(old)))} ({NVIDIA_PIN})")
    elif NVIDIA_PIN.exists() and "MyrmidLM" in NVIDIA_PIN.read_text():
        NVIDIA_PIN.unlink()
        log("NVIDIA: no card older than Turing left, driver branch no longer kept on 580")


HOST_EXEC_PATHS = "ExecPaths=-/var/cache/myrmid -/var/cache/private/myrmid -/var/lib/myrmid -/var/lib/private/myrmid"


def _install_units(release: Path) -> None:
    """The release's own helper units (update, role switch, sleep) and the
    role-switch script; the services themselves stay as the installer wrote them."""
    src = release / "systemd"
    if not src.is_dir():
        return
    changed = False
    for f in sorted(src.iterdir()):
        if f.suffix not in (".path", ".service", ".timer") or f.stem in SERVICES:
            continue
        dst = UNIT_DIR / f.name
        is_update = f.name.startswith("myrmid-update")
        # full CPU clock: available on workers and hosts (enabled by the installer, or by hand)
        offer = f.stem == "myrmid-cpu-performance" and any((UNIT_DIR / f"myrmid-{r}.service").exists()
                                                          for r in ("host", "worker"))
        if not (is_update or offer or dst.exists()):
            continue  # not set up on this PC (e.g. sleep on a master)
        if not dst.exists() or dst.read_bytes() != f.read_bytes():
            shutil.copyfile(f, dst)
            changed = True
    # The services stay as the installer wrote them, but older installers
    # left out LimitMEMLOCK: without it "-lm mlock" pins nothing ("failed to
    # mlock … Cannot allocate memory"). A drop-in adds it without touching them.
    for u in SERVICES:
        if not (UNIT_DIR / f"{u}.service").exists():
            continue
        try:
            if "LimitMEMLOCK" in (UNIT_DIR / f"{u}.service").read_text():
                continue
            d = UNIT_DIR / f"{u}.service.d"
            conf = d / "memlock.conf"
            want = "[Service]\nLimitMEMLOCK=infinity\n"
            if not conf.exists() or conf.read_text() != want:
                d.mkdir(exist_ok=True)
                conf.write_text(want)
                changed = True
        except OSError as e:
            log(f"Update: memlock drop-in for {u} failed: {e}")
    try:
        nvidia_driver_pin()
    except OSError as e:
        log(f"Update: NVIDIA driver pin failed: {e}")
    # The host builds and starts its image engine (sd-server, ComfyUI's venv) in its cache directory. Newer
    # systemd mounts a DynamicUser service's directories noexec, so starting them fails with "Permission denied"
    # although the build went through. ExecPaths= mounts them executable again.
    host = UNIT_DIR / "myrmid-host.service"
    if host.exists():
        try:
            d = UNIT_DIR / "myrmid-host.service.d"
            conf = d / "exec.conf"
            want = "[Service]\n" + HOST_EXEC_PATHS + "\n"
            if "ExecPaths=" not in host.read_text() and (not conf.exists() or conf.read_text() != want):
                d.mkdir(exist_ok=True)
                conf.write_text(want)
                changed = True
        except OSError as e:
            log(f"Update: exec drop-in for myrmid-host failed: {e}")
    role = src / "myrmid-role.sh"
    dst = Path("/usr/local/sbin/myrmid-role")
    if role.is_file() and dst.exists() and dst.read_bytes() != role.read_bytes():
        shutil.copyfile(role, dst)
        os.chmod(dst, 0o755)
    if changed:
        _systemctl("daemon-reload")


def _restarts(u: str) -> int:
    out = _systemctl("show", "-p", "NRestarts", "--value", u).stdout.strip()
    return int(out) if out.isdigit() else 0


def _healthy(units: list[str], before: dict[str, int]) -> tuple[bool, str]:
    end = time.time() + UPDATE_HEALTH_S
    while time.time() < end:
        for u in units:
            state = _systemctl("is-active", u).stdout.strip()
            if state in ("failed", "inactive") or _restarts(u) > before.get(u, 0):
                return False, f"{u} läuft nicht ({state})"
        time.sleep(2)
    for u in units:
        if _systemctl("is-active", u).stdout.strip() != "active":
            return False, f"{u} ist nicht hochgekommen"
    return True, ""


def update_activate(version: Optional[str] = None, *, rollback: bool = False) -> dict:
    """Switches to a built release and restarts the running services; back to
    the previous one if they don't stay up."""
    st = read_update_state()
    version = version or st.get("prepared")
    if not version or not RELEASE_RE.match(version):
        raise UpdateError("no release built: run myrmid update prepare")
    dest = PREFIX / "releases" / version
    if not dest.is_dir():
        raise UpdateError(f"{version} is not built ({dest} missing)")
    prev = current_release()
    if prev == version and (PREFIX / "current").is_symlink():
        return write_update_state(current=version, phase="idle", prepared=None if st.get("prepared") == version
                                  else st.get("prepared"))
    r = subprocess.run([sys.executable, str(dest / "bin" / "myrmid"), "--version"], capture_output=True, text=True)
    if r.returncode:
        raise UpdateError(f"{version} doesn't start: {r.stderr.strip()[-200:]}")
    lock = _lock("switch")
    if lock is None:
        raise UpdateError("another switch is running")
    try:
        running = [u for u in SERVICES if _unit_active(u)]
        write_update_state(phase="activating", activating=version, error="")
        log(f"Update: {prev} -> {version}; restarting {', '.join(running) or 'nothing'}")
        _switch_link(version)
        # The units as the NEW release wants them: this code is still the old
        # release's, so let the new one install them (falls back to ours).
        r = subprocess.run([sys.executable, str(dest / "bin" / "myrmid"), "update", "install-units"],
                           capture_output=True, text=True)
        if r.returncode:
            _install_units(dest)
        before = {u: _restarts(u) for u in running}
        if running:
            _systemctl("restart", *running)
        ok, why = _healthy(running, before) if running else (True, "")
        if not ok:
            log(f"Update: {version} failed ({why}); back to {prev}")
            if (PREFIX / "releases" / prev).is_dir():
                _switch_link(prev)
                _systemctl("restart", *running)
            mark_bad(version)
            write_update_state(phase="failed", activating=None, current=current_release(),
                               error=f"{version}: {why}. Zurück auf {prev}.")
            raise UpdateError(f"{version}: {why}; back on {prev}")
        keep = {version, prev, read_update_state().get("prepared")}
        for old in _releases():
            if old not in keep:
                shutil.rmtree(PREFIX / "releases" / old, ignore_errors=True)
        log(f"Update: now on {version}")
        st = read_update_state()
        bad_all = [v for v in (st.get("bad_all") or []) if v != version]  # switched to by hand: good again
        return write_update_state(phase="idle", activating=None, current=version, previous=prev, error="",
                                  prepared=None if st.get("prepared") == version else st.get("prepared"),
                                  bad=st.get("bad") if rollback or st.get("bad") != version else None,
                                  bad_all=bad_all, newer=is_newer(st.get("latest"), version))
    finally:
        lock.close()


def update_rollback() -> dict:
    st = read_update_state()
    cur = current_release()
    prev = st.get("previous")
    if not prev or prev == cur or not (PREFIX / "releases" / prev).is_dir():
        older = [v for v in _releases() if v != cur]
        prev = older[-1] if older else None
    if not prev:
        raise UpdateError("no earlier release on this PC")
    mark_bad(cur)  # the timer must not switch straight back
    return update_activate(prev, rollback=True)


def update_auto() -> dict:
    """The daily timer: check, build a new release, and switch where nobody
    else does. A master's server switches its cluster itself (when idle); a
    worker or host with the cluster key waits for its master; one without
    the key can't be asked, so it switches itself (at the timer's hour)."""
    try:
        storage_auto_check()  # Modellablage "automatisch": a drive that came since takes the models
    except Exception as e:  # noqa: BLE001
        log(f"Storage: {e}")
    conf = read_conf()
    st = update_check()
    if st.get("newer") and not is_bad(st, st.get("latest")):
        st = update_prepare(st["latest"])
    prep = st.get("prepared")
    if conf["AUTO"] != "on" or not prep or prep == st.get("current") or is_bad(st, prep):
        return st
    if _unit_enabled("myrmid-server"):
        if not _unit_active("myrmid-server"):
            return update_activate(prep)  # nothing running to coordinate
        return st  # the server switches the cluster when every PC is ready
    has_key = CLUSTER_KEY_FILE.exists() or any(
        p.exists() for p in (Path("/var/lib/private/myrmid/myrmid/cluster_key"), Path("/var/lib/myrmid/myrmid/cluster_key")))
    if not has_key or time.time() - (st.get("prepared_at") or time.time()) > UPDATE_SELF_AFTER_S:
        return update_activate(prep)
    return st


def update_apply_request() -> dict:
    """Runs what a service asked for (myrmid-update-request.service, as root)."""
    p = Path(UPDATE_REQUEST)
    try:
        req = json.loads(p.read_text())
    except (OSError, ValueError):
        req = {}
    finally:
        p.unlink(missing_ok=True)
    action, version = str(req.get("action") or ""), req.get("version")
    if action not in UPDATE_ACTIONS:
        raise UpdateError(f"unknown request: {action or '(none)'}")
    if version is not None and not RELEASE_RE.match(str(version)):
        raise UpdateError(f"not a release: {version}")
    log(f"Update request: {action} {version or ''}".rstrip())
    if action in ("strata-install", "maya-install", "polystrata-install", "ninfer-install", "vllm-install"):
        return strata_install_start(req, EXTS[action.split("-")[0]])
    if action == "gpu-power":
        return gpu_power_apply_request(req)
    if action in ("models-scan", "model-delete", "storage-set"):
        try:
            res = models_scan() if action == "models-scan" else model_delete(str(req.get("id") or "")) \
                if action == "model-delete" else storage_set(req)
            _storage_result(action, True, "", res if action != "models-scan" else {})
            return res
        except Exception as e:  # noqa: BLE001 - the dashboard shows it
            _storage_result(action, False, str(e)[:400], {})
            raise
    if action == "check":
        return update_check()
    if action == "prepare":
        return update_prepare(version)
    if action == "activate":
        return update_activate(version)
    if action == "rollback":
        return update_rollback()
    write_conf_value("AUTO", "on" if req.get("value") else "off")
    return write_update_state()


def strata_install_start(req: dict, x: Optional["Ext"] = None) -> dict:
    """The dashboard's "Strata installieren" / "Maya installieren" (root): myrmid <engine> install as its own unit,
    so the update helper is free again at once; its output goes to <engine>-install.log, which the host shows."""
    import pwd

    x = _cx(x)
    user = str(req.get("user") or "")
    model = str(req.get("model") or x.default_model)
    model = model.upper() if x is STRATA_X else model.lower() if x.kind == "maya" else model
    ctx, kv = int(req.get("context") or 0), str(req.get("kv") or "int8")
    try:
        if pwd.getpwnam(user).pw_uid < 1000:
            raise KeyError(user)
    except KeyError:
        raise UpdateError(f"no such user for {x.label}: {user!r}")
    if model not in x.models or (x.has_kv and kv not in STRATA_KVS) or (ctx and not 4096 <= ctx <= 1048576):
        raise UpdateError(f"{x.label}: unknown model, KV cache or context")
    if strata_conf(x):
        raise UpdateError(f"{x.label} is already set up on this PC")
    x.install_log.parent.mkdir(parents=True, exist_ok=True)
    with open(x.install_log, "a") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {x.label} installieren: {user}, {model}, "
                f"Kontext {ctx or 'Standard'}" + (f", KV {kv}" if x.has_kv else "") + " ===\n")
    os.chmod(x.install_log, 0o644)
    cmd = ["systemd-run", f"--unit={x.install_unit}", "--collect", "--quiet",
           "-p", f"StandardOutput=append:{x.install_log}", "-p", "StandardError=inherit",
           "-p", "TimeoutStartSec=8h", "-E", "PYTHONUNBUFFERED=1",
           str(PREFIX / "current" / "bin" / "myrmid"), x.key, "install", "--user", user, "--model", model] \
        + (["--kv", kv] if x.has_kv else []) + (["--context", str(ctx)] if ctx else [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if r.returncode:
        raise UpdateError(f"systemd-run: {(r.stderr or r.stdout).strip()[:300]}")
    log(f"{x.label}: installing for {user} ({model}); log {x.install_log}")
    return {"ok": True}


def request_update(body: dict) -> dict:
    """A service asks the root helper (the master's dashboard, or a master asking a worker)."""
    action, version = str(body.get("action") or ""), body.get("version")
    if action not in UPDATE_ACTIONS:
        return {"ok": False, "error": f"action must be one of {', '.join(UPDATE_ACTIONS)}"}
    if version is not None and not RELEASE_RE.match(str(version)):
        return {"ok": False, "error": "not a release"}
    if not (UPDATE_HELPER.exists() and os.access(RUN_DIR, os.W_OK)):
        return {"ok": False, "error": "this PC can't update itself yet: install it with install.sh"}
    if Path(UPDATE_REQUEST).exists():
        return {"ok": False, "error": "a request is still running"}
    tmp = Path(f"{UPDATE_REQUEST}.tmp")
    tmp.write_text(json.dumps({"action": action, "version": version, "value": bool(body.get("value")),
                               **{k: body[k] for k in ("user", "model", "context", "kv", "limits", "id", "mode", "mount")
                                  if k in body}}))
    tmp.replace(UPDATE_REQUEST)
    return {"ok": True}


def cmd_update(args) -> None:
    what = args.what
    if what == "status":
        st = read_update_state()
        if args.json:
            print(json.dumps({**st, "running": own_version(), "releases": _releases()}, indent=1))
            return
        conf = read_conf()
        print(f"Running:   {own_version()}  (installed: {current_release()}, releases: {', '.join(_releases()) or '-'})")
        print(f"Newest:    {st.get('latest') or '?'} ({conf['CHANNEL']}, {conf['REPO']})"
              + (f", checked {time.strftime('%Y-%m-%d %H:%M', time.localtime(st['checked']))}" if st.get("checked") else ""))
        if st.get("prepared"):
            print(f"Built:     {st['prepared']} (switches with the cluster)")
        print(f"State:     {st.get('phase') or 'idle'}" + (f" - {st['error']}" if st.get("error") else ""))
        print(f"Automatic: {'on' if conf['AUTO'] == 'on' else 'off'} (myrmid update auto on|off)")
        return
    if os.geteuid() != 0:
        die(f"Updates build into {PREFIX} and restart the services: run it with sudo")
    try:
        if what == "check":
            st = update_check()
            print(f"Newest: {st.get('latest') or 'none'}; running {current_release()}"
                  + ("; an update is available" if st.get("newer") else ""))
        elif what == "prepare":
            st = update_prepare(args.version)
            print(f"Built: {st.get('prepared') or 'nothing new'}")
        elif what == "activate":
            st = update_activate(args.version)
            print(f"Now on {st.get('current')}")
        elif what == "rollback":
            st = update_rollback()
            print(f"Back on {st.get('current')}")
        elif what == "auto":
            if args.version in ("on", "off"):
                write_conf_value("AUTO", args.version)
                write_update_state()
                print(f"Automatic updates {args.version}")
            else:
                st = update_auto()
                print(f"Running {st.get('current')}; newest {st.get('latest') or '?'}; built {st.get('prepared') or '-'}")
        elif what == "apply-request":
            update_apply_request()
        elif what == "install-units":
            _install_units(Path(__file__).resolve().parent.parent)
    except UpdateError as e:
        die(str(e))


UPDATE_MODE_FILE = CONFIG_DIR / "update-mode.json"
UPDATE_MODES = ("together", "rolling", "manual")


class UpdateCoordinator:
    """On the master: brings every PC of the cluster to a new release. How it switches (dashboard):
    together: all PCs at once, when all have it built and no request runs (the old way);
    rolling:  one PC after the other, each when no request runs on it; the others go on answering; the master last;
    manual:   every PC builds it, each switches only when its button in the version table is clicked."""

    IDLE_S = 120  # no request for this long (and as long after the start: the LAN scan must find the PCs first)
    WAIT_SWITCH_S = 240  # for each PC to come back on the new release

    def __init__(self, sup: "Supervisor", router: "Router", hosts: Optional["HostManager"],
                 dash: Optional["Dashboard"], key: str):
        import threading

        self.sup, self.router, self.hosts, self.dash, self.key = sup, router, hosts, dash, key
        self.lock = threading.Lock()
        self.nodes: list[dict] = []
        self.status = ""
        self.busy = False
        self.asked: dict[tuple, float] = {}  # (ctl, action, version) -> when
        self.started = time.time()
        self.mode = self._load_mode()
        self.switching = ""  # rolling/manual: the PC being switched now (name)

    @staticmethod
    def _load_mode() -> str:
        try:
            m = json.loads(UPDATE_MODE_FILE.read_text()).get("mode")
            return m if m in UPDATE_MODES else "together"
        except (OSError, ValueError, AttributeError):
            return "together"

    def _save_mode(self, mode: str) -> None:
        self.mode = mode
        try:
            UPDATE_MODE_FILE.parent.mkdir(parents=True, exist_ok=True)
            UPDATE_MODE_FILE.write_text(json.dumps({"mode": mode}) + "\n")
        except OSError as e:
            log(f"Update: mode not saved ({e})")

    def _node_busy(self, n: dict) -> bool:
        """A request runs on this PC now (a host: on its models; a PC worker in the plan: on the cluster's model)."""
        ip = n["ctl"].rsplit(":", 1)[0]
        r = self.router
        with r.lock:
            if n["kind"] == "host":
                return any(b.inflight and (b.source == n.get("id") or urllib.parse.urlsplit(b.base).hostname == ip)
                           for b in r.backends)
            return n.get("in_plan", False) and any(b.inflight for b in r.backends if b.source == "local")

    # The PCs ----------------------------------------------------------------

    def _get(self, ctl: str, path: str = "/status", timeout: float = 3) -> dict:
        import urllib.request

        req = urllib.request.Request(f"http://{ctl}{path}", headers={"Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def _post(self, ctl: str, body: dict) -> dict:
        import urllib.error
        import urllib.request

        req = urllib.request.Request(f"http://{ctl}/update", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {self.key}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return {"ok": False, "error": "kein Cluster-Key (oder ein anderer) auf diesem PC" if e.code in (401, 404)
                    else f"HTTP {e.code}"}
        except (OSError, ValueError) as e:
            return {"ok": False, "error": f"nicht erreichbar: {e}"}

    def _ctls(self) -> dict[str, dict]:
        """Every PC worker and host the master knows: ctl address -> facts."""
        out: dict[str, dict] = {}
        for m in self.sup.sp.info.get("machines", []):
            if m.get("role") == "worker" and m.get("status_port") and m.get("host"):
                out[f"{m['host']}:{m['status_port']}"] = {"kind": "worker", "in_plan": True}
        if self.dash:
            with self.dash.lock:
                lan = list(self.dash.lan)
            for d in lan:
                if d.get("ctl"):  # PC workers (phones have no status port)
                    out.setdefault(d["ctl"], {"kind": "worker", "in_plan": bool(d.get("in_use"))})
        if self.hosts:
            for h in self.hosts.info()["hosts"]:
                if not h.get("asleep") and h.get("state") != "unreachable":
                    out[h["addr"]] = {"kind": "host", "in_plan": False, "id": h["id"]}
        return out

    def poll(self) -> list[dict]:
        nodes = []
        for ctl, facts in self._ctls().items():
            try:
                st = self._get(ctl)
            except (OSError, ValueError):
                continue
            up = st.get("update") or {}
            nodes.append({"ctl": ctl, "name": st.get("host") or ctl, **facts,
                          "release": up.get("release") or st.get("release") or "?",
                          "prepared": up.get("prepared"), "phase": up.get("phase") or "",
                          "error": up.get("error") or "", "bad": up.get("bad"), "bad_all": up.get("bad_all") or [],
                          "can_update": bool(up.get("can_update")),
                          "keyed": bool(st.get("keyed") or facts["kind"] == "host")})
        with self.lock:
            self.nodes = nodes
        return nodes

    def _phones_in_plan(self) -> bool:
        return any(m.get("role") == "worker" and not m.get("status_port") for m in self.sup.sp.info.get("machines", []))

    def _idle(self) -> bool:
        r = self.router
        with r.lock:
            running = any(b.inflight for b in r.backends)
        quiet_since = max(getattr(r, "last_request", 0), self.started)
        return not running and time.time() - quiet_since > self.IDLE_S and self.sup.state in ("running", "waiting")

    def _ask(self, n: dict, action: str, version: Optional[str], every_s: float = 1800) -> None:
        k = (n["ctl"], action, version)
        if time.time() - self.asked.get(k, 0) < every_s:
            return
        self.asked[k] = time.time()
        res = self._post(n["ctl"], {"action": action, "version": version})
        if not res.get("ok"):
            log(f"Update: {n['name']} can't {action}: {res.get('error')}")

    # Deciding ---------------------------------------------------------------

    def target(self) -> tuple[Optional[str], dict]:
        st = read_update_state()
        mine = own_version()
        prep = st.get("prepared")
        ok = prep and is_newer(prep, mine) and not is_bad(st, prep) and (PREFIX / "releases" / prep).is_dir()
        return (prep if ok else None), st

    def tick(self, force: bool = False) -> None:
        if self.busy:
            return
        target, st = self.target()
        mine = own_version()
        nodes = self.poll()
        if not st and not IN_CONTAINER:
            self.status = "Updates sind auf diesem PC nicht eingerichtet (mit install.sh installieren)."
            return
        if not target:
            # PCs behind the master (were off, or failed before): bring them up to its release
            for n in nodes:
                if n["release"] == mine or not n["can_update"] or not n["keyed"] or mine in n["bad_all"]:
                    continue  # (a release that failed on a PC is not pushed onto it again)
                if n["prepared"] == mine and self.mode == "manual":
                    continue  # built; switched only when its button is clicked
                if n["prepared"] == mine and self.mode == "rolling" and self._node_busy(n):
                    continue  # its turn when it is quiet
                if n["prepared"] == mine and (self._idle() or not n["in_plan"] or self.mode == "rolling"):
                    self._ask(n, "activate", mine, every_s=600)
                elif n["prepared"] != mine and n["phase"] != "building" and VERSION_RE.match(mine):
                    self._ask(n, "prepare", mine)
            self.status = CONTAINER_HINT if IN_CONTAINER and not st else ""
            return
        for n in nodes:  # let every PC build the release now, not at its own timer
            if n["release"] != target and n["prepared"] != target and n["phase"] != "building" \
                    and n["can_update"] and n["keyed"]:
                self._ask(n, "prepare", target)
        waiting = [n["name"] for n in nodes if n["release"] != target and n["prepared"] != target and n["keyed"]]
        rpc_change = st.get("latest") == target and st.get("latest_rpc") not in (None, RPC_VERSION)
        if not force and self.mode == "manual":
            ready = [n["name"] for n in nodes if n["release"] != target and n["prepared"] == target]
            self.status = (f"{target} ist gebaut{' auf ' + ', '.join(ready) if ready else ''}. Einzeln umstellen: "
                           "in der Tabelle beim jeweiligen PC auf Umstellen klicken (den Master zuletzt).")
            if waiting:
                self.status += f" Noch nicht gebaut: {', '.join(waiting)}."
            return
        if self.mode == "rolling":  # also on "Jetzt umstellen": then it starts at once, without auto
            if not force and not st.get("auto"):
                self.status = f"{target} ist gebaut. Automatisch umstellen ist aus: im Dashboard auf Jetzt umstellen klicken."
                return
            if rpc_change and self._phones_in_plan():
                self.status = (f"{target} bringt ein neues RPC-Protokoll ({st.get('latest_rpc')}): die Handys im Plan "
                               "brauchen erst die neue App. Danach hier auf Jetzt umstellen klicken.")
                return
            self._roll(target, nodes)
            return
        if not force:
            if not st.get("auto"):
                self.status = f"{target} ist gebaut. Automatisch umstellen ist aus: im Dashboard auf Jetzt umstellen klicken."
                return
            if waiting:
                self.status = f"{target}: warte, bis es auf {', '.join(waiting)} gebaut ist."
                return
            if rpc_change and self._phones_in_plan():
                self.status = (f"{target} bringt ein neues RPC-Protokoll ({st.get('latest_rpc')}): die Handys im Plan "
                               "brauchen erst die neue App. Danach hier auf Jetzt umstellen klicken.")
                return
            if not self._idle():
                self.status = f"{target}: wird umgestellt, sobald {self.IDLE_S // 60} Minuten lang keine Anfrage läuft."
                return
        import threading

        self.busy = True
        threading.Thread(target=self.switch, args=(target, nodes), daemon=True).start()

    def switch(self, target: str, nodes: list[dict], action: str = "activate") -> None:
        try:
            what = "Zurück auf die vorige Version" if action == "rollback" else f"Umstellen auf {target}"
            self.status = f"{what}: die PCs werden neu gestartet ..."
            self.sup.event(f"update: {action} {target}", f"{what} (alle PCs zusammen).")
            todo = [n for n in nodes if n["keyed"] and n["can_update"]
                    and (action == "rollback" or (n["release"] != target and n["prepared"] == target))]
            for n in todo:
                res = self._post(n["ctl"], {"action": action, "version": None if action == "rollback" else target})
                if not res.get("ok"):
                    log(f"Update: {n['name']}: {res.get('error')}")
            end = time.time() + self.WAIT_SWITCH_S
            left = {n["ctl"]: n for n in todo}
            while left and time.time() < end:
                time.sleep(5)
                for ctl, n in list(left.items()):
                    try:
                        st = self._get(ctl, timeout=2)
                    except (OSError, ValueError):
                        continue  # restarting
                    up = st.get("update") or {}
                    rel = up.get("release")
                    if (action == "rollback" and rel and rel != n["release"]) or rel == target \
                            or up.get("phase") == "failed":
                        if up.get("phase") == "failed":
                            log(f"Update: {n['name']} failed ({up.get('error')}); it stays on its release")
                        left.pop(ctl)
            for n in left.values():
                log(f"Update: {n['name']} didn't report back; it is switched when it answers again")
            res = request_update({"action": action, "version": None if action == "rollback" else target})
            if not res.get("ok"):
                self.status = f"Der Master kann sich nicht umstellen: {res.get('error')}"
            else:
                self.status = f"{what}: jetzt der Master (der Server startet neu) ..."
        finally:
            self.busy = False

    def _roll(self, target: str, nodes: list[dict]) -> None:
        """Rolling: the next PC that has the release built and runs no request; when all are on it, the master."""
        import threading

        todo = [n for n in nodes if n["keyed"] and n["can_update"] and n["release"] != target
                and target not in n["bad_all"]]
        ready = [n for n in todo if n["prepared"] == target]
        building = [n["name"] for n in todo if n["prepared"] != target]
        quiet = [n for n in ready if not self._node_busy(n)]
        quiet.sort(key=lambda n: (n["kind"] != "host", n["name"]))  # hosts first, then PC workers
        if quiet:
            self.busy = True
            threading.Thread(target=self.switch_one, args=(target, quiet[0]), daemon=True).start()
            return
        if ready:
            self.status = (f"{target}: nacheinander, wartet auf einen ruhigen Moment bei "
                           f"{', '.join(n['name'] for n in ready)}.")
            return
        if building:
            self.status = f"{target}: nacheinander; noch nicht gebaut auf {', '.join(building)}."
            return
        if not self._idle():  # every PC is on it: now the master (its server restarts: the router pauses briefly)
            self.status = f"{target}: alle PCs umgestellt; der Master folgt, sobald {self.IDLE_S // 60} Minuten lang keine Anfrage läuft."
            return
        self.busy = True
        threading.Thread(target=self.switch_one, args=(target, None), daemon=True).start()

    def switch_one(self, target: str, n: Optional[dict]) -> None:
        """One PC onto the release (n None: the master itself)."""
        try:
            if n is None:
                self.switching = "Master"
                self.sup.event(f"update: master {target}", f"Der Master wird auf {target} umgestellt.")
                res = request_update({"action": "activate", "version": target})
                self.status = (f"{target}: jetzt der Master (der Server startet neu) ..." if res.get("ok")
                               else f"Der Master kann sich nicht umstellen: {res.get('error')}")
                return
            self.switching = n["name"]
            self.status = f"{target}: {n['name']} wird umgestellt (die anderen antworten weiter) ..."
            self.sup.event(f"update: {n['name']} {target}", f"{n['name']} wird auf {target} umgestellt.")
            res = self._post(n["ctl"], {"action": "activate", "version": target})
            if not res.get("ok"):
                self.status = f"{n['name']}: {res.get('error')}"
                return
            end = time.time() + self.WAIT_SWITCH_S
            while time.time() < end:
                time.sleep(5)
                try:
                    up = (self._get(n["ctl"], timeout=2).get("update") or {})
                except (OSError, ValueError):
                    continue  # restarting
                if up.get("release") == target:
                    self.status = f"{n['name']} läuft jetzt mit {target}."
                    return
                if up.get("phase") == "failed":
                    self.status = f"{n['name']}: Umstellen fehlgeschlagen ({up.get('error')}); bleibt auf seiner Version."
                    return
            self.status = f"{n['name']} hat sich nach dem Umstellen noch nicht zurückgemeldet."
        finally:
            self.switching = ""
            self.busy = False

    # Dashboard --------------------------------------------------------------

    def info(self) -> dict:
        target, st = self.target()
        with self.lock:
            nodes = list(self.nodes)
        return {"release": own_version(), "rpc": RPC_VERSION, "installed": bool(st), "target": target,
                "container": IN_CONTAINER,
                "latest": st.get("latest"), "latest_rpc": st.get("latest_rpc"), "prepared": st.get("prepared"),
                "phase": st.get("phase") or "", "error": st.get("error") or "", "auto": bool(st.get("auto")),
                "checked": st.get("checked"), "channel": st.get("channel") or "stable",
                "previous": st.get("previous"), "status": self.status, "busy": self.busy,
                "mode": self.mode, "switching": self.switching,
                "phones_in_plan": self._phones_in_plan(), "nodes": nodes,
                "can_update": UPDATE_HELPER.exists() and os.access(RUN_DIR, os.W_OK)}

    def api(self, body: dict) -> dict:
        action = str(body.get("action") or "")
        if action == "check":  # check and build: here and on every PC
            res = request_update({"action": "prepare"})
            for n in self.nodes:
                if n["keyed"] and n["can_update"] and n["phase"] != "building":
                    self._ask(n, "prepare", None, every_s=0)
        elif action == "now":
            target, _ = self.target()
            if not target:
                return {"ok": False, "error": "keine neue Version gebaut", **self.info()}
            self.tick(force=True)
            res = {"ok": True}
        elif action == "rollback":
            if self.busy:
                return {"ok": False, "error": "ein Umstellen läuft gerade", **self.info()}
            import threading

            self.busy = True
            threading.Thread(target=self.switch, args=(own_version(), self.poll(), "rollback"), daemon=True).start()
            res = {"ok": True}
        elif action == "auto":
            res = request_update({"action": "auto", "value": bool(body.get("value"))})
        elif action == "mode":
            mode = str(body.get("value") or "")
            if mode not in UPDATE_MODES:
                return {"ok": False, "error": "unbekannte Art", **self.info()}
            self._save_mode(mode)
            self.status = ""
            res = {"ok": True}
        elif action == "node":  # one PC (or the master) onto the release, now
            target, _ = self.target()
            ctl = str(body.get("ctl") or "")
            if self.busy:
                return {"ok": False, "error": "ein Umstellen läuft gerade", **self.info()}
            if ctl == "master":
                # the master serves the PCs behind it: any release they have is fine for it, but warn on order
                if not target:
                    return {"ok": False, "error": "für den Master ist keine neue Version gebaut", **self.info()}
                n = None
            else:
                n = next((x for x in self.poll() if x["ctl"] == ctl), None)
                if not n:
                    return {"ok": False, "error": "diesen PC sieht der Master gerade nicht", **self.info()}
                want = target or own_version()
                if n["prepared"] != want or n["release"] == want:
                    return {"ok": False, "error": f"{n['name']}: {want} ist dort nicht gebaut (oder läuft schon)",
                            **self.info()}
                target = want
            import threading

            self.busy = True
            threading.Thread(target=self.switch_one, args=(target, n), daemon=True).start()
            res = {"ok": True}
        else:
            res = {"ok": False, "error": "unknown action"}
        return {**res, **self.info()}

    def loop(self) -> None:
        time.sleep(20)  # let the dashboard see the workers first
        while not self.sup.stopping:
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 - updates must never stop the server
                log(f"Update: {type(e).__name__}: {e}")
            time.sleep(30)

    def start(self) -> None:
        import threading

        threading.Thread(target=self.loop, daemon=True).start()


# ── Hosts ────────────────────────────────────────────────────────────────────
#
# A host is a PC that loads a whole model on its own devices and answers for
# a master's router: three PCs with one A4000 each serve three models, or
# the same model three times with the requests spread over them. The master
# decides which host loads what (dashboard or --assign); the host downloads
# the model itself, plans it on its own GPUs and RAM, and starts llama-server
# with the cluster key (the master's API key). Its control API needs the
# same key: whoever has it can make the host download and run models.

HOST_CTL_PORT = 50070
HOST_API_PORT = 8081
HOST_STATE = CONFIG_DIR / "host.json"
HOST_LAYOUT = CONFIG_DIR / "host-layout.json"
HOST_INTERNAL_PORT = 18081  # the llama-servers listen on 127.0.0.1 from here up; the API port forwards to them
HOST_LAYOUTS = ("split", "per_gpu", "groups")
HOST_EMBED = CONFIG_DIR / "host-embed.json"  # the host's embedding model and its device
EMBED_PORT = HOST_INTERNAL_PORT + 90  # its llama-server on 127.0.0.1; the API port forwards /embed/... to it
EMBED_MODELS = {"bge-m3": "gpustack/bge-m3-GGUF:Q8_0"}  # short names in the dashboard -> Hugging Face
EMBED_CPU_THREADS = 4  # on the CPU: leave the rest to the big model (MoE experts in RAM)
HOST_IMAGE = CONFIG_DIR / "host-image.json"  # the host's image engine, model and device
IMAGE_PORT = HOST_INTERNAL_PORT + 91  # sd-server on 127.0.0.1; the API port forwards /image/... to it
COMFY_PORT = HOST_INTERNAL_PORT + 92  # ComfyUI on 127.0.0.1; the API port forwards /comfy/... to it
IMAGE_CPU_THREADS = 8
SDCPP_DIR = CACHE_DIR / "sdcpp"  # sd.cpp source and build (build-sdcpp.sh)
COMFY_DIR = CACHE_DIR / "comfyui"  # ComfyUI source and venv (build-comfyui.sh)
IMAGE_ENGINES = {"sdcpp": "stable-diffusion.cpp", "comfyui": "ComfyUI"}
HOST_SPEECH = CONFIG_DIR / "host-speech.json"  # the host's speech recognition (Whisper) model and its device
SPEECH_PORT = HOST_INTERNAL_PORT + 93  # whisper-server on 127.0.0.1; the API port forwards /speech/... to it
WHISPER_DIR = CACHE_DIR / "whispercpp"  # whisper.cpp source and build (build-whispercpp.sh)
SPEECH_CPU_THREADS = 4
_WHISPER_HF = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"
# Whisper models (ggml files of whisper.cpp): label, file size, VRAM it takes on a GPU, hint for the dashboard
WHISPER_MODELS = {
    "tiny": {"label": "tiny", "file": "ggml-tiny.bin", "size_mb": 75, "vram_mb": 500,
             "hint": "sehr schnell, ungenau; nur zum Testen"},
    "base": {"label": "base", "file": "ggml-base.bin", "size_mb": 142, "vram_mb": 600,
             "hint": "schnell, für klare Sprache brauchbar, läuft gut auf der CPU"},
    "small": {"label": "small", "file": "ggml-small.bin", "size_mb": 466, "vram_mb": 1100,
              "hint": "gut für Deutsch auf der CPU, auf einer GPU fast sofort"},
    "medium": {"label": "medium", "file": "ggml-medium.bin", "size_mb": 1500, "vram_mb": 2400,
               "hint": "genauer als small, auf der CPU langsam"},
    "large-v3-turbo-q5_0": {"label": "large-v3-turbo (q5, empfohlen)", "file": "ggml-large-v3-turbo-q5_0.bin",
                            "size_mb": 547, "vram_mb": 1300,
                            "hint": "fast so genau wie large-v3, viel schneller; die beste Wahl für eine GPU"},
    "large-v3-turbo-q8_0": {"label": "large-v3-turbo (q8)", "file": "ggml-large-v3-turbo-q8_0.bin",
                            "size_mb": 834, "vram_mb": 1600, "hint": "wie q5, minimal genauer"},
    "large-v3-turbo": {"label": "large-v3-turbo", "file": "ggml-large-v3-turbo.bin", "size_mb": 1600,
                       "vram_mb": 2200, "hint": "ungepackt, braucht mehr Speicher als q5/q8 ohne hörbaren Gewinn"},
    "large-v3-q5_0": {"label": "large-v3 (q5)", "file": "ggml-large-v3-q5_0.bin", "size_mb": 1080, "vram_mb": 2300,
                      "hint": "das genaueste Modell, langsamer als turbo; nur mit GPU sinnvoll"},
    "large-v3": {"label": "large-v3", "file": "ggml-large-v3.bin", "size_mb": 3100, "vram_mb": 4300,
                 "hint": "das genaueste Modell ungepackt; nur mit GPU sinnvoll"},
    "custom": {"label": "Eigenes Modell (URL)", "file": "", "size_mb": 0, "vram_mb": 2500,
               "hint": "Eine ggml-Datei für whisper.cpp von Hugging Face (…/resolve/main/…bin), z. B. ein auf Deutsch "
                       "feinabgestimmtes Modell"},
}
SPEECH_LANGUAGES = {"auto": "Sprache erkennen", "de": "Deutsch", "en": "Englisch"}
# GPUs a side model shares with the big model: MB the planner leaves free on them for it (llama.cpp only).
# The side service sets it; while its process holds the memory already, it is 0 (the probe sees it as used).
SHARED_GPU_MB: dict = {}
_HF = "https://huggingface.co/"
# Image models: one entry, two engines. "sdcpp" lists the files sd-server
# loads (role -> URL; GGUF where it saves VRAM), "comfy" the files ComfyUI
# loads (its model folder -> URL) and how the built-in workflow uses them.
IMAGE_MODELS = {
    "sd15": {
        "vram_mb": 3000, "label": "SD 1.5", "size": "512x512", "hint": "klein und alt, läuft auch auf der CPU (2 GB)",
        "sdcpp": {"files": {"model": _HF + "stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/"
                                       "v1-5-pruned-emaonly-fp16.safetensors"},
                  "steps": 20, "cfg": 7.0, "args": []},
        "comfy": {"files": {"checkpoints": _HF + "stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/"
                                               "v1-5-pruned-emaonly-fp16.safetensors"},
                  "kind": "checkpoint", "latent": "EmptyLatentImage", "steps": 20, "cfg": 7.0,
                  "sampler": "euler", "scheduler": "normal"}},
    "sd-turbo": {
        "vram_mb": 3500, "label": "SD Turbo", "size": "512x512", "hint": "sehr schnell, einfache Qualität (3 GB); Lizenz prüfen",
        "sdcpp": {"files": {"model": _HF + "stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors"},
                  "steps": 4, "cfg": 1.0, "args": []},
        "comfy": {"files": {"checkpoints": _HF + "stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors"},
                  "kind": "checkpoint", "latent": "EmptyLatentImage", "steps": 4, "cfg": 1.0,
                  "sampler": "euler_ancestral", "scheduler": "normal"}},
    "sdxl-turbo": {
        "vram_mb": 8000, "label": "SDXL Turbo", "size": "512x512", "hint": "schnell, besser als SD Turbo (7 GB); Lizenz prüfen",
        "sdcpp": {"files": {"model": _HF + "stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors"},
                  "steps": 4, "cfg": 1.0, "args": []},
        "comfy": {"files": {"checkpoints": _HF + "stabilityai/sdxl-turbo/resolve/main/"
                                               "sd_xl_turbo_1.0_fp16.safetensors"},
                  "kind": "checkpoint", "latent": "EmptyLatentImage", "steps": 4, "cfg": 1.0,
                  "sampler": "euler_ancestral", "scheduler": "normal"}},
    "z-image-turbo": {
        "vram_mb": 9500, "label": "Z-Image Turbo", "size": "1024x1024",
        "hint": "aktuell, sehr gut, auch Text im Bild; GPU ab 8 GB (sd.cpp 8 GB, ComfyUI 21 GB Download); Apache 2.0",
        "sdcpp": {"files": {"diffusion": _HF + "jayn7/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q4_K_M.gguf",
                            "vae": _HF + "Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
                            "llm": _HF + "unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/"
                                         "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"},
                  "steps": 8, "cfg": 1.0, "args": ["--diffusion-fa"]},
        "comfy": {"files": {"diffusion_models": _HF + "Comfy-Org/z_image_turbo/resolve/main/split_files/"
                                                    "diffusion_models/z_image_turbo_bf16.safetensors",
                            "text_encoders": _HF + "Comfy-Org/z_image_turbo/resolve/main/split_files/"
                                                 "text_encoders/qwen_3_4b.safetensors",
                            "vae": _HF + "Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors"},
                  "kind": "unet", "clip_type": "lumina2", "weight_dtype": "fp8_e4m3fn", "shift": 3.0,
                  "steps": 9, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple"}},
    "flux-schnell": {
        "vram_mb": 11000, "label": "FLUX.1 schnell", "size": "1024x1024",
        "hint": "sehr gut, 4 Schritte; GPU ab 12 GB (8 GB langsamer), 11 bis 17 GB Download; Apache 2.0",
        "sdcpp": {"files": {"diffusion": _HF + "second-state/FLUX.1-schnell-GGUF/resolve/main/flux1-schnell-Q4_0.gguf",
                            "vae": _HF + "second-state/FLUX.1-schnell-GGUF/resolve/main/ae.safetensors",
                            "clip_l": _HF + "second-state/FLUX.1-schnell-GGUF/resolve/main/clip_l.safetensors",
                            "t5xxl": _HF + "second-state/FLUX.1-schnell-GGUF/resolve/main/t5xxl-Q8_0.gguf"},
                  "steps": 4, "cfg": 1.0, "args": ["--diffusion-fa", "--clip-on-cpu", "--sampling-method", "euler"]},
        "comfy": {"files": {"checkpoints": _HF + "Comfy-Org/flux1-schnell/resolve/main/flux1-schnell-fp8.safetensors"},
                  "kind": "checkpoint", "latent": "EmptySD3LatentImage", "steps": 4, "cfg": 1.0,
                  "sampler": "euler", "scheduler": "simple"}},
    "qwen-image": {
        "vram_mb": 22000, "label": "Qwen-Image", "size": "1024x1024",
        "hint": "beste Qualität und Schrift, 20 Schritte; GPU ab 24 GB (kleiner mit Auslagerung, langsam), "
                "18 bis 30 GB Download; Apache 2.0",
        "sdcpp": {"files": {"diffusion": _HF + "QuantStack/Qwen-Image-GGUF/resolve/main/Qwen_Image-Q4_K_M.gguf",
                            "vae": _HF + "Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/"
                                         "qwen_image_vae.safetensors",
                            "llm": _HF + "second-state/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/"
                                         "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"},
                  "steps": 20, "cfg": 2.5,
                  "args": ["--diffusion-fa", "--offload-to-cpu", "--flow-shift", "3", "--sampling-method", "euler"]},
        "comfy": {"files": {"diffusion_models": _HF + "Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/"
                                                    "diffusion_models/qwen_image_fp8_e4m3fn.safetensors",
                            "text_encoders": _HF + "Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/"
                                                 "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
                            "vae": _HF + "Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/"
                                       "qwen_image_vae.safetensors"},
                  "kind": "unet", "clip_type": "qwen_image", "weight_dtype": "default", "shift": 3.1,
                  "steps": 20, "cfg": 2.5, "sampler": "euler", "scheduler": "simple"}},
}
SDCPP_FLAGS = {"model": "-m", "diffusion": "--diffusion-model", "vae": "--vae", "llm": "--llm",
               "clip_l": "--clip_l", "t5xxl": "--t5xxl"}


PAIRED_KEY = CONFIG_DIR / "cluster_key"  # the key a master gave this PC (pairing)
PAIR_WINDOW_S = 3600  # without --pair-from, the first hour after the start


def read_cluster_key(key: Optional[str], key_file: Optional[str]) -> str:
    """--key, --key-file, the systemd credential cluster_key, or the key a
    master gave this PC when it took it into its cluster."""
    if key:
        return key.strip()
    paths = [Path(key_file).expanduser()] if key_file else []
    if os.environ.get("CREDENTIALS_DIRECTORY"):
        paths.append(Path(os.environ["CREDENTIALS_DIRECTORY"]) / "cluster_key")
    paths.append(PAIRED_KEY)
    for p in paths:
        try:
            k = p.read_text().strip()
            if k:
                return k
        except OSError:
            continue
    return ""


class Pairing:
    """A worker or host installed without the cluster key: the first master
    that sees it gives it its key (myrmid serve does that on its own), from
    then on the PC is that master's. Who may: the master's addresses the
    installer found (--pair-from), or anyone in the first hour after the
    start (restart the service to open that hour again)."""

    def __init__(self, key: str, allow: Optional[str], on_paired=None):
        import threading

        self.key = key
        self.allow = [a.strip() for a in (allow or "").split(",") if a.strip()]
        self.started = time.time()
        self.on_paired = on_paired
        self.lock = threading.Lock()

    @property
    def waiting(self) -> bool:
        return not self.key and (bool(self.allow) or time.time() - self.started < PAIR_WINDOW_S)

    def pair(self, body: dict) -> dict:
        who = str(body.get("_client") or "")
        with self.lock:
            if self.key:
                return {"ok": False, "error": "already in a cluster"}
            if self.allow and who not in self.allow:
                log(f"Pairing: refused {who} (only {', '.join(self.allow)})")
                return {"ok": False, "error": "only the master given at the installation may take this PC"}
            if not self.allow and time.time() - self.started > PAIR_WINDOW_S:
                return {"ok": False, "error": "the hour for taking this PC is over: restart its service"}
            key = str(body.get("key") or "").strip()
            if len(key) < 16:
                return {"ok": False, "error": "no key"}
            try:
                CONFIG_DIR.mkdir(parents=True, exist_ok=True)
                tmp = PAIRED_KEY.with_suffix(".tmp")
                tmp.write_text(key + "\n")
                os.chmod(tmp, 0o600)
                tmp.replace(PAIRED_KEY)
            except OSError as e:
                return {"ok": False, "error": f"could not save the key: {e}"}
            self.key = key
        log(f"Pairing: now in the cluster of {body.get('master') or who} ({who})")
        if self.on_paired:
            self.on_paired(key)
        return {"ok": True}

    def status(self) -> dict:
        return {"paired": bool(self.key), "pairing": self.waiting}


class Pairer:
    """On the master: takes new workers and hosts (installed without the key)
    into the cluster by giving them its key."""

    def __init__(self, key: str, sup: Optional["Supervisor"] = None):
        self.key, self.sup = key, sup
        self.tried: dict[str, float] = {}

    def once(self) -> None:
        import urllib.request

        for p in scan(3.0):
            if p.txt.get("pair") != "1" or p.kind not in ("worker", "host"):
                continue
            port = p.port if p.kind == "host" else int(p.txt.get("stat") or 0)
            if not port:
                continue
            ctl = f"{p.host}:{port}"
            if time.time() - self.tried.get(ctl, 0) < 60:
                continue
            self.tried[ctl] = time.time()
            body = json.dumps({"key": self.key, "master": socket.gethostname()}).encode()
            req = urllib.request.Request(f"http://{ctl}/pair", data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    res = json.loads(r.read())
            except (OSError, ValueError) as e:
                log(f"Pairing: {p.name} ({ctl}) doesn't answer: {e}")
                continue
            name = p.txt.get("host") or p.name
            if res.get("ok"):
                log(f"Pairing: {name} ({p.kind}) is now in this cluster")
                if self.sup:
                    self.sup.event(f"paired {name}", f"{name} aufgenommen ({'Host' if p.kind == 'host' else 'Worker'}):"
                                   " der Master kann ihn jetzt umschalten und aktualisieren.")
            elif "already" not in str(res.get("error")):
                log(f"Pairing: {name} ({ctl}): {res.get('error')}")

    def loop(self) -> None:
        while True:
            try:
                self.once()
            except Exception as e:  # noqa: BLE001 - never stops the server
                log(f"Pairing: {type(e).__name__}: {e}")
            time.sleep(20)

    def start(self) -> None:
        import threading

        threading.Thread(target=self.loop, daemon=True).start()


def host_id(port: int) -> str:
    return machine_id() if port == HOST_CTL_PORT else f"{machine_id()}-{port}"


# Strata (github.com/Niko1221/Strata) as a host's engine instead of llama-server ----------------------------------
# Strata speaks llama-server's API (/health, /props, /v1/models, /v1/chat/completions, Bearer key), so it takes
# llama-server's place on 127.0.0.1:<api_port> with the host's key: router, image check and monitor stay the same.
# The host runs without root and Strata as the user who installed it: "sudo myrmid strata setup" writes
# myrmid-strata.service for that user; the host asks for start, stop and update through a file that
# myrmid-strata-request.service (root) carries out, as for updates and sleep.
STRATA_KEY_RE = re.compile(r"^[A-Za-z0-9._~+/=-]{8,200}$")
STRATA_GPU_RE = re.compile(r"^\d{1,2}(,\d{1,2}){0,15}$")  # nvidia-smi numbers: "1" or "0,2"


@dataclass(frozen=True)
class Ext:
    """An engine of its own beside llama.cpp, from a clone in a user's home that serves llama-server's API on a port:
    Strata (Qwen3.8-Flash-Next) and Project Maya (GLM-5.3-Flash, DeepSeek-V4.1-Flash, ...), which grew out of
    Strata and works the same way (setup.sh, <key>-*.json configurations, serve/server.py). One service per engine,
    started and stopped by root on the host's request."""

    key: str  # strata, maya: the assignment's engine, the file names
    label: str
    repo: str
    subdir: str  # where server.py, .venv and the configurations are, if not in the clone itself
    models: tuple  # what the dashboard's install offers (setup.sh --model)
    default_model: str
    has_kv: bool  # its setup takes --kv (Strata); Maya's configurations bring their own
    parallel_cli: bool  # its server.py takes --parallel; else it goes into a copy of the configuration
    kind: str = ""  # whose setup.sh and server it has: "strata" (Strata, PolyStrata) or "maya"
    cfg_key: str = ""  # its configurations' names: <cfg_key>-*.json (PolyStrata keeps Strata's strata-*.json)
    size: str = ""  # what the model download takes, for the messages
    dir_names: tuple = ()  # the clone's folder names under /home/<user>/ (setup without --dir)

    @property
    def env_prefix(self) -> str:
        return self.key.upper()

    @property
    def server_engine(self) -> str:  # serve/server.py --engine ...
        return self.kind or self.key

    @property
    def api_key_env(self) -> str:  # the variable its server.py takes the key from
        return f"{(self.kind or self.key).upper()}_API_KEY"

    @property
    def conf(self) -> Path:  # folder, user, python (no secrets)
        return Path(env(f"{self.env_prefix}_CONF", f"/etc/myrmid/{self.key}.json"))

    @property
    def req(self) -> Path:  # the host's request (with the key: 0600)
        return Path(f"{RUN_DIR}/{self.key}-request.json")

    @property
    def info(self) -> Path:  # root's answer: configurations, last result
        return Path(f"{RUN_DIR}/{self.key}-info.json")

    @property
    def env(self) -> Path:  # root only: what the service starts with
        return Path(f"{RUN_DIR}/{self.key}.env")

    @property
    def unit(self) -> str:
        return f"myrmid-{self.key}.service"

    @property
    def log(self) -> Path:
        return Path(f"/var/log/myrmid/{self.key}.log")

    @property
    def update_log(self) -> Path:
        return Path(f"/var/log/myrmid/{self.key}-update.log")

    @property
    def install_unit(self) -> str:
        return f"myrmid-{self.key}-install"

    @property
    def install_log(self) -> Path:
        return Path(f"/var/log/myrmid/{self.key}-install.log")

    @property
    def cfg_prefix(self) -> str:
        return f"{self.cfg_key or self.key}-"

    @property
    def cfg_re(self):
        return re.compile(rf"^{self.cfg_key or self.key}-[A-Za-z0-9_.-]+\.json$")

    @property
    def exec_line(self) -> str:
        # The server takes the cards as --gpu (nvidia-smi numbers, several = a layer split); without <P>_GPU the
        # configuration's own "gpu" counts. Strata: the clone itself or its terminal/ folder (0.2.16): both work.
        p = self.env_prefix
        if self.kind == "ninfer":  # its V100 launcher, with the measured defaults; the model comes from the env file
            return "ExecStart=/bin/sh -c 'exec \"$$PWD\"/scripts/run-v100.sh \"$${NINFER_MODEL_KEY}\"'"
        if self.kind == "vllm":  # model, port and the arguments come from the env file (VLLM_ARGS: split on purpose)
            return ("ExecStart=/bin/sh -c 'exec \"$$PWD\"/.venv/bin/vllm serve \"$${VLLM_MODEL}\" --host 127.0.0.1 "
                    "--port \"$${VLLM_PORT}\" $${VLLM_ARGS}'")
        cd = f"[ -f {self.subdir}/serve/server.py ] && cd {self.subdir}; " if self.subdir else ""
        par = f" $${{{p}_PARALLEL:+--parallel \"$${p}_PARALLEL\"}}" if self.parallel_cli else ""
        # the venv's python by its full path: Strata and PolyStrata run the same server.py --engine strata, and the
        # path tells which one a process is (strata_pid)
        return (f"ExecStart=/bin/sh -c '{cd}exec \"$$PWD\"/.venv/bin/python serve/server.py --engine {self.server_engine} "
                f"--config \"$${p}_CONFIG\" --port \"$${p}_PORT\" --host 127.0.0.1 $${{{p}_GPU:+--gpu \"$${p}_GPU\"}}{par}'")

    @property
    def request_path_text(self) -> str:
        return f"""[Unit]
Description=MyrmidLM: {self.label} requests from the host service (start, stop, update)
# The host runs without root; it asks by creating this file, and
# myrmid-{self.key}-request.service (root) starts or stops {self.unit}.

[Path]
PathExists={RUN_DIR}/{self.key}-request.json

[Install]
WantedBy=multi-user.target
"""

    @property
    def request_service_text(self) -> str:
        return f"""[Unit]
Description=MyrmidLM: carry out a {self.label} request (start, stop, update)

[Service]
Type=oneshot
ExecStart=/opt/myrmid/current/bin/myrmid {self.key} apply-request
TimeoutStartSec=4h
"""

    @property
    def logrotate_text(self) -> str:
        return f"""{self.log} {self.update_log} {{
    weekly
    rotate 4
    maxsize 50M
    compress
    delaycompress
    missingok
    notifempty
    copytruncate
}}
"""


STRATA_X = Ext("strata", "Strata", "https://github.com/Niko1221/Strata.git", "terminal",
               ("IQ3_S", "IQ3_XXS", "IQ2_XS", "Q2_0", "IQ1_M", "Q8_0"), "IQ3_S", True, True,
               kind="strata", size="40-90 GB", dir_names=("strata", "Strata"))
MAYA_X = Ext("maya", "Maya", "https://github.com/mw00/project-maya.git", "",
             ("glm-maya-s", "glm-maya-s24", "glm-maya-xs", "glm-maya-m", "glm-maya-l", "glm-5.3-maya-xs",
              "deepseek-1214-maya-xs", "deepseek-1214-maya-s", "deepseek-1214-maya-m", "deepseek-1214-ud-q4_k_xl",
              "deepseek-maya-xs", "deepseek-maya-s", "deepseek-maya-m", "minimax-maya-xs", "minimax-maya-s",
              "hy4-flash-maya-xs", "hy4-flash-maya-s", "hy4-flash-maya-m", "hy4-flash-maya-l",
              "ling-3.2-air-maya-s", "ling-3.2-air-maya-m", "ling-3.2-air-maya-l",
              "nemochonk-maya-s", "nemochonk-maya-m", "nemochonk-maya-l",
              "inkling-2-small", "inkling-2-mini", "qwen4"), "glm-maya-s", False, False,
             kind="maya", size="70-520 GB je nach Modell", dir_names=("maya", "project-maya", "Maya"))
# PolyStrata: Strata's layout, setup and server (strata-*.json, --engine strata) with an engine of its own for many
# more models; its install takes "family:model" (setup.sh --family ... --model ...)
POLY_X = Ext("polystrata", "PolyStrata", "https://github.com/simplexai-labs/PolyStrata.git", "terminal",
             ("qwen36:UD-Q4_K_M", "qwen36:UD-Q3_K_M", "inkling:UD-Q4_K_XL", "inkling:UD-Q3_K_XL", "gemma4:UD-Q4_K_M",
              "lfm25:UD-Q4_K_XL", "flint:UD-Q4_K_XL", "tiel:UD-Q4_K_XL", "ornith:APEX-I-QUALITY", "kolibri:Q4_K_M",
              "minicpmv:Q4_K_M", "groot:Q4_K_M", "qwen:IQ3_S", "glm:3.0BIT", "glm:REAP50-Q3_K_M", "glm:UD-IQ2_XXS",
              "deepseek:UD-IQ2_XXS"), "qwen36:UD-Q4_K_M", True, True,
             kind="strata", cfg_key="strata", size="10-180 GB je nach Modell", dir_names=("polystrata", "PolyStrata"))
# ninfer (github.com/ashalliants/ninfer-3090): its own C++/CUDA server for Qwen3.8 on a Tesla V100 (sm_70), built here
# with CUDA 12.9; MyrmidLM keeps one ninfer-<model>.json per downloaded model (model, context, cards)
NINFER_X = Ext("ninfer", "ninfer", "https://github.com/ashalliants/ninfer-3090.git", "",
               ("qwen38-27b", "qwen38-27b-qad", "qwen36-35b-a3b", "qwen38-flash-next", "qwen38-flash-next-iq3"),
               "qwen38-27b", False, True, kind="ninfer", size="18-45 GB je nach Modell",
               dir_names=("ninfer", "ninfer-3090"))
NINFER_TITLES = {"qwen38-27b": "Qwen3.8-27B", "qwen38-27b-qad": "Qwen3.8-27B (NVIDIA NVFP4 QAD)",
                 "qwen36-35b-a3b": "Qwen3.6-35B-A3B", "qwen38-flash-next": "Qwen3.8-Flash-Next (IQ2_XS)",
                 "qwen38-flash-next-iq3": "Qwen3.8-Flash-Next (UD-IQ3_XXS)"}
NINFER_APT = ("cmake", "ninja-build", "pkg-config", "ccache", "libavformat-dev", "libavcodec-dev", "libavutil-dev",
              "libswscale-dev", "libzstd-dev", "libcurl4-openssl-dev", "git", "curl",
              "aria2")  # download-model.sh fetches with 16 ranges through aria2c when it is there (curl alone throttles)
# vLLM (github.com/vllm-project/vllm): no clone, a venv (uv) with vllm from PyPI in ~/vllm; models come from Hugging
# Face (safetensors, AWQ/GPTQ/INT4 for Ampere). MyrmidLM keeps one vllm-<name>.json per model (Hugging Face ID,
# context, cards, engine arguments). Several cards: tensor parallel (2, 4, 8), else pipeline stages.
VLLM_MODELS = {
    # key: (Hugging Face ID, title, engine arguments)
    "qwen38-27b-int4": ("RedHatAI/Qwen3.8-27B-INT4", "Qwen3.8-27B INT4 (≈18 GB, 2 Karten à 16 GB)",
                        ("--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser",
                         "qwen3_coder", "--language-model-only")),
    "qwen36-35b-a3b-awq": ("QuantTrio/Qwen3.6-35B-A3B-AWQ", "Qwen3.6-35B-A3B AWQ (MoE, ≈22 GB, 2 Karten à 16 GB)",
                           ("--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser",
                            "qwen3_coder", "--language-model-only")),
    "qwen35-9b-int4": ("RedHatAI/Qwen3.5-9B-quantized.w4a16", "Qwen3.5-9B INT4 (≈7 GB, eine Karte)",
                       ("--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser",
                        "qwen3_coder", "--language-model-only")),
}
VLLM_HF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
VLLM_SERVED = "myrmid-vllm"  # vLLM answers only to its served name: the host proxy puts it into every request
VLLM_GPU_UTIL = 0.90
VLLM_DEFAULT_CTX = 32768
VLLM_X = Ext("vllm", "vLLM", "", "", tuple(VLLM_MODELS), "qwen38-27b-int4", False, True, kind="vllm",
             size="6–25 GB je nach Modell, dazu ≈10 GB für vLLM", dir_names=("vllm",))
EXTS = {x.key: x for x in (STRATA_X, MAYA_X, POLY_X, NINFER_X, VLLM_X)}
# Engines that run on the cards they are given, beside the others (no "one engine of its own at a time")
SIDE_KINDS = ("ninfer", "vllm")
_EXT_CUR = [STRATA_X]  # root's commands (myrmid strata ..., myrmid maya ...) work on one engine per process


def _cx(x: Optional[Ext] = None) -> Ext:
    return x or _EXT_CUR[0]


def ext_of(a: Optional[dict]) -> Optional[Ext]:
    """The own engine an assignment runs on (None: llama.cpp)."""
    return EXTS.get((a or {}).get("engine") or "")


# kept for the code that is about Strata only
STRATA_CONF, STRATA_UNIT, STRATA_LOG = STRATA_X.conf, STRATA_X.unit, STRATA_X.log


def strata_conf(x: Optional["Ext"] = None) -> dict:
    try:
        d = json.loads(_cx(x).conf.read_text())
        return d if isinstance(d, dict) and d.get("dir") and d.get("user") else {}
    except (OSError, ValueError):
        return {}


def strata_info(x: Optional["Ext"] = None) -> dict:
    try:
        d = json.loads(_cx(x).info.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


_STRATA_SYSTEMCTL_WARNED = [""]


def strata_state(port: int = 0, x: Optional["Ext"] = None) -> str:
    """active, activating, deactivating, inactive, failed (systemctl is-active needs no root). If systemctl gives no
    answer, Strata's port tells: it answers -> active."""
    try:
        r = subprocess.run(["systemctl", "is-active", _cx(x).unit], capture_output=True, text=True, timeout=10)
        st = r.stdout.strip()
        why = "" if st else f"{(r.stderr or '').strip()[:200] or r.returncode}"
    except (OSError, subprocess.TimeoutExpired) as e:
        st, why = "", str(e)
    if why and why != _STRATA_SYSTEMCTL_WARNED[0]:
        _STRATA_SYSTEMCTL_WARNED[0] = why  # once per kind of failure, not every poll
        log(f"{_cx(x).label}: systemctl is-active {_cx(x).unit} gave no answer ({why}); using the port instead")
    if st and st != "unknown":
        return st
    # Without systemctl: the engine's process (also while it loads, before its port answers), then its port
    if strata_pid(port, x):
        return "active"
    if port:
        return "active" if strata_health(port) is not None else "inactive"
    return "unknown"


def strata_pid(port: int = 0, x: Optional["Ext"] = None) -> Optional[int]:
    """Strata's server process (serve/server.py --engine strata, on this port if given), from /proc: readable
    without root, and there from the start, while the port only answers once the model is loaded."""
    try:
        pids = [d for d in os.listdir("/proc") if d.isdigit()]
    except OSError:
        return None
    for d in pids:
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                argv = f.read().decode(errors="replace").split("\0")
        except OSError:
            continue
        if _cx(x).kind == "ninfer":
            if not argv[0].endswith("ninfer-serve"):
                continue
        elif _cx(x).kind == "vllm":  # .venv/bin/python .venv/bin/vllm serve ... (its workers have other names)
            if not (any(a.endswith("/.venv/bin/vllm") for a in argv[:2]) and "serve" in argv[1:3]):
                continue
        elif not any(a.endswith("serve/server.py") for a in argv) or _cx(x).server_engine not in argv:
            continue
        # Strata and PolyStrata: the same server; the venv's full path (our unit gives it) says whose it is
        home = (strata_conf(x).get("dir") or "").rstrip("/")
        if home and argv[0].startswith("/") and not argv[0].startswith(home + "/"):
            continue
        if port and not any(argv[i] == "--port" and argv[i + 1] == str(port) for i in range(len(argv) - 1)):
            continue
        return int(d)
    return None


def strata_health(port: int) -> Optional[dict]:
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            d = json.loads(r.read() or b"{}")
            return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return None


def vllm_health(port: int, key: str) -> Optional[dict]:
    """vLLM's /health is an empty 200 once the model is loaded: then /v1/models says the model and its context,
    in the shape Strata's /health has ({"status": "ok", "model", "max_context"})."""
    import urllib.request

    if strata_health(port) is None:
        return None
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=5) as r:
            m = (json.loads(r.read() or b"{}").get("data") or [{}])[0]
    except (OSError, ValueError, AttributeError, IndexError):
        return {}
    return {"status": "ok", "model": str(m.get("root") or m.get("id") or ""),
            "max_context": int(m.get("max_model_len") or 0)}


def ext_health(port: int, x: Optional["Ext"], key: str) -> Optional[dict]:
    """The engine's health in Strata's shape (None: its port doesn't answer)."""
    return vllm_health(port, key) if x is not None and x.kind == "vllm" else strata_health(port)


def strata_log_size(x: Optional["Ext"] = None) -> int:
    try:
        return _cx(x).log.stat().st_size
    except OSError:
        return 0


def strata_log_tail(n: int = 40, since: int = 0, x: Optional["Ext"] = None) -> list[str]:
    """The log's last lines; since: only what came after that size (this start, not an older run's error)."""
    try:
        with open(_cx(x).log, "rb") as f:
            f.seek(0, os.SEEK_END)
            end = f.tell()
            f.seek(max(0, end - 64 * 1024, since if since <= end else 0))
            return f.read().decode(errors="replace").splitlines()[-n:]
    except OSError:
        return []


_OLD_NV: list = []


def nvidia_old_gpus() -> list[int]:
    """nvidia-smi numbers of cards older than RTX 20 (compute capability < 7.5: Pascal, Volta): Strata runs them
    only with its CUDA 12 engine."""
    if not _OLD_NV:
        old = []
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout
            for line in out.strip().splitlines():
                i, cc = [x.strip() for x in line.split(",")[:2]]
                if i.isdigit() and float(cc) < 7.5:
                    old.append(int(i))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        _OLD_NV.append(old)
    return _OLD_NV[0]


def strata_failure_line(tail: list[str]) -> str:
    """The line that says why Strata stopped: the exception itself (not "Traceback ..."), Strata's own [X] or
    "not supported" lines, else the last error-like line, else the last line."""
    lines = [x.strip() for x in tail if x.strip()]
    for pat in (r"^\[X\]|\[strata\].*(not supported|cannot|can't|failed|error)",
                r"^[A-Za-z_.]*(Error|Exception)\b.*:", r"out of memory|CUDA error|no kernel image"):
        hit = next((x for x in reversed(lines) if re.search(pat, x, re.I)), "")
        if hit:
            return hit
    return next((x for x in reversed(lines) if re.search(r"error|fehler", x, re.I) and "Traceback" not in x),
                lines[-1] if lines else "")


_STRATA_REQ_LOCK = threading.Lock()


def strata_request(action: str, x: Optional["Ext"] = None, **kw) -> float:
    """Asks root (myrmid-strata-request.service) to start, stop or update Strata. Returns the request's time.

    One request file per engine: a newer request replaces one root has not taken yet. That is right for start after
    stop, but "info" (only the list of configurations, which root writes after every request anyway) must not
    replace anything: after a reboot /run is empty, the host's status asks for it in the same second as the start
    of the last model, and root then listed the configurations and started nothing ("Strata startet nicht")."""
    import threading as _t

    at = time.time()
    with _STRATA_REQ_LOCK:
        if action == "info" and _cx(x).req.exists():
            return at  # something is pending: its answer brings the list too
        tmp = _cx(x).req.with_suffix(f".{os.getpid()}.{_t.get_ident()}.tmp")  # two threads may ask at once
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"action": action, "at": at, **kw}, f)
        os.replace(tmp, _cx(x).req)
    return at


def strata_result(after: float, x: Optional["Ext"] = None) -> Optional[dict]:
    """Root's answer to a request made at `after`, once it is there."""
    r = strata_info(x).get("result") or {}
    return r if r.get("req_at") and r["req_at"] >= after - 0.001 else None


class StrataProc:
    """myrmid-strata.service, looked at like llama-server's process (poll,
    terminate, wait, kill): the host's start, watch and stop stay the same."""

    GRACE_S = 45  # after the request: root starts it within seconds; until then "inactive" is not "ended"

    def __init__(self, port: int, adopted: bool = False, x: Optional["Ext"] = None):
        self.port, self.x = port, x or STRATA_X
        self.asked = 0.0 if adopted else time.time()
        self.stopped = False

    def start(self, config: str, key: str, gpus: str = "", parallel: int = 0) -> None:
        self.log_from = strata_log_size(self.x)
        self.asked = strata_request("start", config=config, port=self.port, key=key, gpus=gpus, parallel=parallel,
                                    x=self.x)

    def poll(self) -> Optional[int]:
        if self.stopped:
            return 0
        st = strata_state(self.port, self.x)
        if st in ("active", "activating", "reloading"):
            return None
        if time.time() - self.asked < self.GRACE_S:
            r = strata_result(self.asked, self.x)
            if not (r and r.get("action") == "start" and not r.get("ok")):
                return None
        return 1

    def terminate(self) -> None:
        if not self.stopped:
            self.stopped = True
            try:
                strata_request("stop", x=self.x)
            except OSError as e:
                log(f"{self.x.label}: could not ask for the stop ({e})")

    kill = terminate

    def wait(self, timeout: Optional[float] = None) -> int:
        end = time.time() + (timeout if timeout is not None else 120)
        while time.time() < end:
            # stopped means: the service says so AND the port is free (then the GPUs are free too)
            if strata_state(self.port, self.x) in ("inactive", "failed", "unknown") and \
                    (not self.port or strata_health(self.port) is None):
                return 0
            time.sleep(1)
        if timeout is not None:
            raise subprocess.TimeoutExpired(self.x.unit, timeout)
        return 0


_HAS_NVIDIA: list = []


def has_nvidia() -> bool:
    """An NVIDIA GPU with a working driver (Strata needs one)."""
    if not _HAS_NVIDIA:
        ok = False
        if shutil.which("nvidia-smi"):
            try:
                ok = "GPU " in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout
            except (OSError, subprocess.TimeoutExpired):
                ok = False
        _HAS_NVIDIA.append(ok)
    return _HAS_NVIDIA[0]


PARALLEL_MAX = 8  # requests one model serves at once (llama-server slots, Strata's batch slots)


def parse_parallel(v) -> int:
    """Parallel requests asked for: 1..8, 0 = the engine's own default (llama.cpp 4 slots, Strata one at a time)."""
    try:
        n = int(v or 0)
    except (TypeError, ValueError):
        return 0
    return n if 1 <= n <= PARALLEL_MAX else 0


_NV_INDEX_CACHE: dict = {}


def side_nv_index(device: str, gpus: list) -> Optional[int]:
    """The nvidia-smi number of the GPU a side model (embeddings, images) runs on, for the dashboard; cached."""
    if not device or device == "cpu":
        return None
    if device not in _NV_INDEX_CACHE:
        _NV_INDEX_CACHE[device] = nvidia_index(next((g for g in gpus if g.name == device), None))
    return _NV_INDEX_CACHE[device]


def nvidia_index(gpu: Optional["Device"]) -> Optional[int]:
    """The nvidia-smi number of a llama.cpp device (CUDA1 ...): by its PCI address, else by its place among cards of
    the same name (CUDA puts equal cards in PCI order, like nvidia-smi). Strata numbers cards as nvidia-smi does."""
    if gpu is None or not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 3 and f[0].isdigit():
            rows.append((int(f[0]), f[1].lower().split(":", 1)[-1], f[2]))
    pci = (gpu.device_id or "").lower().split(":", 1)[-1]
    if pci:
        for idx, bus, _n in rows:
            if bus == pci:
                return idx
    try:
        same = sorted((d for d in probe(bench=False) if d.description == gpu.description and d.name[-1:].isdigit()),
                      key=lambda d: int(re.sub(r"\D", "", d.name) or 0))
        rank = [d.name for d in same].index(gpu.name)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    named = [idx for idx, _b, n in rows if n == gpu.description]
    return named[rank] if rank < len(named) else None


def strata_running_port(x: Optional["Ext"] = None) -> Optional[int]:
    """The port the engine was last started on (root notes it), if it runs."""
    r = (strata_info(x).get("running") or {})
    return int(r["port"]) if r.get("port") else None


def strata_stop_running(why: str = "", port: int = 0, only_own: bool = False, x: Optional["Ext"] = None) -> None:
    """Stops the engine if it runs (llama-server or the other engine takes the GPUs next). only_own (one GPU of
    several): only if it runs on this slot's port; on another GPU it stays."""
    x = _cx(x)
    if not strata_conf(x) or strata_state(port, x) not in ("active", "activating", "reloading"):
        return
    if only_own and strata_running_port(x) not in (None, port):
        return
    log(f"{x.label}: stopping it{' (' + why + ')' if why else ''}")
    p = StrataProc(port, adopted=True, x=x)
    p.terminate()
    try:
        p.wait(timeout=90)
    except subprocess.TimeoutExpired:
        log(f"{x.label}: still running after 90 s")


# Root's side -------------------------------------------------------------------------------------------------------

def _strata_work(d: Path) -> Path:
    """Where the engine's server, .venv and <engine>-*.json are: the clone itself, or (Strata 0.2.16; setup.sh moves
    an older clone there) its terminal/ folder."""
    sub = _cx().subdir
    return d / sub if sub and (d / sub / "serve" / "server.py").is_file() else d


def _is_strata_dir(d: Path) -> bool:
    if _cx().kind == "ninfer":
        return (d / "scripts" / "run-v100.sh").is_file()
    if _cx().kind == "vllm":
        return (d / ".venv" / "bin" / "vllm").is_file()
    return (_strata_work(d) / "serve" / "server.py").is_file()


def _strata_configs(d: Path, x: Optional["Ext"] = None) -> list[str]:
    try:
        return sorted(p.name for p in _strata_work(d).glob(f"{_cx(x).cfg_prefix}*.json")
                      if _cx(x).cfg_re.match(p.name) and p.is_file() and not p.name.endswith(".shared-settings.json"))
    except OSError:
        return []


def _strata_version(d: Path) -> str:
    try:
        # root reads the user's clone: without safe.directory git refuses ("dubious ownership")
        out = subprocess.run(["git", "-c", f"safe.directory={d}", "-C", str(d), "log", "-1", "--format=%h %cs"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _ext_catalog(conf: dict, d: Path, x: Optional["Ext"] = None) -> dict:
    """{family: {"title", "models": {model: about}}}: what "Weiteres Modell einrichten" offers. Strata's own setup
    names its families and builds (read with its Python as its user); its Qwen builds are the ones the install
    offers. Maya: its own quants, by family."""
    x = _cx(x)
    if x.kind == "ninfer":
        return {"qwen": {"title": "Qwen (ninfer, Tesla V100)", "models": {m: "" for m in x.models}}}
    if x.kind == "vllm":  # the dashboard also takes any Hugging Face ID (owner/name)
        return {"hf": {"title": "Hugging Face (vLLM)",
                       "models": {k: f"{v[0]}: {v[1]}" for k, v in VLLM_MODELS.items()}}}
    if x.kind == "maya":
        # Maya's model keys by family (its README, "Pick your model"); the first prefix that fits names the family
        fams = (("deepseek-1214", "deepseek1214", "DeepSeek-V4.1-Flash-1214 (neu)"),
                ("deepseek", "deepseek", "DeepSeek-V4.1-Flash-1017"), ("glm-5.3-", "glm53", "GLM-5.3"),
                ("glm", "glm", "GLM-5.3-Flash"), ("minimax", "minimax", "MiniMax-M3.1-Flash"),
                ("hy4", "hy4", "Tencent Hy4-Flash"), ("ling", "ling", "inclusionAI Ling-3.2-Air"),
                ("nemochonk", "nemochonk", "Mistral 5 Nano"), ("inkling-2-small", "inkling2s", "Inkling 2 Small"),
                ("inkling", "inkling2m", "Inkling 2 Mini"), ("qwen4", "qwen4", "Qwen4-35B-A3B"))
        out: dict = {}
        for m in x.models:
            key, title = next(((k, t) for p, k, t in fams if m.startswith(p)), (m.split("-")[0], m.split("-")[0]))
            out.setdefault(key, {"title": title, "models": {}})["models"][m] = ""
        return out
    out = {"qwen": {"title": "Qwen3.8-Flash-Next", "models": {m: "" for m in STRATA_X.models}}}
    # A family's sizes: its own "models", else the shared MODELS whose "families" name it (none named: Qwen's), as
    # Strata's and PolyStrata's setup choose them (e.g. PolyStrata's GLM 5.3 Flash: 3.0BIT, UD-IQ2_XXS, REAP50-Q3_K_M)
    code = ("import json, setup\nout = {}\nshared = getattr(setup, 'MODELS', {}) or {}\n"
            "about = lambda d: (str(d.get('about') or '') if isinstance(d, dict) else '')[:160]\n"
            # every *_FAMILIES table of setup (Qwen4, Ling 3.2 ... came as tables of their own), FAMILIES first
            "tabs = ['FAMILIES'] + sorted(n for n in dir(setup) if n.endswith('_FAMILIES') and not n.startswith('_'))\n"
            "for tab in tabs:\n"
            "    t = getattr(setup, tab, None)\n"
            "    if not isinstance(t, dict):\n"
            "        continue\n"
            "    for k, v in t.items():\n"
            "        if k in out or not isinstance(v, dict):\n"
            "            continue\n"
            "        ms = {str(m): about(d) for m, d in (v.get('models') or {}).items()}\n"
            "        if not ms:\n"
            "            ms = {str(m): about(d) for m, d in shared.items() if k in (d.get('families') if isinstance(d, dict)"
            " and d.get('families') else ('qwen',))}\n"
            "        if ms:\n"
            "            out[k] = {'title': str(v.get('title') or k), 'models': ms}\n"
            "print(json.dumps(out))")
    try:
        r = _run_as(conf["user"], [str(_strata_work(d) / ".venv" / "bin" / "python"), "-c", code],
                    cwd=_strata_work(d), env=_strata_user_env(conf), capture_output=True, text=True, timeout=90)
        got = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {}
        out.update({k: v for k, v in got.items() if isinstance(v, dict) and v.get("models")})
    except (OSError, ValueError, IndexError, KeyError, subprocess.TimeoutExpired):
        pass
    return out


def _strata_write_info(conf: dict, result: Optional[dict] = None, x: Optional["Ext"] = None,
                       catalog: bool = False) -> None:
    d = Path(conf["dir"]) if conf else None
    old = strata_info(x)
    act = (result or {}).get("action")
    # the catalog takes Strata's setup a moment to list: not on every start and stop
    cat = _ext_catalog(conf, d, x) if d and (catalog or not old.get("catalog") or act in ("info", "update")) \
        else old.get("catalog") or {}
    running = (result or {}).get("running", old.get("running")) if (result or {}).get("ok", True) else old.get("running")
    info = {"configs": _strata_configs(d) if d else [], "version": _strata_version(d) if d else "",
            "running": running,
            "config_gpus": _strata_config_gpus(d) if d else {},
            "config_settings": _strata_config_settings(d) if d else {}, "catalog": cat,
            "config_roles": _strata_config_roles(d) if d else {},
            "result": result if result is not None else old.get("result"), "at": time.time()}
    if not conf:
        info["error"] = f"{_cx(x).label} ist auf diesem PC nicht eingerichtet: sudo myrmid {_cx(x).key} setup"
    tmp = _cx(x).info.with_suffix(".tmp")
    tmp.write_text(json.dumps(info))
    os.chmod(tmp, 0o644)
    os.replace(tmp, _cx(x).info)


def _strata_env_text(config: str, port: int, key: str, gpus: str = "", parallel: int = 0,
                     x: Optional["Ext"] = None) -> str:
    p = _cx(x).env_prefix
    return (f"{p}_CONFIG={config}\n{p}_PORT={port}\n{_cx(x).api_key_env}={key}\n{p}_GPU={gpus}\n"
            f"{p}_PARALLEL={parse_parallel(parallel) or ''}\n")


def _ninfer_cfg(d: Path, cfg: str) -> dict:
    try:
        data = json.loads((d / cfg).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _ninfer_write_cfg(conf: dict, d: Path, cfg: str, data: dict) -> None:
    """ninfer-<model>.json beside the checkout, owned by the engine's user."""
    import pwd

    path = d / cfg
    path.write_text(json.dumps(data, indent=1) + "\n")
    pw = pwd.getpwnam(conf["user"])
    os.chown(path, pw.pw_uid, pw.pw_gid)
    os.chmod(path, 0o644)


def _ninfer_env_text(conf: dict, d: Path, cfg: str, port: int, key: str, gpus: str, parallel: int) -> str:
    """What run-v100.sh starts with: the model, port and key, the cards (nvidia-smi numbers through
    CUDA_VISIBLE_DEVICES in PCI order; several: pipeline stages with --devices), lanes and context."""
    c = _ninfer_cfg(d, cfg)
    model = str(c.get("model") or cfg[len("ninfer-"):-len(".json")])
    if model not in NINFER_X.models:
        raise UpdateError(f"ninfer: unbekanntes Modell {model!r} in {cfg}")
    cards = gpus or ",".join(str(g) for g in (c.get("gpu") or []))
    if not cards:  # without a choice CUDA starts on card 0, which may be no V100
        raise UpdateError("ninfer: bitte die V100 anhaken, auf denen es laufen soll")
    n = len([g for g in cards.split(",") if g != ""])
    ctx = 0
    args = [str(a) for a in (c.get("args") or [])]
    for i, a in enumerate(args[:-1]):
        if a == "--max-context" and args[i + 1].isdigit():
            ctx = int(args[i + 1])
    nvcc = _cuda12_nvcc()
    lines = [f"NINFER_MODEL_KEY={model}", "NINFER_HOST=127.0.0.1", f"NINFER_PORT={port}", f"NINFER_API_KEY={key}",
             "CUDA_DEVICE_ORDER=PCI_BUS_ID", f"CUDA_VISIBLE_DEVICES={cards}",
             f"NINFER_DEVICES={','.join(str(i) for i in range(n)) if n > 1 else ''}",
             f"NINFER_CONCURRENCY={parse_parallel(parallel) or ''}", f"NINFER_CONTEXT={ctx or ''}",
             f"LD_LIBRARY_PATH={nvcc.parent.parent / 'lib64' if nvcc else ''}"]
    # an empty value is not "unset" for every variable (CUDA_VISIBLE_DEVICES= hides every card): left out
    return "\n".join(ln for ln in lines if not ln.endswith("=")) + "\n"


def _ninfer_build(conf: dict, d: Path, x: "Ext") -> None:
    """ninfer for the V100 from source (the prebuilt archive wants FFmpeg 6 and CUDA 12.8's libraries, which
    newer Ubuntu no longer has): its build tools and libraries, CUDA 12.9 (sm_70), then scripts/v100_build.sh as the
    engine's user."""
    if shutil.which("apt-get"):
        _strata_log("installiere die Bauwerkzeuge und Bibliotheken (cmake, ninja, FFmpeg, zstd, curl)", x)
        r = subprocess.run(["apt-get", "install", "-y", "--no-install-recommends", *NINFER_APT], capture_output=True,
                           text=True, env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"})
        if r.returncode:
            raise UpdateError(f"apt-get install: {(r.stderr or r.stdout).strip()[-300:]}")
    env = strata_cuda12_env(x)
    nvcc = Path(env["STRATA_NVCC"])
    benv = {"CUDACXX": str(nvcc), "CUDAToolkit_ROOT": str(nvcc.parent.parent),
            "PATH": f"{nvcc.parent}:/usr/local/bin:/usr/bin:/bin"}
    if env.get("CUDAHOSTCXX"):
        benv["CUDAHOSTCXX"] = env["CUDAHOSTCXX"]
    _strata_run_job(conf, d, ["bash", "scripts/v100_build.sh", "ninfer-serve"], "Bau von ninfer", benv, x=x, hours=4)


VLLM_ARG_RE = re.compile(r"^[A-Za-z0-9_.,:=/+-]{1,200}$")  # VLLM_ARGS is split by the shell: no quotes, no globs


def _vllm_resolve(mod: str) -> tuple[str, str, list]:
    """A model for vLLM (a catalog key or any Hugging Face ID owner/name): its configuration's file name, the
    Hugging Face ID and the engine arguments it starts with."""
    mod = str(mod or "").strip()
    if mod in VLLM_MODELS:
        hf, _title, args = VLLM_MODELS[mod]
        return f"vllm-{mod}.json", hf, list(args)
    if not VLLM_HF_RE.match(mod):
        raise UpdateError(f"vLLM: {mod!r} ist weder ein Modell aus der Liste noch eine Hugging-Face-ID (owner/name)")
    slug = re.sub(r"[^a-z0-9_.-]+", "-", mod.split("/", 1)[1].lower()).strip("-.")[:60] or "model"
    # Qwen3.x: its reasoning and tool-call parsers, so agents (Hermes, opencode) get tool calls as such
    args = ["--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"] \
        if "qwen3" in mod.lower() else []
    return f"vllm-{slug}.json", mod, args


def _nvidia_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0
    return sum(1 for ln in out.splitlines() if ln.startswith("GPU "))


def _vllm_parallel(n: int) -> tuple[int, int]:
    """Tensor parallel for 2, 4 or 8 cards (the attention heads split evenly); other counts as pipeline stages."""
    return (n, 1) if n in (1, 2, 4, 8) else (1, n)


def _vllm_env_text(d: Path, cfg: str, port: int, key: str, gpus: str, parallel: int) -> str:
    """What `vllm serve` starts with: the model (Hugging Face ID), port and key, the cards (nvidia-smi numbers through
    CUDA_VISIBLE_DEVICES in PCI order), tensor/pipeline parallel, context, parallel requests, the configuration's
    own arguments. The served name is fixed (the host proxy writes it into every request)."""
    c = _ninfer_cfg(d, cfg)
    hf = str(c.get("model") or "")
    if not VLLM_HF_RE.match(hf):
        raise UpdateError(f"vLLM: {cfg} nennt kein Modell (Hugging-Face-ID)")
    cards = gpus or ",".join(str(g) for g in (c.get("gpu") or []))
    if not cards and _nvidia_count() == 1:  # one card: the dashboard has nothing to tick
        cards = "0"
    if not cards:  # without a choice vLLM would take card 0 (and only it), whatever it is
        raise UpdateError("vLLM: bitte die GPUs anhaken, auf denen es laufen soll")
    if not STRATA_GPU_RE.match(cards):
        raise UpdateError(f"vLLM: ungültige GPU-Auswahl {cards!r}")
    tp, pp = _vllm_parallel(len(cards.split(",")))
    own = [str(a) for a in (c.get("args") or [])]
    ctx, rest, i = 0, [], 0
    while i < len(own):  # the context is MyrmidLM's setting; everything else passes on as it is
        if own[i] == "--max-model-len" and i + 1 < len(own):
            ctx = int(own[i + 1]) if own[i + 1].isdigit() else 0
            i += 2
            continue
        rest.append(own[i])
        i += 1
    try:
        util = float(c.get("gpu_util") or VLLM_GPU_UTIL)
    except (TypeError, ValueError):
        util = VLLM_GPU_UTIL
    args = ["--served-model-name", VLLM_SERVED, "--gpu-memory-utilization", f"{min(max(util, 0.3), 0.98):.2f}"] \
        + (["--tensor-parallel-size", str(tp)] if tp > 1 else []) \
        + (["--pipeline-parallel-size", str(pp)] if pp > 1 else []) \
        + (["--max-model-len", str(ctx)] if ctx else []) \
        + (["--max-num-seqs", str(parse_parallel(parallel))] if parse_parallel(parallel) else []) + rest
    bad = [a for a in args if not VLLM_ARG_RE.match(a)]
    if bad:
        raise UpdateError(f"vLLM: Argument {bad[0]!r} in {cfg} geht nicht (nur Buchstaben, Ziffern und _.,:=/+-)")
    lines = [f"VLLM_MODEL={hf}", f"VLLM_PORT={port}", f"VLLM_API_KEY={key}", f"VLLM_ARGS={' '.join(args)}",
             "CUDA_DEVICE_ORDER=PCI_BUS_ID", f"CUDA_VISIBLE_DEVICES={cards}",
             # the model was fetched beforehand: no lookups at every start, no usage reports
             "HF_HUB_OFFLINE=1", "VLLM_NO_USAGE_STATS=1", "DO_NOT_TRACK=1"]
    return "\n".join(lines) + "\n"


def _vllm_build(conf: dict, d: Path, x: "Ext") -> None:
    """vLLM from PyPI into <dir>/.venv, as the engine's user: uv (fetched into ~/.local/bin if missing) makes the venv
    with Python 3.12 and picks the PyTorch build that fits the driver (--torch-backend=auto). Also the update."""
    if not shutil.which("curl") and shutil.which("apt-get"):
        _strata_log("installiere curl (für uv)", x)
        subprocess.run(["apt-get", "install", "-y", "--no-install-recommends", "curl", "ca-certificates"],
                       capture_output=True, text=True, env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"})
    script = ("set -e\n"
              "command -v uv >/dev/null 2>&1 || [ -x \"$HOME/.local/bin/uv\" ] || "
              "curl -LsSf https://astral.sh/uv/install.sh | sh\n"
              "UV=$(command -v uv || echo \"$HOME/.local/bin/uv\")\n"
              "[ -x .venv/bin/python ] || \"$UV\" venv --python 3.12 .venv\n"
              "\"$UV\" pip install --python .venv/bin/python -U vllm --torch-backend=auto\n"
              # newer vLLM fetches FlashInfer's kernels with this; older ones have no such command
              ".venv/bin/vllm download-kernels >/dev/null 2>&1 || true\n"
              ".venv/bin/vllm --version\n")
    _strata_run_job(conf, d, ["sh", "-c", script], "Installation von vLLM", x=x, hours=2)


def _vllm_download(conf: dict, d: Path, hf: str, x: "Ext") -> None:
    """The model's files into the user's Hugging Face cache (resumable), before the first start."""
    code = ("import sys\nfrom huggingface_hub import snapshot_download\n"
            "p = snapshot_download(sys.argv[1], ignore_patterns=['*.gguf', 'original/*', '*.pth', '*.pt'])\n"
            "print('Modell liegt in', p)")
    env = {k: os.environ[k] for k in ("HF_TOKEN", "HF_ENDPOINT") if os.environ.get(k)}
    _strata_run_job(conf, d, [str(d / ".venv" / "bin" / "python"), "-c", code, hf], f"Download {hf}", env, x=x,
                    hours=10)


def _vllm_add_model(conf: dict, d: Path, mod: str, ctx: int, gpus: str, x: "Ext") -> str:
    """Fetches a model and notes it as vllm-<name>.json (context, cards); returns the configuration's name."""
    cfg, hf, args = _vllm_resolve(mod)
    _strata_log(f"lade {hf} (Hugging Face)", x)
    _vllm_download(conf, d, hf, x)
    data = _ninfer_cfg(d, cfg) if (d / cfg).is_file() else {}
    data["model"] = hf
    # the model's full context (Qwen3.x: 262,144) rarely fits beside the weights on 16 GB cards: vLLM would not start
    data["args"] = [a for a in args] + ["--max-model-len", str(ctx or VLLM_DEFAULT_CTX)]
    if gpus:
        data["gpu"] = [int(g) for g in gpus.split(",")]
    _ninfer_write_cfg(conf, d, cfg, data)
    return cfg


def _maya_run_config(conf: dict, d: Path, cfg: str, parallel: int) -> str:
    """Maya's server takes "parallel" from its configuration only: a copy beside it with that number (owned by the
    engine's user; the dot keeps it out of the list of configurations). Without a number: the configuration itself."""
    import pwd

    if not parallel:
        return cfg
    try:
        data = json.loads((_strata_work(d) / cfg).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise UpdateError(f"{cfg} nicht lesbar: {e}")
    data["parallel"] = parallel
    out = _strata_work(d) / f".myrmid-{cfg}"
    out.write_text(json.dumps(data, indent=1))
    pw = pwd.getpwnam(conf["user"])
    os.chown(out, pw.pw_uid, pw.pw_gid)
    os.chmod(out, 0o644)
    return out.name


def _maya_model_id(conf: dict, d: Path, cfg: str) -> str:
    """setup.sh --model of an installed Maya configuration: its installer record (family and quant), named the way
    Maya's own list (tools/maya_quants.py) names it."""
    try:
        inst = json.loads((_strata_work(d) / cfg).read_text(encoding="utf-8-sig")).get("installer") or {}
    except (OSError, ValueError, AttributeError):
        inst = {}
    fam = str(inst.get("family") or "glm")
    key = inst.get({"deepseek": "ds4_quant", "minimax": "mm3_quant", "hy4": "hy4_quant"}.get(fam, "quant")) \
        or inst.get("quant")
    try:
        r = _run_as(conf["user"], [str(_strata_work(d) / ".venv" / "bin" / "python"), "-c",
                                   "import sys, json; sys.path.insert(0, 'tools'); import maya_quants as Q; "
                                   f"print(Q.setup_id({fam!r}, {str(key)!r}) or '')"],
                    cwd=_strata_work(d), env=_strata_user_env(conf), capture_output=True, text=True, timeout=60)
        got = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ""
    except (OSError, IndexError, subprocess.TimeoutExpired):
        got = ""
    if not got:
        raise UpdateError(f"Modell von {cfg} unbekannt ({fam}, {key}): im Terminal mit ./setup.sh --setup einrichten")
    return got


def _strata_config_roles(d: Path) -> dict:
    """{config: {"0": "main", "1": "helper", ...}} where the configuration names roles (Strata's app or the dashboard)."""
    out = {}
    for name in _strata_configs(d):
        try:
            r = json.loads((_strata_work(d) / name).read_text()).get("gpu_roles")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(r, dict) and r:
            out[name] = {str(k): str(v) for k, v in r.items()}
    return out


def _strata_config_gpus(d: Path) -> dict:
    """{config: its cards as text ("1", "0,2")}: what Strata uses when the dashboard names none."""
    out = {}
    for name in _strata_configs(d):
        try:
            g = json.loads((_strata_work(d) / name).read_text()).get("gpu")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(g, list):
            g = ",".join(str(x) for x in g)
        if g is not None and STRATA_GPU_RE.match(str(g).replace(" ", "")):
            out[name] = str(g).replace(" ", "")
    return out


def _strata_unit_current(x: Optional["Ext"] = None) -> None:
    """A unit from an older MyrmidLM: its ExecStart gets today's (e.g. --gpu), the rest stays."""
    unit = UNIT_DIR / _cx(x).unit
    try:
        lines = unit.read_text().splitlines()
    except OSError:
        return
    new = [_cx(x).exec_line if ln.startswith("ExecStart=") else ln for ln in lines]
    if new != lines:
        unit.write_text("\n".join(new) + "\n")
        _systemctl("daemon-reload")
        log(f"{_cx(x).label}: {unit} brought up to date")


def _strata_user_env(conf: dict) -> dict:
    import pwd

    pw = pwd.getpwnam(conf["user"])
    e = {"HOME": pw.pw_dir, "USER": conf["user"], "LOGNAME": conf["user"], "LANG": os.environ.get("LANG", "C.UTF-8"),
         "PATH": f"{pw.pw_dir}/.local/bin:/usr/local/bin:/usr/bin:/bin"}
    e.update({k: str(v) for k, v in (conf.get("env") or {}).items()})
    return e


def _run_as(user: str, cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """Runs cmd as user (root only), with the user's groups."""
    import pwd

    pw = pwd.getpwnam(user)
    return subprocess.run(cmd, user=pw.pw_uid, group=pw.pw_gid,
                          extra_groups=os.getgrouplist(user, pw.pw_gid), **kw)


class _Done(Exception):
    """A request finished early (nothing more to run)."""


def strata_apply_request(x: Optional["Ext"] = None) -> None:
    """myrmid-<engine>-request.service (root): carries out the host's request."""
    x = _cx(x)
    work = x.req.with_suffix(".work")  # taken away first: a newer request can't get lost meanwhile
    try:
        os.replace(x.req, work)
        req = json.loads(work.read_text())
    except (OSError, ValueError):
        req = {}
    work.unlink(missing_ok=True)
    conf = strata_conf(x)
    act = str(req.get("action") or "info")
    res = {"action": act, "req_at": float(req.get("at") or time.time()), "ok": True, "error": ""}
    try:
        if not conf:
            raise UpdateError(f"{x.label} ist auf diesem PC nicht eingerichtet: sudo myrmid {x.key} setup")
        d = Path(conf["dir"])
        if act == "start":
            cfg, port, key = str(req.get("config") or ""), int(req.get("port") or 0), str(req.get("key") or "")
            if not x.cfg_re.match(cfg) or not (_strata_work(d) / cfg).is_file():
                raise UpdateError(f"{x.label}-Konfiguration {cfg or '?'} gibt es in {d} nicht")
            if not 1024 <= port <= 65535 or not STRATA_KEY_RE.match(key):
                raise UpdateError("ungültiger Port oder Schlüssel")
            gpus = str(req.get("gpus") or "")
            if gpus and not STRATA_GPU_RE.match(gpus):
                raise UpdateError(f"ungültige GPU-Auswahl {gpus!r}")
            for other in EXTS.values():  # one engine of its own at a time: both want (nearly) all of the VRAM
                if x.kind in SIDE_KINDS or other.kind in SIDE_KINDS:
                    continue  # ninfer and vLLM run on the cards they are given, beside the others
                if other is not x and strata_conf(other) and strata_state(0, other) in ("active", "activating"):
                    log(f"{other.label}: stopping it ({x.label} starts)")
                    _systemctl("stop", other.unit)
            _strata_unit_current(x)
            par = parse_parallel(req.get("parallel"))
            if x.kind == "ninfer":
                want = _ninfer_env_text(conf, d, cfg, port, key, gpus, par)
            elif x.kind == "vllm":
                want = _vllm_env_text(d, cfg, port, key, gpus, par)
            else:
                run_cfg = cfg if x.parallel_cli else _maya_run_config(conf, d, cfg, par)
                want = _strata_env_text(run_cfg, port, key, gpus, par if x.parallel_cli else 0, x)
            try:
                same = x.env.read_text() == want
            except OSError:
                same = False
            if same and strata_state(0, x) in ("active", "activating"):
                log(f"{x.label}: already running with {cfg}")
                res["running"] = {"port": port, "gpus": gpus, "config": cfg}
            else:
                fd = os.open(x.env, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(want)
                x.log.parent.mkdir(parents=True, exist_ok=True)
                log(f"{x.label}: starting with {cfg} on 127.0.0.1:{port}" + (f", GPUs {gpus}" if gpus else "")
                    + (f", {par} requests at once" if par else ""))
                r = _systemctl("restart", x.unit)
                res["running"] = {"port": port, "gpus": gpus, "config": cfg}
                if r.returncode:
                    raise UpdateError(f"systemctl restart {x.unit}: {(r.stderr or r.stdout).strip()}")
        elif act == "stop":
            log(f"{x.label}: stopping")
            _systemctl("stop", x.unit)
            res["running"] = None
        elif act == "update":
            if x.kind == "ninfer":
                _strata_run_job(conf, d, ["git", "pull", "--ff-only"], "git pull", x=x)
                _ninfer_build(conf, d, x)
            elif x.kind == "vllm":  # no clone: the newest vLLM from PyPI into its venv
                _vllm_build(conf, d, x)
            elif x.kind == "maya":  # Maya's way: git pull, then setup.sh (builds what changed; the model stays)
                _strata_run_job(conf, d, ["git", "pull", "--ff-only"], "git pull", x=x)
                env = strata_cuda12_env(x) if nvidia_old_gpus() else {}
                _strata_run_job(conf, d, ["sh", "./setup.sh", "--no-start", "--yes"] + _maya_cuda_args(env), "Update",
                                env, x=x)
            else:
                cmd = ["sh", "./update.sh"] if (d / "update.sh").is_file() else ["sh", "./setup.sh", "--update"]
                _strata_run_job(conf, d, cmd, "Update", x=x)
            res["version"] = _strata_version(d)
        elif act == "roles":
            # Main, Helper, Off per card, as Strata's app saves them ("gpu_roles"); "gpu" in the order Strata
            # wants (Helpers, then Main; Off left out) and "as_given", so it takes the roles as they are.
            # Empty roles: back to Strata's own recommendation at the next start.
            cfg = str(req.get("config") or "")
            path = _strata_work(d) / cfg
            if x.kind != "strata" or not x.cfg_re.match(cfg) or not path.is_file():
                raise UpdateError(f"{x.label}-Konfiguration {cfg or '?'} gibt es nicht")
            roles = {str(k): str(v) for k, v in (req.get("roles") or {}).items()}
            if roles:
                if not all(k.isdigit() and v in ("main", "helper", "off") for k, v in roles.items()):
                    raise UpdateError("ungültige Rollen")
                if list(roles.values()).count("main") != 1:
                    raise UpdateError("genau eine Karte muss Main sein")
            st = path.stat()
            data = json.loads(path.read_text())
            if roles:
                data["gpu_roles"] = dict(sorted(roles.items(), key=lambda kv: int(kv[0])))
                helpers = sorted(int(k) for k, v in roles.items() if v == "helper")
                data["gpu"] = helpers + [int(k) for k, v in roles.items() if v == "main"]
                data["gpu_order"] = "as_given"
            else:
                old = data.get("gpu_roles") if isinstance(data.get("gpu_roles"), dict) else {}
                if old:  # every card the roles named again (an Off one too), in number order: the last is Main
                    data["gpu"] = sorted(int(k) for k in old if str(k).isdigit())
                for k in ("gpu_roles", "gpu_order"):
                    data.pop(k, None)
            tmp = path.with_suffix(".roles.tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            os.chown(tmp, st.st_uid, st.st_gid)
            os.chmod(tmp, st.st_mode & 0o777)
            os.replace(tmp, path)
            log(f"{x.label}: roles of {cfg}: " + (", ".join(f"GPU {k} {v}" for k, v in data["gpu_roles"].items())
                                                  if roles else "Strata's recommendation"))
        elif act in ("reconfigure", "add-model"):
            # reconfigure: context (and Strata's KV cache) live in the configuration: setup writes it anew.
            # add-model: setup sets up another model (downloads it) as one more configuration beside the others.
            add = act == "add-model"
            cfg = str(req.get("config") or "")
            if not add and (not x.cfg_re.match(cfg) or not (_strata_work(d) / cfg).is_file()):
                raise UpdateError(f"{x.label}-Konfiguration {cfg or '?'} gibt es nicht")
            ctx, kv, gpus = int(req.get("context") or 0), str(req.get("kv") or "int8"), str(req.get("gpus") or "")
            if not (4096 <= ctx <= 1048576 or (add and not ctx)) or kv not in STRATA_KVS \
                    or (gpus and not STRATA_GPU_RE.match(gpus)):
                raise UpdateError("ungültiger Kontext, KV-Cache oder GPU-Auswahl")
            if add:
                fam, mod = str(req.get("family") or ""), str(req.get("model") or "")
                if not (re.match(r"^[A-Za-z0-9_.-]{1,48}$", mod) or (x.kind == "vllm" and VLLM_HF_RE.match(mod))) \
                        or (fam and not re.match(r"^[a-z0-9_.-]{1,40}$", fam)):
                    raise UpdateError("ungültiges Modell oder ungültige Familie")
                _strata_log(f"richte ein weiteres Modell ein: {fam + ' ' if fam else ''}{mod}", x)
            ctx_arg = ["--context", str(ctx)] if ctx else []
            if x.kind == "ninfer":  # no setup of its own: download the model, or note context and cards
                if add:
                    if mod not in x.models:
                        raise UpdateError(f"ninfer kennt das Modell {mod!r} nicht")
                    _strata_run_job(conf, d, ["bash", "scripts/download-model.sh", mod], f"Download {mod}", x=x,
                                    hours=10)
                    cfg = f"ninfer-{mod}.json"
                data = _ninfer_cfg(d, cfg) if not add else {}
                data["model"] = data.get("model") or (mod if add else cfg[len("ninfer-"):-len(".json")])
                if ctx:
                    data["args"] = ["--max-context", str(ctx)]
                if gpus:
                    data["gpu"] = [int(g) for g in gpus.split(",")]
                _ninfer_write_cfg(conf, d, cfg, data)
                _strata_write_info(conf, x=x, catalog=add)
                raise _Done()
            if x.kind == "vllm":  # no setup of its own: fetch the model, or note context and cards
                if add:
                    cfg = _vllm_add_model(conf, d, mod, ctx, gpus, x)
                else:
                    data = _ninfer_cfg(d, cfg)
                    args = [str(a) for a in (data.get("args") or [])]
                    keep, i = [], 0
                    while i < len(args):
                        if args[i] == "--max-model-len":
                            i += 2
                            continue
                        keep.append(args[i])
                        i += 1
                    data["args"] = keep + ["--max-model-len", str(ctx)]
                    if gpus:
                        data["gpu"] = [int(g) for g in gpus.split(",")]
                    _ninfer_write_cfg(conf, d, cfg, data)
                _strata_write_info(conf, x=x, catalog=add)
                raise _Done()
            sel = [int(g) for g in gpus.split(",")] if gpus else []
            old = set(nvidia_old_gpus()) & set(sel or nvidia_old_gpus())
            env = {}
            if x.kind == "maya":
                cmd = ["sh", "./setup.sh", "--setup", "--no-start", "--yes"] \
                    + (["--download-model", "--model", mod] if add else ["--model", _maya_model_id(conf, d, cfg)]) \
                    + ctx_arg
                if sel:
                    cmd += ["--gpus", gpus] if len(sel) > 1 else ["--gpu", gpus]
                if old:  # Volta and older: Maya builds with CUDA 12 for them
                    _strata_log(f"GPU {', '.join(map(str, sorted(old)))} ist älter als RTX 20: CUDA 12", x)
                    env = strata_cuda12_env(x)
                    cmd += _maya_cuda_args(env)
            else:
                family, model = (fam, mod) if add else _strata_family_model(conf, d, cfg)
                cmd = ["sh", "./setup.sh", "--setup", "--no-start", "--yes", "--model", model] + ctx_arg \
                    + (["--kv", kv] if ctx else []) + (["--family", family] if family else [])
                if sel:
                    old = old & set(sel)
                    if old and len(sel) > 1:  # a newer card is Main, the older ones help
                        cmd += ["--gpu-roles", strata_gpu_roles(sel, old)]
                    else:
                        cmd += ["--gpus", gpus] if "," in gpus else ["--gpu", gpus]
                    if old:  # Pascal/Volta: only Strata's CUDA 12 engine has code for them
                        cmd += ["--cuda", "12"]
                        _strata_log(f"GPU {', '.join(map(str, sorted(old)))} ist älter als RTX 20: CUDA-12-Engine", x)
                        env = strata_cuda12_env(x)
            path = _strata_work(d) / cfg if cfg else None
            try:
                before = json.loads(path.read_text()) if not add and x.kind == "strata" and path and path.is_file() else {}
            except (OSError, ValueError):
                before = {}
            _strata_run_job(conf, d, cmd, "Einrichtung", env, x=x, hours=10 if add else 3)
            if before:
                _strata_keep_cards(path, before, sel, x)
            _strata_write_info(conf, x=x, catalog=True)  # the new settings (and configuration) for the card

    except _Done:
        pass
    except (UpdateError, OSError, ValueError, KeyError) as e:
        res.update(ok=False, error=str(e))
        log(f"{x.label}: {act} failed: {e}")
    res["done_at"] = time.time()
    _strata_write_info(conf, res, x=x)


def _strata_keep_cards(path: Path, before: dict, sel: list, x: Optional["Ext"] = None) -> None:
    """After setup wrote a configuration anew (context, KV): the cards it ran on before. Some families' setup
    (Qwen4) saves only the main card, the gpu_roles stay, and Strata then ignores the roles ("gpu was edited by
    hand") and runs on one card. The roles (or the card list) of before are written back."""
    try:
        st = path.stat()
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return
    roles = before.get("gpu_roles") if isinstance(before.get("gpu_roles"), dict) else {}
    on = sorted(int(k) for k, v in roles.items() if str(k).isdigit() and v != "off")
    main = [int(k) for k, v in roles.items() if str(k).isdigit() and v == "main"]
    changed = False
    if roles and len(main) == 1 and (not sel or sorted(sel) == on):
        want = sorted(i for i in on if i != main[0]) + main
        if data.get("gpu") != want or data.get("gpu_roles") != roles or data.get("gpu_order") != "as_given":
            data.update(gpu_roles=roles, gpu=want, gpu_order="as_given", gpus_asked=True)
            changed = True
    else:
        want = sel if len(sel) > 1 else before.get("gpu") if not sel and isinstance(before.get("gpu"), list) else None
        if want and data.get("gpu") != want:
            data["gpu"], data["gpus_asked"] = list(want), True
            data.setdefault("layer_split", before.get("layer_split") or "auto")
            for k in ("gpu_roles", "gpu_order"):
                data.pop(k, None)
            changed = True
    if not changed:
        return
    tmp = path.with_suffix(".cards.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.chown(tmp, st.st_uid, st.st_gid)
        os.chmod(tmp, st.st_mode & 0o777)
        os.replace(tmp, path)
        _strata_log(f"Karten von {path.name} wiederhergestellt: GPU {', '.join(map(str, data['gpu']))}", x)
    except OSError as e:
        _strata_log(f"Karten von {path.name} nicht wiederhergestellt: {e}", x)


def _maya_cuda_args(env: dict) -> list:
    """Maya's own flags for the toolkit and host compiler that strata_cuda12_env found."""
    return (["--nvcc", env["STRATA_NVCC"]] if env.get("STRATA_NVCC") else []) \
        + (["--host-compiler", env["CUDAHOSTCXX"]] if env.get("CUDAHOSTCXX") else [])


STRATA_KVS = ("int8", "q4_0", "k8v4", "fp16")


CUDA12_DIR = Path("/usr/local/cuda-12.9")
CUDA12_RUN = "https://developer.download.nvidia.com/compute/cuda/12.9.1/local_installers/cuda_12.9.1_575.57.08_linux.run"
CUDA12_MAX_GCC = 14  # the newest GCC that CUDA 12.9 compiles with


def _strata_log(msg: str, x: Optional["Ext"] = None) -> None:
    log(f"{_cx(x).label}: {msg}")
    try:
        _cx(x).update_log.parent.mkdir(parents=True, exist_ok=True)
        with open(_cx(x).update_log, "a") as f:
            f.write(f"[myrmid] {msg}\n")
    except OSError:
        pass


def _cuda12_nvcc() -> Optional[Path]:
    """An installed CUDA 12.x toolkit's nvcc (the newest), or None."""
    for root in sorted(Path("/usr/local").glob("cuda-12.*"), key=lambda p: [int(x) for x in re.findall(r"\d+", p.name)],
                       reverse=True):
        if (root / "bin" / "nvcc").is_file() and (root / "nvvm" / "bin" / "cicc").is_file():
            return root / "bin" / "nvcc"
    return None


def _find_nvcc() -> Optional[Path]:
    """Any CUDA toolkit's nvcc the host (no root) can build with: PATH, /usr/local/cuda, /usr/local/cuda-*."""
    found = shutil.which("nvcc")
    if found:
        return Path(found)
    for root in [Path("/usr/local/cuda")] + sorted(Path("/usr/local").glob("cuda-*"), reverse=True):
        if (root / "bin" / "nvcc").is_file():
            return root / "bin" / "nvcc"
    return None


def _cuda12_install() -> Path:
    """Fetches CUDA 12.9 and unpacks only the toolkit to /usr/local/cuda-12.9 (root only). NVIDIA's installer is
    not run: on Ubuntu 26.04 it misses libxml2.so.2; the driver is left alone."""
    import shutil
    import tempfile
    import urllib.request

    cache = Path("/var/cache/myrmid")
    cache.mkdir(parents=True, exist_ok=True)
    free = min(shutil.disk_usage(cache).free, shutil.disk_usage("/usr/local").free) / 2**30
    if free < 16:
        raise UpdateError(f"für das CUDA-12-Toolkit fehlt Platz: {free:.0f} GB frei, nötig sind etwa 16 GB")
    run = cache / CUDA12_RUN.rsplit("/", 1)[1]
    if not run.is_file() or run.stat().st_size < 5 * 2**30:
        _strata_log(f"lade das CUDA 12.9 Toolkit (5,5 GB) von {CUDA12_RUN}")
        part = run.with_suffix(".part")
        with urllib.request.urlopen(CUDA12_RUN, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.replace(run)
    tmp = Path(tempfile.mkdtemp(prefix="cuda12-", dir=cache))
    try:
        _strata_log("entpacke das Toolkit nach /usr/local/cuda-12.9 (ohne NVIDIA-Installer, der Treiber bleibt)")
        r = subprocess.run(["sh", str(run), "--noexec", "--target", str(tmp)], capture_output=True, text=True)
        if r.returncode or not (tmp / "builds").is_dir():
            raise UpdateError(f"CUDA-Runfile ließ sich nicht entpacken: {(r.stderr or r.stdout).strip()[-300:]}")
        CUDA12_DIR.mkdir(parents=True, exist_ok=True)
        for b in sorted((tmp / "builds").iterdir()):
            if b.is_dir():
                subprocess.run(["cp", "-a", f"{b}/.", f"{CUDA12_DIR}/"], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    run.unlink(missing_ok=True)
    nvcc = _cuda12_nvcc()
    if not nvcc:
        raise UpdateError("CUDA 12.9 entpackt, aber nvcc oder cicc fehlt in /usr/local/cuda-12.9")
    return nvcc


def _cuda12_glibc_fix(nvcc: Path) -> None:
    """glibc 2.41 and newer (Ubuntu 26.04) declares sinpi, cospi and rsqrt noexcept; CUDA 12.x's header does not,
    so nvcc fails ("exception specification is incompatible"). The six declarations get noexcept too (once)."""
    sys_h = Path("/usr/include/x86_64-linux-gnu/bits/mathcalls.h")
    try:
        if "cospi" not in sys_h.read_text(errors="replace"):
            return  # an older glibc: nothing to match
    except OSError:
        return
    h = nvcc.resolve().parent.parent / "targets" / "x86_64-linux" / "include" / "crt" / "math_functions.h"
    try:
        text = h.read_text()
    except OSError:
        return
    new, n = re.subn(r"\b(sinpi|cospi|rsqrt|sinpif|cospif|rsqrtf)\((double|float) x\);", r"\1(\2 x) noexcept (true);", text)
    if n:
        orig = h.with_name(h.name + ".orig")
        if not orig.exists():
            orig.write_text(text)
        h.write_text(new)
        _strata_log(f"CUDA-12-Header an die neue glibc angepasst ({n} Deklarationen, Sicherung {orig.name})")


def _cuda12_host_cxx() -> Optional[str]:
    """A g++ that CUDA 12.9 takes: None if the default one is new enough to be fine, else g++-14 (installed if
    missing)."""
    try:
        major = int(subprocess.run(["gcc", "-dumpversion"], capture_output=True, text=True).stdout.split(".")[0])
    except (OSError, ValueError):
        major = 0
    if major and major <= CUDA12_MAX_GCC:
        return None
    for v in range(CUDA12_MAX_GCC, 10, -1):
        if Path(f"/usr/bin/g++-{v}").is_file():
            return f"/usr/bin/g++-{v}"
    _strata_log(f"GCC {major} ist für CUDA 12 zu neu: installiere gcc-{CUDA12_MAX_GCC}")
    r = subprocess.run(["apt-get", "install", "-y", f"gcc-{CUDA12_MAX_GCC}", f"g++-{CUDA12_MAX_GCC}"],
                       capture_output=True, text=True, env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"})
    if r.returncode or not Path(f"/usr/bin/g++-{CUDA12_MAX_GCC}").is_file():
        raise UpdateError(f"gcc-{CUDA12_MAX_GCC} ließ sich nicht installieren: {(r.stderr or r.stdout).strip()[-300:]}")
    return f"/usr/bin/g++-{CUDA12_MAX_GCC}"


def strata_cuda12_env(x: Optional["Ext"] = None) -> dict:
    """What Strata's setup needs for its CUDA 12 engine (Pascal/Volta, root only): the toolkit (fetched if missing),
    patched for a new glibc, and a host compiler it takes."""
    nvcc = _cuda12_nvcc() or _cuda12_install()
    _cuda12_glibc_fix(nvcc)
    env = {"STRATA_NVCC": str(nvcc)}
    cxx = _cuda12_host_cxx()
    if cxx:
        env.update(CUDAHOSTCXX=cxx, NVCC_CCBIN=cxx)
    _strata_log(f"CUDA-12-Engine: {nvcc}" + (f", Host-Compiler {cxx}" if cxx else ""))
    return env


def strata_gpu_roles(gpus: list[int], old: set[int]) -> str:
    """--gpu-roles for a selection with older cards: Main is a newer card (the biggest, else the first); older ones
    only help, since the CUDA 12 engine is experimental and Main does the last steps of every answer."""
    new = [g for g in gpus if g not in old] or gpus
    vram = {}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15)
        for line in r.stdout.splitlines():
            i, m = (x.strip() for x in line.split(","))
            vram[int(i)] = int(float(m))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    main = max(new, key=lambda g: (vram.get(g, 0), -g))
    return ",".join(f"{g}={'main' if g == main else 'helper'}" for g in gpus)


def _strata_kill_strays(x: Optional["Ext"] = None) -> None:
    """Servers of the engine that the unit does not know of (started by hand): Strata's setup refuses its update feed
    while one runs."""
    for _ in range(3):
        pid = strata_pid(0, x)
        if not pid:
            return
        _strata_log(f"beende einen weiteren {_cx(x).label}-Server (PID {pid})", x)
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
        for _ in range(45):
            if not Path(f"/proc/{pid}").exists():
                break
            time.sleep(1)
        else:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_PROG_PHASES = (  # what a log line says about the step (first match wins; later lines override earlier)
    ("v100_build.sh", "Bau"), ("bauwerkzeuge", "Bauwerkzeuge"), ("cuda 12", "CUDA 12.9"), ("cuda-12", "CUDA 12.9"),
    ("download-model.sh", "Download des Modells"), ("hf download", "Download des Modells"),
    ("huggingface", "Download des Modells"), ("git clone", "Klonen"), ("hole ", "Klonen"), ("pip install", "Pakete"),
    ("uv pip", "Pakete"), ("setup.sh", "Einrichtung"), ("cmake", "Bau"), ("ninja", "Bau"))
_PROG_NINJA = re.compile(r"^\[(\d+)/(\d+)\]")
_PROG_CMAKE = re.compile(r"^\[\s*(\d{1,3})%\]")
_PROG_PCT = re.compile(r"(\d{1,3}(?:[.,]\d+)?)\s?%")
# curl's meter without a terminal: "% Total  % Received ..." columns, the first is the percentage
_PROG_CURL = re.compile(r"^(\d{1,3})\s+[\d.]+[kMGT]?\s+(\d{1,3})\s+[\d.]+[kMGT]?\s+\d+\s+\d+\s+[\d.]+[kMGT]?\s+\d")
_PROG_ETA = re.compile(r"\bETA[: ]+([0-9hms:]+)", re.I)


def _log_tail(path: Path, size: int = 24576, since: float = 0) -> list[str]:
    """A log's last lines (progress bars split at \\r, colours removed); none if it is older than since."""
    try:
        if since and path.stat().st_mtime < since:
            return []
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - size))
            text = f.read().decode(errors="replace")
    except OSError:
        return []
    return [ln.strip() for ln in _ANSI_RE.sub("", text).replace("\r", "\n").splitlines() if ln.strip()]


def ext_progress(lines: list[str], started: float = 0) -> dict:
    """What an engine's install, update or model download is doing, from its log: the step, a percentage
    where the tools print one (ninja [n/m], cmake [ n%], curl, aria2c, pip ...), the last lines."""
    phase, pct, eta = "", None, ""
    for ln in lines:
        low = ln.lower()
        if ln.startswith(("[myrmid]", "===", "==>", "Hole ")) or "installiere" in low:
            for key, name in _PROG_PHASES:
                if key in low:
                    phase, pct, eta = name, None, ""
                    break
        m = _PROG_NINJA.match(ln)
        if m and int(m.group(2)):
            pct, phase = 100 * int(m.group(1)) / int(m.group(2)), phase or "Bau"
            continue
        m = _PROG_CMAKE.match(ln)
        if m:
            pct, phase = float(m.group(1)), phase or "Bau"
            continue
        m = _PROG_CURL.match(ln)
        if m and phase in ("Download des Modells", ""):
            pct, phase, eta = float(m.group(1)), phase or "Download des Modells", ""
            parts = ln.split()
            if len(parts) >= 11 and re.match(r"^[\d:-]+$", parts[10]):
                eta = parts[10]  # curl's "Time Left"
            continue
        m = _PROG_PCT.search(ln)
        if m and phase in ("Download des Modells", "Pakete", "Klonen", "Einrichtung", ""):
            try:
                v = float(m.group(1).replace(",", "."))
            except ValueError:
                v = -1
            if 0 <= v <= 100:
                pct = v
                e = _PROG_ETA.search(ln)
                eta = e.group(1) if e else ""
    return {"phase": phase, "pct": None if pct is None else round(pct, 1), "eta": eta,
            "elapsed": int(time.time() - started) if started else 0,
            "last": (lines[-1] if lines else "")[:240], "tail": [ln[:300] for ln in lines[-14:]]}


def _unit_started(unit: str) -> tuple[str, float]:
    """A unit's state and since when (wall clock) it runs."""
    try:
        out = subprocess.run(["systemctl", "show", "-p", "ActiveState", "-p", "ExecMainStartTimestampMonotonic",
                              unit], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "", 0.0
    kv = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
    try:
        mono = int(kv.get("ExecMainStartTimestampMonotonic") or 0) / 1e6
    except ValueError:
        mono = 0
    return kv.get("ActiveState", ""), (time.time() - (time.monotonic() - mono)) if mono else 0.0


def _strata_run_job(conf: dict, d: Path, cmd: list[str], what: str, env: Optional[dict] = None, x: Optional["Ext"] = None,
                    hours: float = 3) -> None:
    """Runs one of the engine's scripts as its user (root only): the engine stops meanwhile and starts again if it ran."""
    x = _cx(x)
    was = strata_state(0, x) in ("active", "activating")
    if was:
        _systemctl("stop", x.unit)
    _strata_kill_strays(x)
    x.update_log.parent.mkdir(parents=True, exist_ok=True)
    log(f"{x.label}: {' '.join(cmd)} in {d} (as {conf['user']}; log {x.update_log})")
    with open(_cx(x).update_log, "a") as out:
        out.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)} ===\n")
        out.flush()
        try:
            r = _run_as(conf["user"], cmd, cwd=d, env={**_strata_user_env(conf), **(env or {})},
                        stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, timeout=hours * 3600)
            code = r.returncode
        except subprocess.TimeoutExpired:
            code = -1
    if was:
        _systemctl("start", _cx(x).unit)
    if code:
        try:
            last = [ln for ln in x.update_log.read_text(errors="replace").strip().splitlines() if ln.strip()][-3:]
        except OSError:
            last = []
        raise UpdateError(f"{what} endete mit Code {code}" + (": " + " / ".join(ln.strip() for ln in last) if last else ""))


def _strata_family_model(conf: dict, d: Path, cfg: str) -> tuple[str, str]:
    """setup.sh's --family and --model of a configuration: its model_name is the family's name + "-" + the model
    (qwen3.8-flash-next-iq3_s, qwen4-35b-a3b-ultra); families and their model keys come from Strata's own setup.py,
    every *_FAMILIES table of it. The model goes back in setup's own spelling (IQ3_S, but Qwen4's "Ultra")."""
    try:
        name = str(json.loads((_strata_work(d) / cfg).read_text()).get("model_name") or "")
    except (OSError, ValueError, AttributeError):
        name = ""
    fams: dict = {"qwen3.8-flash-next": ("qwen", [])}
    try:
        code = ("import json, setup\n"
                "tabs = ['FAMILIES'] + sorted(n for n in dir(setup) if n.endswith('_FAMILIES') and not n.startswith('_'))\n"
                "out = {}\n"
                "for tab in tabs:\n"
                "    t = getattr(setup, tab, None)\n"
                "    if not isinstance(t, dict):\n"
                "        continue\n"
                "    for k, v in t.items():\n"
                "        if isinstance(v, dict) and v.get('name') and k not in out:\n"
                "            out[k] = {'name': v['name'], 'models': list(v.get('models') or [])}\n"
                "print(json.dumps(out))\n")
        r = _run_as(conf["user"], [str(_strata_work(d) / ".venv" / "bin" / "python"), "-c", code],
                    cwd=_strata_work(d), env=_strata_user_env(conf), capture_output=True, text=True, timeout=60)
        got = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {}
        fams = {v["name"]: (k, v.get("models") or []) for k, v in got.items()} or fams
    except (OSError, ValueError, IndexError, KeyError, TypeError, subprocess.TimeoutExpired):
        pass

    def spelled(rest: str, models: list) -> str:
        return next((m for m in models if str(m).lower() == rest.lower()), rest.upper())

    stem = cfg[len("strata-"):-len(".json")] if cfg.startswith("strata-") and cfg.endswith(".json") else ""
    for probe in (name, stem):  # model_name, else the file name (strata-qwen4-35b-a3b-ultra.json)
        for fname in sorted(fams, key=len, reverse=True):  # the longest name that fits: -coder before the base
            if probe.lower().startswith(fname.lower() + "-"):
                key, models = fams[fname]
                return key, spelled(probe[len(fname) + 1:], models)
    # neither names a family: the file name says the model (strata-iq3_s.json); the family stays setup's default
    return "", stem.upper()


def _strata_config_settings(d: Path, x: Optional["Ext"] = None) -> dict:
    """{config: {"context": n, "kv": ...}} as far as the configuration's engine arguments say."""
    out = {}
    for name in _strata_configs(d):
        try:
            args = [str(x) for x in (json.loads((_strata_work(d) / name).read_text()).get("args") or [])]
        except (OSError, ValueError, AttributeError):
            continue
        st = {}
        try:
            cuda = json.loads((_strata_work(d) / name).read_text()).get("cuda")
            if cuda:
                st["cuda"] = int(cuda)
        except (OSError, ValueError, AttributeError, TypeError):
            pass
        for i, x in enumerate(args[:-1]):
            if x in ("--ctx", "--context", "-c", "--ctx-size", "--max-context", "--max-model-len") \
                    and args[i + 1].isdigit():
                st["context"] = int(args[i + 1])
            elif x in ("--kv", "--kv-type", "--kv-cache") and args[i + 1] in STRATA_KVS:
                st["kv"] = args[i + 1]
        if st.get("context") or st.get("kv"):
            st.setdefault("kv", "int8")
        if st:  # Strata writes --kv only above 8K context; its default is int8
            out[name] = st
    return out






def _strata_find_dir() -> Optional[Path]:
    x = _cx()
    names = list(x.dir_names or (x.key,))
    for p in [q for n in names for q in sorted(Path("/home").glob(f"*/{n}"))] + [Path(f"/opt/{x.key}"), Path(f"/root/{x.key}")]:
        # the right project: Maya has maya.py, PolyStrata polystrata.py, Strata neither
        marks = {"maya": "maya.py", "polystrata": "polystrata.py"}
        if _is_strata_dir(p) and (x.key not in marks or (p / marks[x.key]).is_file()) \
                and (x.key != "strata" or not any((p / m).is_file() for m in marks.values())):
            return p
    return None


def _strata_old_unit_env(unit: Path) -> list[str]:
    """Environment= and EnvironmentFile= of an existing strata.service (e.g. STRATA_UV=1, ~/.strata.env)."""
    try:
        lines = unit.read_text().splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("EnvironmentFile="):
            out.append("EnvironmentFile=-" + s.split("=", 1)[1].lstrip("-"))
        elif s.startswith("Environment=") and not s.startswith("Environment=PATH="):
            out.append(s)
    return out


def strata_unit_text(conf: dict, extra_env: list[str], x: Optional["Ext"] = None) -> str:
    import pwd

    home = pwd.getpwnam(conf["user"]).pw_dir
    env_lines = "\n".join(extra_env)
    return f"""[Unit]
Description=MyrmidLM: {_cx(x).label} engine (started and stopped by myrmid-host, not at boot)
After=network-online.target

[Service]
Type=simple
User={conf['user']}
WorkingDirectory={conf['dir']}
Environment=PATH={home}/.local/bin:/usr/local/bin:/usr/bin:/bin
{env_lines + chr(10) if env_lines else ''}# Written per start by the host (config, port, key): it comes last, so it wins
EnvironmentFile={_cx(x).env}
{_cx(x).exec_line}
Restart=on-failure
RestartSec=30
TimeoutStartSec=300
TimeoutStopSec=90
LimitMEMLOCK=infinity
StandardOutput=append:{_cx(x).log}
StandardError=inherit
"""


def strata_setup(args, x: Optional["Ext"] = None) -> None:
    import pwd

    x = _cx(x)
    d = Path(args.dir).expanduser().resolve() if args.dir else _strata_find_dir()
    if not d or not _is_strata_dir(d):
        die(f"{x.label}-Ordner nicht gefunden (mit serve/server.py): --dir /home/<user>/{x.key} angeben")
    user = args.user or pwd.getpwuid(d.stat().st_uid).pw_name
    if user == "root":
        die(f"{x.label} soll nicht als root laufen: --user <name> angeben")
    py = _strata_work(d) / ".venv" / "bin" / "python"
    if x.kind == "ninfer":
        if not list((d / "build-v100").glob("**/ninfer-serve")):
            die(f"ninfer ist in {d} noch nicht gebaut: sudo myrmid ninfer install --user {user}")
    elif x.kind == "vllm":
        if not (d / ".venv" / "bin" / "vllm").is_file():
            die(f"vLLM ist in {d} noch nicht installiert: sudo myrmid vllm install --user {user}")
    elif not py.exists() and not (d / ".venv" / "bin" / "python").exists():
        die(f"{py} fehlt: {x.label} einmal mit ./setup.sh einrichten")
    old = UNIT_DIR / f"{x.key}.service"
    extra = _strata_old_unit_env(old)
    if x.kind == "strata" and not any(e.startswith("Environment=STRATA_UV=") for e in extra) and (d / "uv.lock").exists():
        extra.append("Environment=STRATA_UV=1")
    conf = {"dir": str(d), "user": user, "python": str(py),
            "env": {e.split("=", 2)[1]: e.split("=", 2)[2] for e in extra
                    if e.startswith("Environment=") and e.count("=") >= 2}}
    x.conf.parent.mkdir(parents=True, exist_ok=True)
    x.conf.write_text(json.dumps(conf, indent=1) + "\n")
    os.chmod(x.conf, 0o644)
    (UNIT_DIR / x.unit).write_text(strata_unit_text(conf, extra, x))
    (UNIT_DIR / f"myrmid-{x.key}-request.path").write_text(x.request_path_text)
    (UNIT_DIR / f"myrmid-{x.key}-request.service").write_text(x.request_service_text)
    x.log.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(x.log.parent, 0o755)
    if Path("/etc/logrotate.d").is_dir():
        Path(f"/etc/logrotate.d/myrmid-{x.key}").write_text(x.logrotate_text)
    _systemctl("daemon-reload")
    _systemctl("enable", "--now", f"myrmid-{x.key}-request.path")
    print(f"{x.label} eingebunden: {d} (läuft als {user})")
    if old.exists() and not args.keep_old:
        _systemctl("disable", "--now", old.name)
        print(f"Der alte {old.name} ist gestoppt und startet nicht mehr beim Booten "
              f"(Datei bleibt; löschen mit: sudo rm -r /etc/systemd/system/{old.name}*)")
    Path(RUN_DIR).mkdir(parents=True, exist_ok=True)
    _strata_write_info(conf, x=x)
    cfgs = _strata_configs(d, x)
    print(f"Konfigurationen: {', '.join(cfgs) or f'keine {x.cfg_prefix}*.json gefunden'}")
    print(f"Protokoll: {x.log}")
    print(f"Im Dashboard des Masters: Host-Karte → Engine „{x.label}“ wählen, Konfiguration wählen, Laden.")


def strata_install(args, x: Optional["Ext"] = None) -> None:
    """Clones the engine into the user's home, runs its setup.sh as that user
    (model, storage, engine: its questions are answered in the terminal)
    without starting it, then takes it into MyrmidLM (strata_setup)."""
    import pwd
    import shutil

    x = _cx(x)
    user = args.user or os.environ.get("SUDO_USER") or ""
    if not user or user == "root":
        die(f"Für welchen Benutzer? sudo myrmid {x.key} install --user <name> ({x.label} läuft nicht als root)")
    try:
        pw = pwd.getpwnam(user)
    except KeyError:
        die(f"Benutzer {user} gibt es nicht")
    d = Path(args.dir).expanduser() if args.dir else Path(pw.pw_dir) / x.key
    uenv = _strata_user_env({"user": user})

    def as_user(cmd: list[str], cwd: Path) -> int:
        return _run_as(user, cmd, cwd=cwd, env=uenv).returncode

    if x.kind == "vllm":  # nothing to clone: a folder of the user's for the venv and the configurations
        if d.exists() and any(p for p in d.iterdir() if p.name != ".venv" and not x.cfg_re.match(p.name)):
            die(f"{d} gibt es schon und ist kein vLLM-Ordner: anderen Ordner mit --dir angeben")
        if as_user(["mkdir", "-p", str(d)], Path(pw.pw_dir)):
            die(f"{d} lässt sich als {user} nicht anlegen")
    elif _is_strata_dir(d):
        print(f"{x.label} ist schon in {d}: Klonen übersprungen")
    else:
        if d.exists() and any(d.iterdir()):
            die(f"{d} gibt es schon und ist kein {x.label}-Ordner: anderen Ordner mit --dir angeben")
        if not shutil.which("git"):
            print("git fehlt, wird installiert ...")
            if not shutil.which("apt-get") or subprocess.run(["apt-get", "install", "-y", "git"]).returncode:
                die("git konnte nicht installiert werden: bitte von Hand installieren")
        d.parent.mkdir(parents=True, exist_ok=True)
        print(f"Hole {x.label} nach {d} ...")
        if as_user(["git", "clone", x.repo, str(d)], d.parent):
            die("git clone ist fehlgeschlagen")
    if not args.no_setup and x.kind == "ninfer":
        # no setup.sh: build for the V100, fetch the model, note it as ninfer-<model>.json
        conf0 = {"dir": str(d), "user": user}
        model = getattr(args, "model", None) or x.default_model
        if model not in x.models:
            die(f"unbekanntes Modell {model}: {', '.join(x.models)}")
        print(f"\nninfer bauen (CUDA 12.9 für die Tesla V100, 20 bis 60 Minuten) und {model} laden ({x.size}) ...\n")
        try:
            _ninfer_build(conf0, d, x)
            if not (d / f"ninfer-{model}.json").is_file():
                _strata_run_job(conf0, d, ["bash", "scripts/download-model.sh", model], f"Download {model}", x=x,
                                hours=10)
                data = {"model": model}
                if getattr(args, "context", None):
                    data["args"] = ["--max-context", str(args.context)]
                _ninfer_write_cfg(conf0, d, f"ninfer-{model}.json", data)
        except UpdateError as e:
            die(f"ninfer: {e} (Protokoll: {x.update_log})")
    elif not args.no_setup and x.kind == "vllm":
        # no setup.sh: vLLM into a venv, fetch the model, note it as vllm-<name>.json
        conf0 = {"dir": str(d), "user": user}
        model = getattr(args, "model", None) or x.default_model
        print(f"\nvLLM installieren (≈10 GB, 5 bis 20 Minuten) und {model} laden ...\n")
        try:
            _vllm_build(conf0, d, x)
            cfg = _vllm_resolve(model)[0]
            if not (d / cfg).is_file():
                _vllm_add_model(conf0, d, model, getattr(args, "context", None) or 0, "", x)
        except UpdateError as e:
            die(f"vLLM: {e} (Protokoll: {x.update_log})")
    elif not args.no_setup:
        size = x.size
        print(f"\n{x.label}-Einrichtung (setup.sh, als {user}): Modell, Speicherort und Einstellungen wählen. "
              f"Das Modell wird heruntergeladen ({size}); {x.label} startet danach nicht, das macht MyrmidLM.\n")
        extra = list(args.setup_args or [])
        env = {}
        if x.kind == "maya" and nvidia_old_gpus():  # Volta and older: Maya builds with CUDA 12 for them
            env = strata_cuda12_env(x)
            extra = _maya_cuda_args(env) + extra
        if getattr(args, "model", None):  # from the dashboard: no questions (--yes), the choices given
            fam, _, mod = args.model.rpartition(":")  # PolyStrata: family:model
            extra = ["--yes", "--model", mod] + (["--family", fam] if fam else []) \
                + (["--download-model"] if x.kind == "maya" else []) \
                + (["--context", str(args.context)] if args.context else []) \
                + (["--kv", args.kv] if args.kv and x.has_kv else []) + extra
        if not getattr(args, "model", None):
            code = _run_as(user, ["sh", "./setup.sh", "--no-start", *extra], cwd=d, env={**uenv, **env}).returncode
        else:
            code = _run_as(user, ["sh", "./setup.sh", "--no-start", *extra], cwd=d, env={**uenv, **env},
                           stdin=subprocess.DEVNULL).returncode
        if code:
            die(f"setup.sh endete mit Code {code}. Danach erneut: sudo myrmid {x.key} install --user {user}")
    if not _strata_configs(d, x):
        die(f"In {d} gibt es noch keine {x.cfg_prefix}*.json (kein Modell eingerichtet): "
            f"sudo myrmid {x.key} install --user {user} erneut ausführen")
    args.dir, args.user = str(d), user
    print()
    strata_setup(args, x)


def cmd_strata(args, x: Optional["Ext"] = None) -> None:
    x = EXTS.get(getattr(args, "engine_key", "") or "") or _cx(x)
    _EXT_CUR[0] = x  # root's helpers below work on this engine
    if args.what == "status":
        conf, info = strata_conf(x), strata_info(x)
        if not conf:
            print(f"{x.label} ist nicht eingerichtet (sudo myrmid {x.key} setup)")
            return
        print(f"Ordner:   {conf['dir']} (Benutzer {conf['user']})")
        print(f"Dienst:   {x.unit}: {strata_state(0, x)}")
        if not info:
            print(f"Antwort:  {x.info} fehlt (der Host fragt sie an; prüfen: "
                  f"systemctl status myrmid-{x.key}-request.path)")
        print(f"Version:  {info.get('version') or '?'}")
        print(f"Konfig.:  {', '.join(info.get('configs') or []) or '?'}")
        local = _strata_configs(Path(conf["dir"]), x)
        if local != (info.get("configs") or []):
            print(f"Im Ordner: {', '.join(local) or f'keine {x.cfg_prefix}*.json'} (Ordner {_strata_work(Path(conf['dir']))})")
        r = info.get("result") or {}
        if r:
            print(f"Zuletzt:  {r.get('action')} " + ("ok" if r.get("ok") else f"Fehler: {r.get('error')}"))
        return
    if os.geteuid() != 0:
        die(f"Das braucht root: sudo myrmid {x.key} " + args.what)
    if args.what == "setup":
        strata_setup(args, x)
    elif args.what == "install":
        strata_install(args, x)
    elif args.what == "apply-request":
        strata_apply_request(x)


class HostAgent:
    """Loads the model the master assigned and keeps it running: on all of
    this PC's GPUs, or (slot) on one of them, when each GPU has its own model."""

    def __init__(self, args, key: str, slot: Optional[int] = None, gpu: Optional["Device"] = None,
                 ram_limit_gb: Optional[float] = None, stats: Optional["SystemStats"] = None,
                 group: Optional[list] = None):
        import threading

        self.args, self.key = args, key
        self.slot, self.gpu, self.ram_limit_gb = slot, gpu, ram_limit_gb
        # the GPUs this model may use: one (per GPU), several (a group), or all of the PC's (empty)
        self.group: list = list(group) if group else ([gpu] if gpu else [])
        tag = "grp" if group else "gpu"
        self.models_dir = Path(args.models_dir).expanduser()
        self.lock = threading.RLock()
        self.pc_id = host_id(args.port)
        self.id = self.pc_id if slot is None else f"{self.pc_id}-{tag}{slot}"
        self.path = "" if slot is None else f"/{tag}{slot}"  # prefix on the control and API ports
        self.api_port = HOST_INTERNAL_PORT + (slot or 0)  # llama-server, on 127.0.0.1
        self.state_file = HOST_STATE if slot is None else CONFIG_DIR / f"host-{tag}{slot}.json"
        # Saved configurations (dashboard, and before every autotune): restorable.
        self.snap_file = CONFIG_DIR / ("snapshots.json" if slot is None else f"snapshots-{tag}{slot}.json")
        self.rollback: dict = {}  # after an autotune: back to the snapshot if it keeps crashing
        self.event = ""  # something the host did on its own, shown in the card
        self.closed = False  # replaced by another layout
        self.node: Optional["HostNode"] = None
        self.state, self.error = "idle", ""
        self.assignment: Optional[dict] = None  # model, name, role, ctx
        self.proc: Optional[subprocess.Popen] = None
        self.model_path: Optional[Path] = None
        self.ctx: Optional[int] = None
        self.estimate_tps: Optional[float] = None
        self.note = ""  # e.g. the context was shortened to fit
        self.tail: list = []  # last lines of the running llama-server
        self.mem_cut = 0  # it ran out of GPU memory while serving: start that many steps smaller
        self.download: Optional[dict] = None  # files being fetched, for the progress
        self.job = 0  # a newer assignment makes older jobs stop
        self.restarts = 0
        self.tune_job: dict = {}
        self.paths: dict[str, str] = {}  # assigned model -> file, so a restart needs no lookup
        self.mac, self.bcast = "", ""
        self.stats = stats or SystemStats(probe(bench=False))

    @property
    def label(self) -> str:
        return "Host" if self.slot is None else f"Host GPU {self.slot}"

    # State -------------------------------------------------------------------

    def _set(self, state: str, error: str = "") -> None:
        with self.lock:
            self.state, self.error = state, error
        log(f"{self.label}: {state}{': ' + error if error else ''}")

    def _save(self) -> None:
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps({"assignment": self.assignment, "paths": self.paths}))
        except OSError as e:
            log(f"{self.label}: could not save the assignment ({e})")

    def saved(self) -> dict:
        try:
            d = json.loads(self.state_file.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def restore(self, inherit: Optional[dict] = None) -> None:
        """Loads the last assignment again after a restart, without the master.
        inherit: what the previous layout's first host ran (switching layouts
        keeps that model running on the new first host)."""
        own = self.saved()
        saved = inherit if inherit and inherit.get("assignment") else own
        a, self.paths = saved.get("assignment"), {**(own.get("paths") or {}), **(saved.get("paths") or {})}
        if a and a.get("model"):
            log(f"{self.label}: loading the last assigned model again ({a['model']})")
            self.assign(a)

    def budget_mb(self) -> int:
        local, _ = memory_budget(False)
        return local

    def _metrics(self) -> dict:
        import urllib.request

        out: dict = {}
        if not self.proc or self.proc.poll() is not None:
            return out
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{self.api_port}/metrics",
                                         headers={"Authorization": f"Bearer {self.key}"})
            with urllib.request.urlopen(req, timeout=2) as r:
                text = r.read().decode()
            if text.lstrip().startswith("{"):
                # Strata, Maya, PolyStrata: their JSON (the Monitor tab's), with the expert cache per request
                d = json.loads(text)
                live = d.get("live") or {}
                busy = live.get("running")
                if busy is None:
                    busy = 1 if live.get("state") in ("reading", "generating") else 0
                out["requests_processing"] = busy
                out["requests_deferred"] = int(live.get("waiting") or live.get("queued") or 0)
                hits = [[round(float(q["time"]), 1), q.get("hit_rate"), q.get("pcie_share")]
                        for q in (d.get("requests") or []) if q.get("time") and q.get("hit_rate") is not None]
                if hits:
                    out["expert_hits"] = hits
                    out["expert_hit_avg"] = round(sum(h[1] for h in hits) / len(hits), 4)
            else:
                for line in text.splitlines():
                    if line.startswith("llamacpp:") and " " in line:
                        k, _, v = line.rpartition(" ")
                        out[k.replace("llamacpp:", "")] = _num(v)
                    elif line.split("{")[0].split(" ")[0] in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
                        # vLLM's Prometheus gauges, one line per engine: summed
                        k = "requests_processing" if "running" in line.split("{")[0] else "requests_deferred"
                        out[k] = (out.get(k) or 0) + int(float(line.rpartition(" ")[2]))
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return out

    def _progress(self) -> Optional[dict]:
        d = self.download
        if not d:
            return None
        done = 0
        files = list(d["files"]) + ([d["mmproj"]] if d.get("mmproj") else [])
        for f in files:
            dest = Path(d["dir"]) / Path(f["file"]).name
            part = dest.with_suffix(dest.suffix + ".part")
            try:  # a file can be renamed from .part between the two looks
                done += dest.stat().st_size if dest.exists() else part.stat().st_size if part.exists() else 0
            except OSError:
                pass
        now = time.time()
        prev = d.get("_last")
        if prev and now - prev[0] >= 2:
            d["_rate"] = max(0.0, (done - prev[1]) / (now - prev[0]) / 2**20)
        if not prev or now - prev[0] >= 2:
            d["_last"] = (now, done)
        return {"name": d["name"], "total_mb": d["size_mb"], "done_mb": done // 2**20,
                "mb_s": round(d.get("_rate", 0.0), 1), "files": len(files)}

    def status(self) -> dict:
        node = self.node
        with self.lock:
            name = socket.gethostname() if self.slot is None else \
                f"{socket.gethostname()} · {'Gruppe' if self.path.startswith('/grp') else 'GPU'} {self.slot + (1 if self.path.startswith('/grp') else 0)}"
            st = {"id": self.id, "host": socket.gethostname(), "name": name, "v": 1, "state": self.state,
                  "error": self.error, "pc": self.pc_id, "path": self.path, "slot": self.slot,
                  "gpu": " + ".join(f"{g.name} {g.description}" for g in self.group) if self.group else None,
                  "group": [g.name for g in self.group] if self.slot is not None else None,
                  # its cards as nvidia-smi numbers them (the stats are in that order)
                  "nv_index": [int(i) for i in self._strata_fixed().split(",")]
                  if self.slot is not None and self._strata_fixed() else None,
                  "assignment": self.assignment, "model": self.model_path.stem if self.model_path else None,
                  "ctx": self.ctx, "estimate_tps": self.estimate_tps, "api_port": self.args.api_port,
                  "note": self.note if self.state == "ready" else "",
                  "progress": self._progress() if self.state == "downloading" else None,
                  "mac": self.mac, "bcast": self.bcast,
                  "can_sleep": os.geteuid() == 0 or Path("/etc/systemd/system/myrmid-suspend.path").exists(),
                  "switchable": can_switch_role(), "keyed": True, "release": own_version(),
                  "tune_job": self.tune_job or None,
                  "tuned": (tune_lookup(str(self.model_path), self.path) or None) if self.model_path else None,
                  "snapshots": [{k: x.get(k) for k in ("id", "name", "at", "auto", "summary")}
                                for x in self.snapshots()],
                  "rollback": bool(self.rollback),
                  "update": update_brief(),
                  "engine": (self.assignment or {}).get("engine") or "llama",
                  "spec_info": getattr(self, "spec_info", {}) or {}}
            if self.event:
                st["note"] = (st["note"] + " " if st["note"] else "") + self.event
        # Strata and Maya serve llama.cpp's /metrics too (running and waiting requests)
        st["metrics"] = self._metrics()
        st["stats"] = self.stats.sample()
        if self.stats.nvidia_error:
            st["nvidia_error"] = self.stats.nvidia_error
        job = getattr(self, "ext_job", None)
        if job and job[1] in ("update", "add-model", "reconfigure"):
            jx, action, at = job
            st["ext_progress"] = {"engine": jx.key, "label": jx.label, "action": action,
                                  **ext_progress(_log_tail(jx.update_log, since=at - 5), at)}
        for x in EXTS.values():
            if not strata_conf(x) and self.slot in (None, 0) and has_nvidia():
                st[f"{x.key}_install"] = self._strata_install_info(x)
            if strata_conf(x) and (self.slot is None or self.group):
                info = strata_info(x)
                asked = getattr(self, "ext_asked", {})
                if not info and time.time() - asked.get(x.key, 0) > 60:
                    asked[x.key] = time.time()  # after a reboot /run is empty: root lists the configurations
                    self.ext_asked = asked
                    try:
                        strata_request("info", x)
                    except OSError:
                        pass
                st[x.key] = {"configs": info.get("configs") or [], "version": info.get("version") or "",
                             "config_gpus": info.get("config_gpus") or {},
                             "config_roles": info.get("config_roles") or {},
                             "config_settings": info.get("config_settings") or {},
                             "catalog": info.get("catalog") or {},
                             "old_gpus": nvidia_old_gpus(), "kv": x.has_kv,
                             "state": strata_state(self.api_port, x)}
                if self.slot is not None:  # one GPU or a group of several: the engine gets exactly these
                    st[x.key]["fixed_gpu"] = self._strata_fixed()
                    other = strata_running_port(x)
                    if other and other != self.api_port and strata_state(0, x) in ("active", "activating"):
                        st[x.key]["elsewhere"] = True
        st["models"] = sorted({p.stem.split("-00001-of-")[0] for p in self.models_dir.glob("*.gguf")}) \
            if self.models_dir.is_dir() else []
        if node:  # the PC's layout: the master lists every slot and can switch it
            st.update(node.layout_info())
            st["layout_owner"] = bool(node.agents) and node.agents[0] is self
            if st["layout_owner"]:
                if has_nvidia():
                    st["power"] = gpu_power_info()
                st["storage"] = {**storage_status(), "possible": UPDATE_HELPER.exists()}
                st["embed"] = node.embed.status()
                st["image"] = node.image.status()
                st["speech"] = node.speech.status()
        return st

    # Commands ------------------------------------------------------------------

    def assign(self, body: dict) -> dict:
        import threading

        self.event = ""  # a message about the last restore is old news now
        model = str(body.get("model") or "").strip()
        if not model:
            return {"error": "model missing"}
        a = {"model": model, "name": str(body.get("name") or "").strip(),
             "role": body.get("role") if body.get("role") in ("big", "fast", "extra") else "big",
             "ctx": parse_ctx(body.get("ctx")),
             "kv": body.get("kv") if body.get("kv") in KV_BYTES else "f16",
             "vision": body.get("vision") if body.get("vision") in ("auto", "cpu", "off") else "auto"}
        if body.get("spec") in ("mtp", "draft"):
            a["spec"] = body["spec"]
        if parse_parallel(body.get("parallel")):
            a["parallel"] = parse_parallel(body.get("parallel"))
        x = EXTS.get(str(body.get("engine") or ""))
        if x:  # model = one of the engine's <engine>-*.json; it brings its own settings
            if not x.cfg_re.match(model):
                return {"error": f"{x.label}: Konfiguration {x.cfg_prefix}<name>.json wählen"}
            gpus = str(body.get("strata_gpus") or "").replace(" ", "")
            if gpus and not STRATA_GPU_RE.match(gpus):
                return {"error": f"{x.label}: ungültige GPU-Auswahl {gpus}"}
            a.update(engine=x.key, ctx=None, kv="f16", vision="auto", strata_gpus=gpus)
        with self.lock:
            self.job += 1
            if a != self.assignment:
                self.mem_cut = 0  # other settings: the plan starts afresh
                if self.assignment is not None:
                    self.rollback = {}  # changed by hand: no automatic way back
            self.assignment, self.restarts = a, 0
            job = self.job
        self._save()
        threading.Thread(target=self._run, args=(job, a), daemon=True).start()
        return self.status()

    def unload(self, _body: Optional[dict] = None) -> dict:
        with self.lock:
            self.job += 1
            self.assignment = None
        self._save()
        self.stop_server()
        with self.lock:
            self.model_path, self.ctx, self.estimate_tps, self.download = None, None, None, None
        self._set("idle")
        return self.status()

    def stop_server(self) -> None:
        p = self.proc
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        self.proc = None

    def sleep(self, _body: Optional[dict] = None) -> dict:
        """Suspends this PC (all its GPUs' models): see HostNode.sleep."""
        if self.node:
            return self.node.sleep(self)
        return self.status()

    def busy(self) -> bool:
        with self.lock:
            return self.state in ("downloading", "loading", "preparing")

    def park(self) -> None:
        """Stops llama-server before the PC sleeps; resumed() loads it again."""
        with self.lock:
            self.job += 1  # stops a restart in progress
        self.stop_server()
        self._set("asleep")

    def resumed(self) -> None:
        """Back from sleep (or suspended by someone else): load the model again."""
        with self.lock:
            a = self.assignment
            dead = self.proc is None or self.proc.poll() is not None
        log(f"{self.label}: woke up")
        if a and (self.state == "asleep" or dead):
            self.assign(a)
        elif not a:
            self._set("idle")

    def _local(self, spec: str) -> Optional[Path]:
        """An assigned model that is already on this PC: a path, or the name
        of a GGUF in the models folder or the usual places."""
        p = Path(spec).expanduser()
        if p.is_file():
            return p.resolve()
        known = self.paths.get(spec)
        if known and Path(known).is_file():
            return Path(known)
        want = spec.lower().removesuffix(".gguf")
        cands = list(self.models_dir.glob("*.gguf")) if self.models_dir.is_dir() else []
        cands += [Path(m["path"]) for m in local_models()]
        for c in cands:
            if c.stem.lower().split("-00001-of-")[0] == want:
                return c.resolve()
        return None

    def _run(self, job: int, a: dict) -> None:
        def current() -> bool:
            return job == self.job

        if ext_of(a):
            self._run_strata(a, current)
            return
        try:
            self._set("preparing")
            self.stop_server()
            for x in EXTS.values():
                strata_stop_running("llama.cpp takes the GPUs", self.api_port, only_own=self.slot is not None, x=x)
            path = self._local(a["model"])
            if path is None:
                self._set("downloading")

                def resolved(info: dict) -> None:
                    with self.lock:
                        self.download = info

                path = fetch_model(a["model"], self.models_dir, quiet=True, on_resolved=resolved,
                                   max_mb=self.budget_mb())
                with self.lock:
                    self.paths[a["model"]] = str(path)
                self._save()
            else:
                def resolved_proj(info: dict) -> None:
                    self._set("downloading")
                    with self.lock:
                        self.download = info

                fetch_mmproj_later(a["model"], Path(path), self.models_dir, resolved_proj)
            if not current():
                return
            self._set("loading")
            self._start_fitting(path, a, current)
        except (ModelError, PlanTooBig) as e:
            if current():
                self._set("error", str(e))
        except Exception as e:  # noqa: BLE001 - report it to the master instead of dying
            if current():
                self._set("error", f"{type(e).__name__}: {e}")

    def _run_strata(self, a: dict, current) -> None:
        """Strata or Maya instead of llama-server, on the same port with the same key."""
        x = ext_of(a) or STRATA_X
        try:
            self._set("preparing")
            self.stop_server()
            gpus = a.get("strata_gpus") or ""
            own = ((strata_info(x).get("config_gpus") or {}).get(a.get("model") or "") or "")
            roles = (strata_info(x).get("config_roles") or {}).get(a.get("model") or "") or {}
            if gpus and roles and set(gpus.split(",")) <= set(roles):
                gpus = ""  # roles set for this configuration (dashboard or Strata's app): they decide, not --gpu
            if gpus and own and sorted(gpus.split(",")) == sorted(own.split(",")):
                # the configuration's own cards: no --gpu, or Strata takes it for a hand edit and ignores the
                # roles its setup gave the cards (Main, Helper; "gpu was edited by hand, gpu_roles ignored")
                gpus = ""
            if self.slot is not None:  # one GPU of several: exactly this one, and one such engine per PC
                idx = self._strata_fixed()
                if idx is None:
                    self._set("error", f"{x.label}: die Nummer dieser GPU (nvidia-smi) ist nicht zu ermitteln")
                    return
                gpus = idx
                other = strata_running_port(x)
                if other and other != self.api_port and strata_state(0, x) in ("active", "activating", "reloading"):
                    self._set("error", f"{x.label} läuft schon auf einer anderen GPU dieses PCs: "
                                       f"je PC geht nur eine {x.label}-Instanz (dort erst entladen)")
                    return
            if not strata_conf(x):
                self._set("error", f"{x.label} ist auf diesem PC nicht eingerichtet: sudo myrmid {x.key} setup")
                return
            if not current():
                return
            self._set("loading")
            proc = StrataProc(self.api_port, x=x)
            proc.start(a["model"], self.key, gpus, a.get("parallel") or 0)
            with self.lock:
                self.proc, self.model_path, self.ctx, self.tail, self.cmd = proc, Path(a["model"]), None, [], []
                self.estimate_tps, self.download, self.note = None, None, ""
            # the engine loads its own files (Strata about 40-90 GB, Maya up to several hundred): minutes
            end = time.time() + (1800 if x is STRATA_X else 3600)
            while time.time() < end:
                if not current():
                    return
                r = strata_result(proc.asked, x)
                if r and not r.get("ok"):
                    self._set("error", f"{x.label}: {r.get('error')}")
                    return
                if proc.poll() is not None:
                    tail = [ln for ln in strata_log_tail(60, getattr(proc, "log_from", 0), x) if ln.strip()]
                    why = strata_failure_line(tail)
                    self._set("error", f"{x.label} startet nicht" + (f": {why.strip()[:300]}" if why else
                                                                     f"; siehe {x.log}"))
                    return
                h = ext_health(self.api_port, x, self.key)
                if h and h.get("status") == "ok" and h.get("loaded", True):
                    with self.lock:
                        self.ctx = int(h.get("max_context") or h.get("n_ctx") or 0) or None
                        if h.get("model"):
                            self.note = f"{x.label}: {h['model']}" + (" · Bilder" if h.get("images") else "")
                    log(f"{self.label}: {x.label} ready ({h.get('model')}, context {h.get('max_context')})")
                    self._set("ready")
                    return
                time.sleep(3)
            self._set("error", f"{x.label} ist nach {(end - time.time() + 1) // 60:.0f} Minuten nicht bereit; siehe {x.log}")
        except Exception as e:  # noqa: BLE001 - report it to the master instead of dying
            if current():
                self._set("error", f"{x.label}: {type(e).__name__}: {e}")

    def _strata_install_info(self, x: Optional[Ext] = None) -> dict:
        """For the card's "<engine> installieren": who may run it, whether it runs, the log's last lines."""
        import pwd

        x = x or STRATA_X
        users = sorted(p.pw_name for p in pwd.getpwall()
                       if 1000 <= p.pw_uid < 60000 and p.pw_dir.startswith("/home/")
                       and not p.pw_shell.endswith(("nologin", "false")))
        st, started = _unit_started(x.install_unit)
        running = st in ("active", "activating")
        tail = _log_tail(x.install_log)
        # the install runs the engine's own scripts (build, download) into its update log: while it runs (and right
        # after it failed) that log says more than the install log, so both count, in the order they were written
        try:
            newer = x.update_log.stat().st_mtime >= x.install_log.stat().st_mtime
        except OSError:
            newer = False
        more = _log_tail(x.update_log, since=started or (time.time() - 6 * 3600)) if running or newer else []
        lines = tail + more if newer else more + tail
        last = (lines[-1] if lines else "")
        failed = bool(tail) and not running and any(
            k in " ".join(tail[-6:]).lower() for k in ("error", "fehler", "endete mit code", "[x]"))
        info = {"users": users, "running": running, "possible": UPDATE_HELPER.exists(),
                "models": list(x.models), "kv": x.has_kv, "last": last[:240], "failed": failed}
        if running or failed:
            info["progress"] = ext_progress(lines, started if running else 0)
        return info

    def strata_install(self, body: dict, x: Optional[Ext] = None) -> dict:
        """The card: install the engine for a user (the root helper runs myrmid <engine> install)."""
        x = x or STRATA_X
        b = {"action": f"{x.key}-install", "user": str(body.get("user") or ""),
             "model": str(body.get("model") or x.default_model), "kv": str(body.get("kv") or "int8"),
             "context": parse_ctx(body.get("context")) or 0}
        res = request_update(b)
        if not res.get("ok"):
            return {**self.status(), "error": f"{x.label}: {res.get('error')}"}
        with self.lock:
            size = x.size
            self.event = (f"{x.label} wird für {b['user']} installiert ({b['model']}). Das dauert, mit Download des "
                          f"Modells ({size}) eine Stunde und mehr; der Fortschritt steht oben in dieser Karte.")
        return self.status()

    def _strata_fixed(self) -> Optional[str]:
        """This slot's cards as Strata numbers them (nvidia-smi): "1" or "0,2"; None if one can't be found."""
        if not hasattr(self, "strata_gpu"):
            idx = [nvidia_index(g) for g in self.group]
            self.strata_gpu = ",".join(str(i) for i in idx) if idx and None not in idx else None
        return self.strata_gpu

    def strata(self, body: Optional[dict] = None) -> dict:
        """The dashboard: install, update or set up Strata or Maya again (body "engine"; it stops and starts again
        if it runs)."""
        import threading

        body = body or {}
        x = EXTS.get(str(body.get("engine") or "")) or STRATA_X
        action = str(body.get("action") or "")
        if action == "install":
            return self.strata_install(body, x)
        if not strata_conf(x):
            return {**self.status(), "error": f"{x.label} ist auf diesem PC nicht eingerichtet: sudo myrmid {x.key} setup"}
        if action in ("update", "reconfigure", "add-model", "roles"):
            if getattr(self, "ext_job", None):
                return {**self.status(), "error": f"{self.ext_job[0].label}: ein Auftrag läuft noch"}
            kw = {}
            if action == "reconfigure":
                ctx = parse_ctx(body.get("context"))
                kv = str(body.get("kv") or "int8")
                cfg = str(body.get("config") or (self.assignment or {}).get("model") or "")
                if not ctx or not x.cfg_re.match(cfg) or kv not in STRATA_KVS:
                    return {**self.status(), "error": f"{x.label}: Konfiguration, Kontext und KV-Cache angeben"}
                want = str(body.get("gpus") or "").replace(" ", "")
                gpus = (self._strata_fixed() if self.slot is not None else
                        (want if STRATA_GPU_RE.match(want) else (self.assignment or {}).get("strata_gpus") or "")) or ""
                kw = {"config": cfg, "context": ctx, "kv": kv, "gpus": gpus}
            if action == "roles":
                cfg = str(body.get("config") or (self.assignment or {}).get("model") or "")
                roles = body.get("roles") if isinstance(body.get("roles"), dict) else {}
                if x.kind != "strata" or not x.cfg_re.match(cfg):
                    return {**self.status(), "error": f"{x.label}: Konfiguration angeben"}
                if roles and list(roles.values()).count("main") != 1:
                    return {**self.status(), "error": "Genau eine Karte muss Main sein."}
                kw = {"config": cfg, "roles": {str(k): str(v) for k, v in roles.items()}}
            if action == "add-model":
                mod, fam = str(body.get("model") or "").strip(), str(body.get("family") or "").strip()
                if not (re.match(r"^[A-Za-z0-9_.-]{1,48}$", mod) or (x.kind == "vllm" and VLLM_HF_RE.match(mod))) \
                        or (fam and not re.match(r"^[a-z0-9_.-]{1,40}$", fam)):
                    return {**self.status(), "error": f"{x.label}: Modell (und Familie) angeben"}
                want = str(body.get("gpus") or "").replace(" ", "")
                gpus = (self._strata_fixed() if self.slot is not None else
                        (want if STRATA_GPU_RE.match(want) else "")) or ""
                kw = {"model": mod, "family": fam, "context": parse_ctx(body.get("context")) or 0,
                      "kv": str(body.get("kv") or "int8"), "gpus": gpus}
            if (self.assignment or {}).get("engine") == x.key:
                with self.lock:
                    self.job += 1  # watch() must not restart it meanwhile; the job does
                    self.state = "loading"
            self.ext_job = (x, action, strata_request(action, x, **kw))
            with self.lock:
                self.event = (f"{x.label}: Rollen der Karten werden gesetzt, dann startet es neu …" if action == "roles"
                              else f"{x.label} wird aktualisiert …" if action == "update" else
                              f"{x.label} richtet {kw['family'] + ' ' if kw.get('family') else ''}{kw['model']} ein "
                              f"(lädt das Modell, das dauert; Protokoll {x.update_log}) …" if action == "add-model" else
                              f"{x.label} wird neu eingerichtet (Kontext {kw['context']:,}"
                              .replace(",", ".") + (f", KV {kw['kv']}" if x.has_kv else "") + ") …")
            threading.Thread(target=self._after_strata_update, daemon=True).start()
        elif action == "refresh":
            strata_request("info", x)
        return self.status()

    def _after_strata_update(self) -> None:
        x, job, at = self.ext_job
        end = time.time() + 4 * 3600
        while time.time() < end and strata_result(at, x) is None:
            time.sleep(5)
        r = strata_result(at, x) or {}
        upd = job == "update"
        with self.lock:
            self.ext_job = None
            if r.get("ok"):
                self.event = (f"{x.label} aktualisiert" + (f" ({r.get('version')})" if r.get("version") else "") + "."
                              if upd else "Neues Modell eingerichtet: in der Konfigurationsauswahl wählen und laden."
                              if job == "add-model" else f"{x.label}: Rollen gesetzt." if job == "roles"
                              else f"{x.label} neu eingerichtet.")
            else:
                self.event = (f"{x.label}-{'Update' if upd else 'Einrichtung'} fehlgeschlagen: "
                              f"{r.get('error') or 'keine Antwort'}")
            a = self.assignment
        if a and a.get("engine") == x.key:
            self.assign(a)  # waits for it to be ready again

    def _start_fitting(self, path: Path, a: dict, current) -> None:
        """Plans and starts llama-server. Out of GPU memory at the start (the
        compute buffers outgrew the plan, or the expert cache was measured with
        other settings): less expert cache, a smaller batch, then a shorter
        context, a set one too; better the model with less context than none
        (the card says so)."""
        asked = parse_ctx(a.get("ctx"))
        ctxs: list[Optional[int]] = [asked]
        c = asked
        while c and c > 8192:
            c = max(8192, (c * 3 // 4) // 1024 * 1024)
            ctxs.append(c)
        small_ub = False
        last_err = ""
        for n, want in enumerate(ctxs):
            ns = self._ns(path, {**a, "ctx": want})
            try:
                sp = self._plan(ns)
            except PlanTooBig as e:
                last_err = str(e)
                if want is None or want == ctxs[-1]:
                    raise
                continue
            if not current():
                return
            base = list(sp.cmd)
            if small_ub and "-ub" in base:
                base[base.index("-ub") + 1] = "512"
            tries = [base]
            cache = None
            if "--moe-cache-mib" in base:
                try:
                    cache = int(base[base.index("--moe-cache-mib") + 1])
                except (ValueError, IndexError):
                    cache = None
            fracs = (0.75, 0.5) if n == 0 else (0.5,)
            for frac in fracs if cache else ():
                if int(cache * frac) >= MOE_CACHE_MIN_MB:
                    t = list(base)
                    t[t.index("--moe-cache-mib") + 1] = str(int(cache * frac))
                    tries.append(t)
            ub = int(base[base.index("-ub") + 1]) if "-ub" in base and base[base.index("-ub") + 1].isdigit() else 512
            if ub > 512:
                t = list(tries[-1])
                t[t.index("-ub") + 1] = "512"
                tries.append(t)
            skip = min(self.mem_cut, len(tries) - 1) if n == 0 else 0
            if skip:
                tries = tries[skip:]
                log(f"{self.label}: ran out of GPU memory while serving: starting {self.mem_cut} step(s) smaller")
            for i, cmd in enumerate(tries):
                if i or n or self.mem_cut:
                    log(f"{self.label}: out of GPU memory, trying again"
                        + (f" with -c {ns.ctx}" if n else "")
                        + (f", {cmd[cmd.index('--moe-cache-mib') + 1]} MiB expert cache" if "--moe-cache-mib" in cmd else "")
                        + (", -ub 512" if "-ub" in cmd and cmd[cmd.index("-ub") + 1] == "512" else ""))
                log(" ".join(cmd).replace(self.key, "***"))
                proc, tail = spawn_logged(cmd)
                with self.lock:
                    self.proc, self.model_path, self.ctx, self.tail, self.cmd = proc, path, ns.ctx, tail, cmd
                    self.estimate_tps = round(sp.estimate_tps, 1)
                    self.download = None
                    self.note = ""
                if _wait_healthy(f"http://127.0.0.1:{self.api_port}", proc, timeout=3600) and current():
                    self.run_step = skip + i if n == 0 else 3  # how far down it had to go
                    if asked and ns.ctx and ns.ctx < asked:
                        with self.lock:
                            de = lambda v: f"{v:,}".replace(",", ".")  # noqa: E731
                            self.note = f"Kontext {de(asked)} passte nicht in den GPU-Speicher, geladen mit {de(ns.ctx)}."
                        log(f"{self.label}: -c {asked} didn't fit, running with -c {ns.ctx}")
                    if "--no-mmproj-offload" in cmd:
                        with self.lock:
                            self.note = (self.note + " " if self.note else "") + \
                                "Bilder: Der Bild-Teil läuft im RAM (VRAM zu knapp), Bilder brauchen ein paar Sekunden länger."
                    self._set("ready")
                    return
                if not current():
                    return
                why = server_error(tail)
                proc.wait()
                low = " ".join(list(tail)[-40:]).lower() if tail else why.lower()
                if "--mmproj" in cmd and "out of memory" not in why.lower() and \
                        any(k in low for k in ("clip", "mmproj", "projector", "mtmd")):
                    # This llama.cpp doesn't take the model's image part: the text model alone.
                    i = cmd.index("--mmproj")
                    bare = cmd[:i] + cmd[i + 2:]
                    bare = [x for x in bare if x != "--no-mmproj-offload"]
                    log(f"{self.label}: the vision part doesn't load ({why}); starting without it")
                    proc, tail = spawn_logged(bare)
                    with self.lock:
                        self.proc, self.tail = proc, tail
                    if _wait_healthy(f"http://127.0.0.1:{self.api_port}", proc, timeout=3600) and current():
                        with self.lock:
                            self.note = ("Bilder: Der Bild-Teil (mmproj) lädt mit dieser llama.cpp-Version nicht, "
                                         "das Modell läuft nur mit Text.")
                        self._set("ready")
                        return
                    why = server_error(tail)
                    proc.wait()
                if "out of memory" not in why.lower():
                    self._set("error", f"llama-server startet nicht (Code {proc.poll()})"
                              + (f": {why}" if why else "; siehe Protokoll"))
                    return
                last_err = f"llama-server startet nicht (Code {proc.poll()}): {why}"
                if "-ub" in cmd and cmd[cmd.index("-ub") + 1] == "512":
                    small_ub = True
            if want is None and ns.ctx and ns.ctx > 8192 and len(ctxs) == 1:
                c = ns.ctx  # automatic context: shorter than the planner's choice
                while c > 8192:
                    c = max(8192, (c * 3 // 4) // 1024 * 1024)
                    ctxs.append(c)
        self._set("error", last_err or "llama-server startet nicht")

    def _ns(self, path: Path, a: dict, no_tune: bool = False) -> argparse.Namespace:
        ns = argparse.Namespace(model=str(path), ctx=a.get("ctx"), kv=a.get("kv") or "f16", mtp=0, workers="off",
                                ram_limit=self.ram_limit_gb, api_key=self.key, host="127.0.0.1",
                                port=self.api_port, extra=list(self.args.extra or []), scan_timeout=1.0,
                                only_devices=[g.name for g in self.group] or None,
                                tune_slot=self.path, no_tune=no_tune, mmproj=a.get("vision") or "auto")
        self._spec(ns, path, a.get("spec") or "off")
        if a.get("parallel"):  # one context for all slots: a long chat still gets all of it while it is alone
            ns.extra = ns.extra + ["-np", str(a["parallel"]), "--kv-unified"]
        return ns

    def _spec(self, ns: argparse.Namespace, path: Path, spec: str) -> None:
        """Speculative decoding for this model: MTP (its own extra layers guess ahead) or a small draft model of
        the same family (found on this PC or downloaded once). Worked out once per model and choice."""
        key = (str(path), spec)
        cached = getattr(self, "spec_cache", None)
        if not cached or cached[0] != key:
            opts, reserve, info, mtp = [], {}, {}, 0
            if spec == "mtp":
                try:
                    n = gguf_info(str(path), CTX_STEPS[0]).n_nextn
                except Exception:  # noqa: BLE001 - a file the planner reads anyway; without MTP then
                    n = 0
                if n:
                    mtp = HOST_MTP_DEPTH
                    info = {"kind": "MTP", "text": f"MTP: rät bis {mtp} Tokens voraus (eingebaute Schichten)"}
                else:
                    info = {"kind": "", "text": "MTP: dieses Modell hat keine MTP-Schichten, läuft ohne"}
            elif spec == "draft":
                dargs = argparse.Namespace(draft_model="auto", draft_max=DRAFT_N_MAX, ctx=ns.ctx)
                draft = find_draft(dargs, str(Path(path).resolve()))
                if draft:
                    devs = [d for d in probe(bench=False) if (not self.group or d.name in {g.name for g in self.group})
                            and d.name not in RESERVED_GPUS]
                    opts, reserve, dinfo = plan_draft(dargs, draft, devs)
                    info = {"kind": "Entwurf", "text": f"Entwurfsmodell {dinfo['model']} ({dinfo['size_gb']} GB, "
                                                       f"{dinfo['device']}), bis {dinfo['n_max']} Tokens voraus"}
                else:
                    info = {"kind": "", "text": "Entwurfsmodell: keins passend gefunden, läuft ohne (siehe Log)"}
            cached = self.spec_cache = (key, opts, reserve, info, mtp)
        _, opts, reserve, info, mtp = cached
        ns.mtp, ns.draft_opts, ns.draft_info = mtp, list(opts), dict(info)
        if reserve:
            ns.reserve_mb = dict(reserve)
        with self.lock:
            self.spec_info = info if spec != "off" else {}

    def _plan(self, ns: argparse.Namespace) -> "ServerPlan":
        sp = build_server_fitting(ns, quiet=True, exit_on_fail=False)
        if self.group:  # without it llama.cpp spreads the model over every GPU it sees
            sp.cmd += ["--device", ",".join(g.name for g in self.group)]
        elif RESERVED_GPUS:  # a GPU of this PC runs the embedding model: keep the big one off it
            rest = [g.name for g in usable_gpus(probe(bench=False))]
            sp.cmd += ["--device", ",".join(rest) if rest else "none"]
        return sp

    # Saved configurations --------------------------------------------------------

    def snapshots(self) -> list[dict]:
        try:
            d = json.loads(self.snap_file.read_text())
            return d if isinstance(d, list) else []
        except (OSError, ValueError):
            return []

    def snapshot_take(self, name: str = "", auto: bool = False) -> Optional[dict]:
        """Everything that makes this host's model run as it does now: the
        assignment (model, role, name, context, KV cache), the autotune's
        values and the expert-cache measurement, plus the command and speed
        for reference. Keeps the last 6 (the newest 3 automatic ones)."""
        with self.lock:
            a, path, cmd = dict(self.assignment or {}), self.model_path, list(getattr(self, "cmd", []) or [])
        if not a:
            return None
        tuned = tune_lookup(str(path), self.path) if path else {}
        moe = moe_tuned(str(path)) if path else {}
        sc = (tuned or {}).get("score") or {}
        summary = ", ".join(x for x in (
            f"Kontext {a.get('ctx'):,}".replace(",", ".") if a.get("ctx") else "Kontext automatisch",
            f"KV {a.get('kv')}" if a.get("kv") else "",
            {"cpu": "Bilder im RAM", "off": "ohne Bilder"}.get(a.get("vision") or "", ""),
            (tuned or {}).get("label") or "ohne Autotune",
            f"{sc['tg']:.1f} Token/s".replace(".", ",") if sc.get("tg") else "") if x)
        if ext_of(a):
            summary = f"{ext_of(a).label} {a.get('model')}"
        snap = {"id": f"{int(time.time() * 1000):x}", "at": int(time.time()), "auto": auto,
                "name": name.strip()[:60] or time.strftime("%d.%m. %H:%M"), "summary": summary,
                "assignment": a, "model_path": str(path) if path else "", "tune": tuned or None, "moe": moe or None,
                "cmd": " ".join(cmd).replace(self.key, "***") if cmd else ""}
        snaps = self.snapshots() + [snap]
        autos = [x for x in snaps if x.get("auto")][-3:]
        snaps = [x for x in snaps if not x.get("auto") or x in autos][-6:]
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            self.snap_file.write_text(json.dumps(snaps, indent=1))
        except OSError as e:
            log(f"{self.label}: could not save the configuration ({e})")
            return None
        log(f"{self.label}: configuration saved: {snap['name']} ({summary})")
        return snap

    def snapshot_restore(self, sid: str, why: str = "") -> bool:
        snap = next((x for x in self.snapshots() if x.get("id") == sid), None)
        if not snap:
            return False
        if snap.get("model_path"):
            tune_save(snap["model_path"], self.path, snap.get("tune"))
            if snap.get("moe"):
                try:
                    data = json.loads(MOE_TUNE_STATE.read_text())
                except (OSError, ValueError):
                    data = {}
                data[str(Path(snap["model_path"]).resolve())] = snap["moe"]
                try:
                    MOE_TUNE_STATE.write_text(json.dumps(data, indent=1))
                except OSError:
                    pass
        with self.lock:
            self.mem_cut, self.rollback = 0, {}
            self.assignment = None  # loads again even when the assignment is the same
        log(f"{self.label}: configuration restored: {snap.get('name')}" + (f" ({why})" if why else ""))
        self.assign(snap["assignment"])
        with self.lock:
            self.event = why or f"Konfiguration „{snap.get('name')}“ wiederhergestellt."
        return True

    def snapshot_delete(self, sid: str) -> None:
        snaps = [x for x in self.snapshots() if x.get("id") != sid]
        try:
            self.snap_file.write_text(json.dumps(snaps, indent=1))
        except OSError:
            pass

    def tune(self, body: Optional[dict] = None) -> dict:
        """The master's dashboard: autotune this host's model (start, cancel,
        reset), and saved configurations (save, restore, delete)."""
        import threading

        action = str((body or {}).get("action") or "start")
        if action == "save":
            snap = self.snapshot_take(str((body or {}).get("name") or ""))
            return {**self.status(), **({} if snap else {"error": "kein Modell zugewiesen"})}
        if action == "restore":
            with self.lock:
                if self.tune_job.get("state") == "running":
                    return {**self.status(), "error": "the autotune is running"}
            ok_ = self.snapshot_restore(str((body or {}).get("id") or ""))
            return {**self.status(), **({} if ok_ else {"error": "Sicherung nicht gefunden"})}
        if action == "delete":
            self.snapshot_delete(str((body or {}).get("id") or ""))
            return self.status()
        if action in ("start", "reset") and self.tune_job.get("state") != "running":
            self.snapshot_take("vor Autotune" if action == "start" else "vor Verwerfen", auto=True)
        with self.lock:
            self.event = ""
            running = self.tune_job.get("state") == "running"
            if action == "cancel":
                if running:
                    self.tune_job["cancel"] = True
                return self.status()
            if running:
                return {**self.status(), "error": "the autotune is running"}
            if action == "reset":
                if self.model_path:
                    tune_save(str(self.model_path), self.path, None)
                self.tune_job = {}
                a = self.assignment
            else:
                if self.state != "ready" or not self.model_path or not self.assignment:
                    return {**self.status(), "error": "no model running"}
                if ext_of(self.assignment):
                    return {**self.status(), "error": f"Autotune gibt es nur für llama.cpp; {ext_of(self.assignment).label} stimmt sich selbst ab"}
                self.job += 1  # no restart from watch() meanwhile
                self.tune_job = {"state": "running", "text": "startet …", "step": 0, "total": 0,
                                 "started": int(time.time()), "model": self.model_path.stem}
                threading.Thread(target=self._tune, args=(self.model_path, dict(self.assignment)),
                                 daemon=True).start()
                return self.status()
        if a:
            self.assign(a)
        return self.status()

    def _tune(self, path: Path, a: dict) -> None:
        job = self.tune_job
        self._set("tuning")
        self.stop_server()
        try:
            sp = self._plan(self._ns(path, a, no_tune=True))
            res = autotune(sp.cmd, self.key, self.api_port,
                           lambda text, step=0, total=0: job.update(text=text, step=step, total=total),
                           lambda: bool(job.get("cancel")))
            tune_save(str(path), self.path, res)
            job.update(state="done", text="fertig", result=res)
            before = next((x for x in reversed(self.snapshots()) if x.get("auto") and x.get("name") == "vor Autotune"),
                          None)
            if before:  # crashes twice within the hour: back to how it ran before
                self.rollback = {"id": before["id"], "until": time.time() + 3600, "crashes": 0}
        except (RuntimeError, PlanTooBig, ModelError) as e:
            job.update(state="error", text=str(e)[:300])
        except Exception as e:  # noqa: BLE001 - the model must come back
            job.update(state="error", text=f"{type(e).__name__}: {e}"[:300])
        job["ended"] = int(time.time())
        log(f"{self.label}: autotune {job['state']}: {job.get('text')}")
        self.assign(a)

    def watch(self) -> None:
        """Restarts llama-server if it ends on its own (up to 3 times in a row)."""
        while not self.closed:
            time.sleep(5)
            with self.lock:
                a = self.assignment
                strata = isinstance(self.proc, StrataProc)
            if strata:
                self._watch_strata(a)
                continue
            with self.lock:
                dead = self.state == "ready" and self.proc is not None and self.proc.poll() is not None
            if dead and a:
                code = self.proc.poll()
                why = server_error(self.tail)
                if "out of memory" in why.lower():
                    # The plan was too tight for long prompts (buffers grow while serving):
                    # the restart starts with less expert cache / a smaller batch.
                    self.mem_cut = min(max(self.mem_cut, getattr(self, "run_step", 0)) + 1, 3)
                    log(f"{self.label}: llama-server ran out of GPU memory while serving: {why}")
                rb = self.rollback
                if rb and time.time() < rb.get("until", 0):
                    rb["crashes"] = rb.get("crashes", 0) + 1
                    if rb["crashes"] >= 2:
                        log(f"{self.label}: crashed twice since the autotune: restoring the configuration before it")
                        self.snapshot_restore(rb["id"], "Nach dem Autotune ist das Modell zweimal abgestürzt: "
                                                        "die Konfiguration von vorher ist wiederhergestellt.")
                        continue
                elif rb:
                    self.rollback = {}
                self.restarts += 1
                if self.restarts > 3:
                    self._set("error", f"llama-server keeps ending (code {code}); not restarting again")
                    continue
                self._set("error", f"llama-server ended (code {code}); restarting in 30 s")
                time.sleep(30)
                with self.lock:
                    same = self.assignment is a and not self.closed
                    if same:
                        self.job += 1
                        job = self.job
                if same:
                    self._run(job, a)

    def _watch_strata(self, a: Optional[dict]) -> None:
        """systemd restarts Strata after a crash (Restart=on-failure): the card
        follows it; if the service is gone for good, the host starts it again."""
        with self.lock:
            state, proc = self.state, self.proc
        x = ext_of(a)
        if not x or state not in ("ready", "loading") or proc is None:
            return
        if self.busy() and state == "loading" and getattr(self, "strata_down", 0) == 0:
            return  # _run_strata is waiting for it
        h = ext_health(self.api_port, x, self.key)
        up = bool(h and h.get("status") == "ok")
        if up:
            if state != "ready":
                self.strata_down = 0
                self._set("ready")
            return
        if state == "ready":
            self.strata_down = time.time()
            self._set("loading", "")
            log(f"{self.label}: {x.label} answers no more ({strata_state(0, x)}); waiting for systemd to restart it")
            return
        if getattr(self, "strata_down", 0) and proc.poll() is not None and time.time() - self.strata_down > 120:
            self.strata_down = 0
            self.restarts += 1
            if self.restarts > 3:
                self._set("error", f"{x.label} endet immer wieder; siehe {x.log}")
                return
            log(f"{self.label}: {x.label} is not running: starting it again")
            self.assign(a)

    def close(self) -> None:
        """For a layout change: stop for good (the saved assignment stays)."""
        with self.lock:
            self.closed = True
            self.job += 1
        self.stop_server()


class EmbedService:
    """The host's embedding model (e.g. bge-m3 for a knowledge base in Open
    WebUI/Formica): its own small llama-server next to the big model, on the
    CPU or on a GPU kept for it (RESERVED_GPUS). The host's API port passes
    /embed/... to it, and the master's router sends /v1/embeddings here."""

    def __init__(self, args, key: str, all_gpus: list):
        import threading

        self.args, self.key = args, key
        self.all_gpus = all_gpus  # every GPU of this PC, the reserved one too
        self.models_dir = Path(args.models_dir).expanduser()
        self.lock = threading.RLock()
        self.conf = self.load()
        if self.conf["device"] != "cpu" and self.conf["device"] not in {g.name for g in all_gpus}:
            log(f"Embeddings: GPU {self.conf['device']} gibt es nicht mehr, laufen auf der CPU")
            self.conf["device"] = "cpu"
        self.state, self.error = ("off" if not self.conf["model"] else "idle"), ""
        self.proc: Optional[subprocess.Popen] = None
        self.file: Optional[Path] = None
        self.tail: list = []
        self.job = 0

    @staticmethod
    def load() -> dict:
        try:
            d = json.loads(HOST_EMBED.read_text())
            return {"model": str(d.get("model") or ""), "device": str(d.get("device") or "cpu")}
        except (OSError, ValueError, AttributeError):
            return {"model": "", "device": "cpu"}

    @staticmethod
    def reserved_for(conf: dict) -> set:
        return {conf["device"]} if conf.get("model") and conf.get("device", "cpu") != "cpu" else set()

    def reserved(self) -> set:
        return self.reserved_for(self.conf)

    def _set(self, state: str, error: str = "") -> None:
        with self.lock:
            self.state, self.error = state, error
        log(f"Embeddings: {state}{': ' + error if error else ''}")

    def status(self) -> dict:
        with self.lock:
            return {"model": self.conf["model"], "device": self.conf["device"], "state": self.state,
                    "nv_index": side_nv_index(self.conf["device"], self.all_gpus),
                    "error": self.error, "file": self.file.name if self.file else None,
                    "models": sorted(EMBED_MODELS),
                    "devices": [{"name": "cpu", "description": f"CPU ({EMBED_CPU_THREADS} Threads)"}]
                    + [{"name": g.name, "description": g.description, "total_mb": g.total_mb} for g in self.all_gpus]}

    def set(self, body: dict) -> dict:
        model = str(body.get("model") or "").strip()
        device = str(body.get("device") or "cpu").strip()
        if device != "cpu" and device not in {g.name for g in self.all_gpus}:
            return {"ok": False, "error": f"unbekanntes Gerät: {device}"}
        if model and model not in EMBED_MODELS and "/" not in model:
            return {"ok": False, "error": f"Modell: {', '.join(EMBED_MODELS)} oder user/repo:QUANT"}
        old = self.reserved()
        with self.lock:
            self.conf = {"model": model, "device": device}
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            HOST_EMBED.write_text(json.dumps(self.conf))
        except OSError as e:
            log(f"Embeddings: could not save ({e})")
        log(f"Embeddings: {model or 'aus'}" + (f" auf {device}" if model else ""))
        self.restart()
        return {"ok": True, "reserve_changed": old != self.reserved(), **self.status()}

    def restart(self) -> None:
        import threading

        self.stop()
        if not self.conf["model"]:
            self._set("off")
            return
        job = self.job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()

    def stop(self) -> None:
        with self.lock:
            self.job += 1
            proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _run(self, job: int) -> None:
        import threading
        import urllib.request

        conf = dict(self.conf)
        target = EMBED_MODELS.get(conf["model"], conf["model"])
        self._set("downloading")
        try:
            path = fetch_model(target, self.models_dir, quiet=True)
        except Exception as e:  # noqa: BLE001 - shown on the host card
            if job == self.job:
                self._set("error", f"Download: {e}"[:300])
            return
        self.file = path
        fails = 0
        while job == self.job:
            cmd = [find_bin("llama-server"), "-m", str(path), "--embeddings", "--host", "127.0.0.1",
                   "--port", str(EMBED_PORT), "-c", "16384", "-np", "4", "-b", "4096", "-ub", "4096",
                   "--api-key", self.key]
            if conf["device"] == "cpu":
                cmd += ["--device", "none", "-ngl", "0", "-t", str(EMBED_CPU_THREADS)]
            else:
                cmd += ["--device", conf["device"], "-ngl", "999"]
            self._set("starting")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            with self.lock:
                if job != self.job:
                    proc.terminate()
                    return
                self.proc, self.tail = proc, []

            def read(p=proc) -> None:
                for line in p.stdout:
                    self.tail = (self.tail + [line.rstrip()])[-40:]
            threading.Thread(target=read, daemon=True).start()
            for _ in range(180):
                if proc.poll() is not None or job != self.job:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{EMBED_PORT}/health", timeout=2) as r:
                        if r.status == 200:
                            self._set("ready")
                            fails = 0
                            break
                except Exception:  # noqa: BLE001 - still loading
                    pass
                time.sleep(1)
            proc.wait()
            if job != self.job:
                return
            fails += 1
            why = next((t for t in reversed(self.tail) if "error" in t.lower()), self.tail[-1] if self.tail else "")
            self._set("error", f"llama-server beendet (Code {proc.returncode}){': ' + why[:200] if why else ''}")
            time.sleep(min(300, 10 * fails))


def comfy_workflow(model: str, prompt: str = "", width: int = 0, height: int = 0, n: int = 1,
                   seed: int = 0, negative: str = "") -> dict:
    """The built-in ComfyUI workflow (API format) for one of IMAGE_MODELS.
    Node ids are fixed, so comfy_nodes() can map them for Open WebUI:
    2 prompt, 3 negative prompt, 4 size and count, 5 sampler, 7 save."""
    import random

    p = IMAGE_MODELS[model]
    c = p["comfy"]
    dw, dh = (int(x) for x in p["size"].split("x"))
    name = lambda folder: c["files"][folder].rsplit("/", 1)[-1]  # noqa: E731
    wf: dict = {}
    if c["kind"] == "checkpoint":
        wf["1"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": name("checkpoints")}}
        model_ref, clip_ref, vae_ref = ["1", 0], ["1", 1], ["1", 2]
    else:
        wf["1"] = {"class_type": "UNETLoader", "inputs": {"unet_name": name("diffusion_models"),
                                                           "weight_dtype": c.get("weight_dtype", "default")}}
        wf["8"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": name("text_encoders"),
                                                           "type": c["clip_type"], "device": "default"}}
        wf["9"] = {"class_type": "VAELoader", "inputs": {"vae_name": name("vae")}}
        wf["10"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": c["shift"]}}
        model_ref, clip_ref, vae_ref = ["10", 0], ["8", 0], ["9", 0]
    wf["2"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}}
    wf["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    wf["4"] = {"class_type": c.get("latent", "EmptySD3LatentImage"),
               "inputs": {"width": width or dw, "height": height or dh, "batch_size": max(1, min(4, n or 1))}}
    wf["5"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
        "seed": seed or random.randint(1, 2**48), "steps": c["steps"], "cfg": c["cfg"],
        "sampler_name": c["sampler"], "scheduler": c["scheduler"], "denoise": 1.0}}
    wf["6"] = {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": vae_ref}}
    wf["7"] = {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "myrmid"}}
    return wf


def comfy_nodes() -> list:
    """Open WebUI's node mapping (COMFYUI_WORKFLOW_NODES) for comfy_workflow()."""
    # no "steps" and "negative_prompt": Open WebUI writes None into them when unset
    return [{"type": "prompt", "key": "text", "node_ids": ["2"]},
            {"type": "width", "key": "width", "node_ids": ["4"]},
            {"type": "height", "key": "height", "node_ids": ["4"]},
            {"type": "n", "key": "batch_size", "node_ids": ["4"]},
            {"type": "seed", "key": "seed", "node_ids": ["5"]}]


IMAGE_START_LIMIT_S = 20 * 60      # loading onto a GPU (with download done)
IMAGE_START_LIMIT_CPU_S = 60 * 60  # loading for the CPU


class ImageService:
    """The host's image model next to the big model, on the CPU or on a GPU
    kept for it (RESERVED_GPUS), like the embedding model. Two engines:
    stable-diffusion.cpp (sd-server, small, OpenAI API) and ComfyUI (Python,
    workflows, its own web interface). MyrmidLM builds or installs the engine
    once and downloads the model's files once. The host's API port passes
    /image/... (sd-server) and /comfy/... (ComfyUI) on, with the cluster key."""

    def __init__(self, args, key: str, all_gpus: list):
        import threading

        self.args, self.key, self.all_gpus = args, key, all_gpus
        self.models_root = Path(args.models_dir).expanduser()
        self.lock = threading.RLock()
        self.conf = self.load()
        if self.conf["device"] != "cpu" and self.conf["device"] not in {g.name for g in all_gpus}:
            log(f"Bilder: GPU {self.conf['device']} gibt es nicht mehr, laufen auf der CPU")
            self.conf["device"] = "cpu"
        self.state, self.error, self.progress = ("off" if not self.conf["model"] else "idle"), "", ""
        self.proc: Optional[subprocess.Popen] = None
        self.tail: list = []
        self.job = 0
        self.inflight, self.done, self.last_at = 0, 0, 0.0  # images being made / made, for the dashboard

    def begin(self) -> None:
        with self.lock:
            self.inflight += 1

    def end(self) -> None:
        with self.lock:
            self.inflight = max(0, self.inflight - 1)
            self.done += 1
            self.last_at = time.time()

    def comfy_busy(self) -> int:
        """ComfyUI answers a prompt at once and works its queue afterwards: running and waiting jobs."""
        import http.client

        try:
            conn = http.client.HTTPConnection("127.0.0.1", COMFY_PORT, timeout=1)
            conn.request("GET", "/queue")
            q = json.loads(conn.getresponse().read() or b"{}")
            conn.close()
            n = len(q.get("queue_running") or []) + len(q.get("queue_pending") or [])
        except (OSError, ValueError, http.client.HTTPException):
            return 0
        with self.lock:
            if self.inflight and not n:
                self.done += self.inflight
                self.last_at = time.time()
            self.inflight = n
        return n

    @staticmethod
    def load() -> dict:
        try:
            d = json.loads(HOST_IMAGE.read_text())
            conf = {"engine": str(d.get("engine") or "sdcpp"), "model": str(d.get("model") or ""),
                    "device": str(d.get("device") or "cpu")}
        except (OSError, ValueError, AttributeError):
            conf = {"engine": "sdcpp", "model": "", "device": "cpu"}
        if conf["engine"] not in IMAGE_ENGINES:
            conf["engine"] = "sdcpp"
        if conf["model"] and conf["model"] not in IMAGE_MODELS:
            conf["model"] = ""
        return conf

    @staticmethod
    def reserved_for(conf: dict) -> set:
        return {conf["device"]} if conf.get("model") and conf.get("device", "cpu") != "cpu" else set()

    def reserved(self) -> set:
        return self.reserved_for(self.conf)

    @property
    def port(self) -> int:
        return COMFY_PORT if self.conf["engine"] == "comfyui" else IMAGE_PORT

    def engine_dir(self, engine: str = "") -> Path:
        return COMFY_DIR if (engine or self.conf["engine"]) == "comfyui" else SDCPP_DIR

    def installed(self, engine: str = "") -> bool:
        if (engine or self.conf["engine"]) == "comfyui":
            return (COMFY_DIR / "venv" / "bin" / "python").exists() and (COMFY_DIR / "src" / "main.py").exists() \
                and (COMFY_DIR / "backend").exists()
        # the binary must run and the build must have finished ("backend" is its last step): a build cut off while
        # linking (update, restart) leaves sd-server without the x bit, and starting it fails with EACCES
        binary = SDCPP_DIR / "build" / "bin" / "sd-server"
        return binary.exists() and os.access(binary, os.X_OK) and (SDCPP_DIR / "backend").exists()

    def built_backend(self, engine: str = "") -> str:
        try:
            return (self.engine_dir(engine) / "backend").read_text().strip()
        except OSError:
            return ""

    def _set(self, state: str, error: str = "", progress: str = "") -> None:
        with self.lock:
            self.state, self.error, self.progress = state, error, progress
        log(f"Bilder: {state}{': ' + error if error else ''}")

    def status(self) -> dict:
        if self.state == "ready" and self.conf["engine"] == "comfyui":
            self.comfy_busy()
        with self.lock:
            return {"engine": self.conf["engine"], "model": self.conf["model"], "device": self.conf["device"],
                    "state": self.state, "error": self.error, "progress": self.progress,
                    # while it loads: what the engine prints last (its own progress bars) and since when
                    **({"last": self._last_line(), "since": int(time.time() - self.started_at)}
                       if self.state == "starting" and getattr(self, "started_at", 0) else {}),
                    "nv_index": side_nv_index(self.conf["device"], self.all_gpus),
                    "busy": self.inflight, "done": self.done, "last_at": self.last_at or None,
                    "backend": self.built_backend() or None,
                    "installed": {e: (self.built_backend(e) or None) if self.installed(e) else None
                                  for e in IMAGE_ENGINES},
                    "engines": dict(IMAGE_ENGINES),
                    "models": {k: v["label"] for k, v in IMAGE_MODELS.items()},
                    "hints": {k: v["hint"] for k, v in IMAGE_MODELS.items()},
                    "devices": [{"name": "cpu", "description": f"CPU ({IMAGE_CPU_THREADS} Threads)"}]
                    + [{"name": g.name, "description": g.description, "total_mb": g.total_mb} for g in self.all_gpus]}

    def set(self, body: dict) -> dict:
        engine = str(body.get("engine") or self.conf["engine"] or "sdcpp").strip()
        model = str(body.get("model") or "").strip()
        device = str(body.get("device") or "cpu").strip()
        if engine not in IMAGE_ENGINES:
            return {"ok": False, "error": f"Engine: {', '.join(IMAGE_ENGINES)}"}
        if device != "cpu" and device not in {g.name for g in self.all_gpus}:
            return {"ok": False, "error": f"unbekanntes Gerät: {device}"}
        if model and model not in IMAGE_MODELS:
            return {"ok": False, "error": f"Modell: {', '.join(IMAGE_MODELS)}"}
        if engine == "comfyui" and device != "cpu" and not device.upper().startswith("CUDA"):
            return {"ok": False, "error": "ComfyUI nutzt nur NVIDIA-GPUs (CUDA) oder die CPU"}
        old = self.reserved()
        with self.lock:
            self.conf = {"engine": engine, "model": model, "device": device}
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            HOST_IMAGE.write_text(json.dumps(self.conf))
        except OSError as e:
            log(f"Bilder: could not save ({e})")
        log(f"Bilder: {model or 'aus'}" + (f" mit {IMAGE_ENGINES[engine]} auf {device}" if model else ""))
        self.restart()
        return {"ok": True, "reserve_changed": old != self.reserved(), **self.status()}

    def restart(self) -> None:
        import threading

        self.stop()
        if not self.conf["model"]:
            self._set("off")
            return
        threading.Thread(target=self._run, args=(self.job,), daemon=True).start()

    def stop(self) -> None:
        with self.lock:
            self.job += 1
            proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            group = False
            try:
                group = os.getpgid(proc.pid) == proc.pid  # a build (own group), not the server
            except OSError:
                pass
            if group:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    pass
            else:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL) if group else proc.kill()
                except OSError:
                    pass

    def _install(self, job: int, engine: str) -> bool:
        """Builds sd-server or installs ComfyUI (once), with its script from the source tree."""
        name = "build-comfyui.sh" if engine == "comfyui" else "build-sdcpp.sh"
        script = PREFIX / "src" / "node" / name
        if not script.exists():
            script = Path(__file__).resolve().parent / name
        envp = dict(os.environ)
        try:
            cb = read_conf().get("CUDA_BIN")
            if cb:
                envp["PATH"] = f"{cb}:{envp.get('PATH', '')}"
        except Exception:  # noqa: BLE001 - not installed (dev): /usr/local/cuda as usual
            pass
        dest = self.engine_dir(engine)
        logf = dest.parent / f"{dest.name}-build.log"
        dest.mkdir(parents=True, exist_ok=True)
        self._set("building", progress="ComfyUI wird installiert (einmalig, mit PyTorch etwa 3 GB, 5 bis 15 Minuten)"
                  if engine == "comfyui" else
                  "stable-diffusion.cpp wird gebaut (einmalig, mit CUDA 10 bis 30 Minuten)")
        with open(logf, "w") as lf:
            # own process group: stop() must end cmake and the compilers too, else a
            # new build runs next to the old one in the same folder
            p = subprocess.Popen(["nice", "-n", "15", "bash", str(script), "--dest", str(dest)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envp,
                                 start_new_session=True)
            with self.lock:
                self.proc = p
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                if line.startswith("==>"):
                    self.progress = line[4:].strip()
                elif re.match(r"^\[\s*\d+%\]", line):
                    self.progress = "Baue " + line.split("]")[0].strip("[ ") + " %"
                elif line.startswith(("Downloading ", "Collecting ")) and "torch" in line.lower():
                    self.progress = "PyTorch: " + line.split()[1][:80]
            rc = p.wait()
        if job != self.job:
            return False
        if rc or not self.installed(engine):
            last = ""
            try:
                last = next((t for t in reversed(logf.read_text().splitlines()) if t.strip()), "")
            except OSError:
                pass
            self._set("error", f"{'Installation' if engine == 'comfyui' else 'Bauen'} fehlgeschlagen (Code {rc})"
                               f"{': ' + last[:160] if last else ''}. Log: {logf}")
            return False
        return True

    def files(self, conf: Optional[dict] = None) -> list:
        """(role, URL, local path) of every file the model needs with this engine."""
        conf = conf or self.conf
        m = IMAGE_MODELS[conf["model"]]
        if conf["engine"] == "comfyui":
            root = self.models_root / "comfyui"
            return [(folder, url, root / folder / url.rsplit("/", 1)[-1]) for folder, url in m["comfy"]["files"].items()]
        root = self.models_root / "images"
        return [(role, url, root / url.rsplit("/", 1)[-1]) for role, url in m["sdcpp"]["files"].items()]

    def _download(self, job: int, files: list) -> bool:
        import urllib.request

        todo = [f for f in files if not (f[2].exists() and f[2].stat().st_size > 0)]
        for i, (_role, url, path) in enumerate(todo, 1):
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            label = f"Datei {i} von {len(todo)}: {path.name}" if len(todo) > 1 else path.name
            self._set("downloading", progress=f"{label} …")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "MyrmidLM"})
                with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
                    total, done, last = int(r.headers.get("Content-Length") or 0), 0, 0.0
                    free = shutil.disk_usage(path.parent).free
                    if total and total > free - (2 << 30):
                        raise OSError(f"zu wenig Platz in {path.parent}: {total / 2**30:.1f} GB nötig, "
                                      f"{free / 2**30:.1f} GB frei")
                    while job == self.job:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 2:
                            last = time.time()
                            self.progress = (f"{label}: {done / 2**30:.1f} von {total / 2**30:.1f} GB"
                                             if total else f"{label}: {done / 2**30:.1f} GB")
                if job != self.job:
                    return False
                if total and done != total:
                    raise OSError(f"unvollständig ({done} von {total} Bytes)")
                part.rename(path)
            except Exception as e:  # noqa: BLE001 - shown on the host card
                if job == self.job:
                    self._set("error", f"Download {path.name}: {e} ({url})"[:400])
                try:
                    part.unlink()
                except OSError:
                    pass
                return False
        return True

    def sd_flags(self) -> set:
        """The options this sd-server build knows (from --help), so a newer
        option never stops an older build."""
        if getattr(self, "_sd_flags", None) is None:
            try:
                out = subprocess.run([str(SDCPP_DIR / "build" / "bin" / "sd-server"), "--help"], capture_output=True,
                                     text=True, timeout=20)
                self._sd_flags = set(re.findall(r"--[a-z0-9][a-z0-9_-]*", out.stdout + out.stderr))
            except (OSError, subprocess.SubprocessError):
                self._sd_flags = set()
        return self._sd_flags

    def _last_line(self) -> str:
        for ln in reversed(self.tail or []):
            part = next((x for x in reversed(_ANSI_RE.sub("", ln).split("\r")) if x.strip()), "")
            if part.strip():
                return part.strip()[:240]
        return ""

    @staticmethod
    def cause(tail: list) -> str:
        """The line that says why the engine stopped (CUDA prints the reason on the line after 'CUDA error')."""
        for i in range(len(tail) - 1, -1, -1):
            t = tail[i]
            if re.search(r"out of memory|cudaMalloc|failed to allocate|not enough", t, re.I):
                return t.strip()
            if "CUDA error" in t and i + 1 < len(tail):
                return (t.strip() + " " + tail[i + 1].strip()).strip()
        return next((t for t in reversed(tail) if "error" in t.lower()), tail[-1] if tail else "").strip()

    def command(self, conf: dict) -> tuple[list, dict]:
        """The engine's command line and environment for this model and device."""
        envp = dict(os.environ)
        gpu = conf["device"] != "cpu"
        idx = re.sub(r"\D", "", conf["device"]) or "0"
        if conf["engine"] == "comfyui":
            root = self.models_root / "comfyui"
            paths = COMFY_DIR / "extra_model_paths.yaml"
            paths.write_text("myrmid:\n  base_path: " + json.dumps(str(root)) + "\n"
                             + "".join(f"  {d}: {d}\n" for d in ("checkpoints", "diffusion_models", "text_encoders",
                                                                  "vae", "loras", "upscale_models", "controlnet")))
            for d in ("checkpoints", "diffusion_models", "text_encoders", "vae", "loras"):
                (root / d).mkdir(parents=True, exist_ok=True)
            cmd = [str(COMFY_DIR / "venv" / "bin" / "python"), str(COMFY_DIR / "src" / "main.py"),
                   "--listen", "127.0.0.1", "--port", str(COMFY_PORT), "--disable-auto-launch",
                   "--extra-model-paths-config", str(paths)]
            if gpu:
                envp["CUDA_VISIBLE_DEVICES"] = idx
            else:
                cmd.append("--cpu")
                envp["CUDA_VISIBLE_DEVICES"] = ""
            return cmd, envp
        m = IMAGE_MODELS[conf["model"]]["sdcpp"]
        cmd = [str(SDCPP_DIR / "build" / "bin" / "sd-server"), "--listen-ip", "127.0.0.1",
               "--listen-port", str(IMAGE_PORT), "--model-dir", str(self.models_root / "images")]
        for role, _url, path in self.files(conf):
            cmd += [SDCPP_FLAGS[role], str(path)]
        cmd += ["--steps", str(m["steps"]), "--cfg-scale", str(m["cfg"])] + list(m.get("args") or [])
        if gpu:
            envp.update(CUDA_VISIBLE_DEVICES=idx, SD_VK_DEVICE=idx)
            total = next((g.total_mb for g in self.all_gpus if g.name == conf["device"]), 0) or 0
            if total:
                # a fixed budget below the card's size: sd.cpp streams the rest from RAM
                cmd += ["--max-vram", f"{max(1.0, (total - 900) / 1024):.1f}"]
            if total and total < IMAGE_MODELS[conf["model"]].get("vram_mb", 0):
                # small card: text encoder on the CPU, decode the picture in tiles
                cmd += [a for a in ("--clip-on-cpu", "--vae-tiling") if a not in cmd]
            known = self.sd_flags()
            if known:
                keep, skip = [], False
                for a in cmd:
                    if skip:
                        skip = False
                        continue
                    if a == "--max-vram" and a not in known:
                        skip = True
                        continue
                    if a in ("--vae-tiling", "--clip-on-cpu", "--diffusion-fa") and a not in known:
                        continue
                    keep.append(a)
                cmd = keep
        else:
            cmd += ["-t", str(IMAGE_CPU_THREADS)]
            envp.update(CUDA_VISIBLE_DEVICES="", GGML_VK_VISIBLE_DEVICES="")
        return cmd, envp

    def _run(self, job: int) -> None:
        """Runs the engine; anything that breaks in here (a start that fails, a file it can't open ...) ends up in
        the card as an error with its reason, not as a state that never changes ("startet …" all night)."""
        import traceback

        try:
            self._run_engine(job)
        except Exception as e:  # noqa: BLE001
            log("Bilder: " + "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:])
            if job == self.job:
                self.started_at = 0
                self._set("error", f"{IMAGE_ENGINES.get(self.conf.get('engine'), 'Bilder')} ließ sich nicht starten: "
                                   f"{type(e).__name__}: {e}"[:400])

    def _run_engine(self, job: int) -> None:
        import threading
        import urllib.request

        conf = dict(self.conf)
        engine = conf["engine"]
        if not self.installed(engine) and not self._install(job, engine):
            return
        if conf["device"] != "cpu" and self.built_backend(engine) == "cpu" and engine == "sdcpp" and _find_nvcc():
            # built for the CPU back when no toolkit was found (or only for the CPU being asked for): there is one
            # now, so build again for CUDA instead of telling the user to delete the folder
            log(f"Bilder: {IMAGE_ENGINES[engine]} was built for the CPU, a GPU is wanted and CUDA is there: rebuilding")
            try:
                (self.engine_dir(engine) / "backend").unlink()
            except OSError:
                pass
            if not self._install(job, engine):
                return
        if conf["device"] != "cpu" and self.built_backend(engine) == "cpu":
            self._set("error", f"{IMAGE_ENGINES[engine]} wurde ohne GPU-Unterstützung eingerichtet (kein CUDA-Toolkit "
                               "oder Treiber zu alt): Gerät auf CPU stellen oder Toolkit/Treiber aktualisieren und "
                               f"{self.engine_dir(engine)} löschen, dann neu einschalten")
            return
        if not self._download(job, self.files(conf)) or job != self.job:
            return
        health = f"http://127.0.0.1:{self.port}" + ("/system_stats" if engine == "comfyui" else "/v1/models")
        fails = 0
        while job == self.job:
            cmd, envp = self.command(conf)
            self._set("starting")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envp,
                                    cwd=str(self.engine_dir(engine) / ("src" if engine == "comfyui" else "")))
            with self.lock:
                if job != self.job:
                    proc.terminate()
                    return
                self.proc, self.tail = proc, []

            logf = self.engine_dir(engine).parent / f"{self.engine_dir(engine).name}-server.log"

            def read(p=proc, logf=logf) -> None:
                try:
                    lf = open(logf, "a")
                except OSError:
                    lf = None
                for line in p.stdout:
                    self.tail = (self.tail + [line.rstrip()])[-80:]
                    if lf:
                        lf.write(line)
                        lf.flush()
                if lf:
                    lf.close()
            threading.Thread(target=read, daemon=True).start()
            # it answers only once the whole model is loaded; on the CPU that takes a while, but not hours: past
            # the limit it is stuck (it used to wait for the process forever and showed "startet …" all night)
            self.started_at = time.time()
            limit = IMAGE_START_LIMIT_S if conf["device"] != "cpu" else IMAGE_START_LIMIT_CPU_S
            ready = False
            while job == self.job and proc.poll() is None and time.time() - self.started_at < limit:
                try:
                    with urllib.request.urlopen(health, timeout=2) as r:
                        if r.status == 200:
                            self._set("ready")
                            fails, ready = 0, True
                            break
                except Exception:  # noqa: BLE001 - still loading
                    pass
                time.sleep(1)
            self.started_at = 0
            if not ready and proc.poll() is None and job == self.job:
                last = self._last_line()
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                self._set("error", f"{IMAGE_ENGINES[engine]} hat nach {limit // 60} Min. noch nicht geantwortet und "
                                   f"wurde beendet{': ' + last if last else ''}. Log: {logf}")
                return
            proc.wait()
            if job != self.job:
                return
            fails += 1
            time.sleep(0.3)  # the reader thread takes the last lines
            why = self.cause(self.tail)
            oom = re.search(r"out of memory|cudaMalloc|failed to allocate", why, re.I)
            self._set("error", f"{IMAGE_ENGINES[engine]} beendet (Code {proc.returncode})"
                               f"{': ' + why[:240] if why else ''}"
                               + (". Zu wenig Grafikspeicher: kleineres Modell wählen (z. B. SDXL Turbo) oder "
                                  "eine größere GPU" if oom else "") + f". Log: {logf}")
            time.sleep(min(300, 10 * fails))


SPEECH_START_LIMIT_S = 5 * 60


class SpeechService:
    """The host's speech recognition (Whisper, whisper.cpp's whisper-server) next to the big model: on the CPU, on
    a GPU of its own (RESERVED_GPUS, like embeddings and images) or on a GPU it shares with the big model, which
    then plans with that much less memory (SHARED_GPU_MB). The host's API port passes /speech/... on with the
    cluster key; the master offers it as /v1/audio/transcriptions (OpenAI API)."""

    def __init__(self, args, key: str, all_gpus: list):
        import threading

        self.args, self.key, self.all_gpus = args, key, all_gpus
        self.models_root = Path(args.models_dir).expanduser()
        self.lock = threading.RLock()
        self.conf = self.load()
        if self.gpu_name() and self.gpu_name() not in {g.name for g in all_gpus}:
            log(f"Spracherkennung: GPU {self.gpu_name()} gibt es nicht mehr, läuft auf der CPU")
            self.conf["device"] = "cpu"
        self.state, self.error, self.progress = ("off" if not self.conf["model"] else "idle"), "", ""
        self.proc: Optional[subprocess.Popen] = None
        self.tail: list = []
        self.job = 0
        self.started_at = 0.0
        self.inflight, self.done, self.last_at = 0, 0, 0.0
        self._share()

    # Config ----------------------------------------------------------------------

    @staticmethod
    def load() -> dict:
        conf = {"model": "", "device": "cpu", "language": "auto", "url": ""}
        try:
            d = json.loads(HOST_SPEECH.read_text())
            conf.update({k: str(d.get(k) or conf[k]) for k in conf})
        except (OSError, ValueError, AttributeError):
            pass
        if conf["model"] and conf["model"] not in WHISPER_MODELS:
            conf["model"] = ""
        if conf["language"] not in SPEECH_LANGUAGES:
            conf["language"] = "auto"
        return conf

    def gpu_name(self, conf: Optional[dict] = None) -> str:
        dev = (conf or self.conf).get("device") or "cpu"
        return "" if dev == "cpu" else dev.split(":", 1)[0]

    def shared(self, conf: Optional[dict] = None) -> bool:
        return ((conf or self.conf).get("device") or "").endswith(":shared")

    def reserved_for(self, conf: dict) -> set:
        return {self.gpu_name(conf)} if conf.get("model") and self.gpu_name(conf) and not self.shared(conf) else set()

    def reserved(self) -> set:
        return self.reserved_for(self.conf)

    def share_for(self, conf: dict) -> dict:
        """{GPU: MB} the big model leaves free for it."""
        if not (conf.get("model") and self.gpu_name(conf) and self.shared(conf)):
            return {}
        return {self.gpu_name(conf): WHISPER_MODELS[conf["model"]]["vram_mb"]}

    def _share(self) -> None:
        """What the planner keeps free on a shared GPU: nothing once whisper-server runs (its memory is used then)."""
        want = self.share_for(self.conf)
        for k in [k for k in SHARED_GPU_MB if k not in want]:
            SHARED_GPU_MB.pop(k, None)
        for k, mb in want.items():
            SHARED_GPU_MB[k] = 0 if self.state == "ready" else mb

    def model_file(self, conf: Optional[dict] = None) -> tuple[str, Path]:
        conf = conf or self.conf
        m = WHISPER_MODELS[conf["model"]]
        url = conf.get("url") if conf["model"] == "custom" else _WHISPER_HF + m["file"]
        name = url.split("?", 1)[0].rsplit("/", 1)[-1] or "whisper-custom.bin"
        return url, self.models_root / "whisper" / name

    def installed(self) -> bool:
        binary = WHISPER_DIR / "build" / "bin" / "whisper-server"
        return binary.exists() and os.access(binary, os.X_OK) and (WHISPER_DIR / "backend").exists()

    def built_backend(self) -> str:
        try:
            return (WHISPER_DIR / "backend").read_text().strip()
        except OSError:
            return ""

    def _set(self, state: str, error: str = "", progress: str = "") -> None:
        with self.lock:
            self.state, self.error, self.progress = state, error, progress
        self._share()
        log(f"Spracherkennung: {state}{': ' + error if error else ''}")

    def begin(self) -> None:
        with self.lock:
            self.inflight += 1

    def end(self) -> None:
        with self.lock:
            self.inflight = max(0, self.inflight - 1)
            self.done += 1
            self.last_at = time.time()

    def status(self) -> dict:
        devices = [{"name": "cpu", "description": f"CPU ({SPEECH_CPU_THREADS} Threads)"}]
        for g in self.all_gpus:
            devices.append({"name": g.name, "description": f"{g.description} (allein)", "total_mb": g.total_mb})
            devices.append({"name": g.name + ":shared", "description": f"{g.description} (neben dem großen Modell)",
                            "total_mb": g.total_mb})
        with self.lock:
            return {"model": self.conf["model"], "device": self.conf["device"], "language": self.conf["language"],
                    "url": self.conf["url"], "state": self.state, "error": self.error, "progress": self.progress,
                    **({"last": self._last_line(), "since": int(time.time() - self.started_at)}
                       if self.state == "starting" and self.started_at else {}),
                    "nv_index": side_nv_index(self.gpu_name(), self.all_gpus),
                    "shared": self.shared(), "busy": self.inflight, "done": self.done,
                    "last_at": self.last_at or None, "backend": self.built_backend() or None,
                    "installed": self.installed(), "ffmpeg": bool(shutil.which("ffmpeg")),
                    "models": {k: v["label"] for k, v in WHISPER_MODELS.items()},
                    "hints": {k: v["hint"] + (f" · {v['size_mb']} MB, auf der GPU etwa {v['vram_mb'] / 1024:.1f} GB"
                                              if v["size_mb"] else "") for k, v in WHISPER_MODELS.items()},
                    "languages": dict(SPEECH_LANGUAGES), "devices": devices}

    def set(self, body: dict) -> dict:
        model = str(body.get("model") or "").strip()
        device = str(body.get("device") or "cpu").strip()
        language = str(body.get("language") or self.conf.get("language") or "auto").strip()
        url = str(body.get("url") or "").strip()
        gpu = "" if device == "cpu" else device.split(":", 1)[0]
        if device != "cpu" and (gpu not in {g.name for g in self.all_gpus}
                                or device not in (gpu, gpu + ":shared")):
            return {"ok": False, "error": f"unbekanntes Gerät: {device}"}
        if model and model not in WHISPER_MODELS:
            return {"ok": False, "error": f"Modell: {', '.join(WHISPER_MODELS)}"}
        if language not in SPEECH_LANGUAGES:
            return {"ok": False, "error": f"Sprache: {', '.join(SPEECH_LANGUAGES)}"}
        if model == "custom":
            if not re.match(r"^https://[^\s/]+/\S+\.bin(\?\S*)?$", url):
                return {"ok": False, "error": "Eigenes Modell: eine https-Adresse einer .bin-Datei (ggml für whisper.cpp)"}
            url = url.replace("/blob/", "/resolve/")  # the Hugging Face page instead of the file
        else:
            url = ""
        old = (self.reserved(), self.share_for(self.conf))
        with self.lock:
            self.conf = {"model": model, "device": device, "language": language, "url": url}
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            HOST_SPEECH.write_text(json.dumps(self.conf))
        except OSError as e:
            log(f"Spracherkennung: could not save ({e})")
        log(f"Spracherkennung: {model or 'aus'}" + (f" auf {device}" if model else ""))
        self.restart()
        return {"ok": True, "reserve_changed": old != (self.reserved(), self.share_for(self.conf)), **self.status()}

    # Process -----------------------------------------------------------------------

    def restart(self) -> None:
        import threading

        self.stop()
        if not self.conf["model"]:
            self._set("off")
            return
        self._set("idle")
        threading.Thread(target=self._run, args=(self.job,), daemon=True).start()

    def stop(self) -> None:
        with self.lock:
            self.job += 1
            proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            group = False
            try:
                group = os.getpgid(proc.pid) == proc.pid  # a build (own group), not the server
            except OSError:
                pass
            try:
                os.killpg(proc.pid, signal.SIGTERM) if group else proc.terminate()
                proc.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL) if group else proc.kill()
                except OSError:
                    pass

    def _install(self, job: int) -> bool:
        """Builds whisper-server (once) with build-whispercpp.sh from the source tree."""
        script = PREFIX / "src" / "node" / "build-whispercpp.sh"
        if not script.exists():
            script = Path(__file__).resolve().parent / "build-whispercpp.sh"
        envp = dict(os.environ)
        try:
            cb = read_conf().get("CUDA_BIN")
            if cb:
                envp["PATH"] = f"{cb}:{envp.get('PATH', '')}"
        except Exception:  # noqa: BLE001 - not installed (dev)
            pass
        WHISPER_DIR.mkdir(parents=True, exist_ok=True)
        logf = WHISPER_DIR.parent / "whispercpp-build.log"
        self._set("building", progress="whisper.cpp wird gebaut (einmalig, mit CUDA 5 bis 15 Minuten)")
        with open(logf, "w") as lf:
            p = subprocess.Popen(["nice", "-n", "15", "bash", str(script), "--dest", str(WHISPER_DIR)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envp,
                                 start_new_session=True)
            with self.lock:
                self.proc = p
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                if line.startswith("==>"):
                    self.progress = line[4:].strip()
                elif re.match(r"^\[\s*\d+%\]", line):
                    self.progress = "Baue " + line.split("]")[0].strip("[ ") + " %"
            rc = p.wait()
        if job != self.job:
            return False
        if rc or not self.installed():
            last = ""
            try:
                last = next((t for t in reversed(logf.read_text().splitlines()) if t.strip()), "")
            except OSError:
                pass
            self._set("error", f"Bauen fehlgeschlagen (Code {rc}){': ' + last[:160] if last else ''}. Log: {logf}")
            return False
        return True

    def _download(self, job: int) -> bool:
        import urllib.request

        url, path = self.model_file()
        if path.exists() and path.stat().st_size > 0:
            return True
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        self._set("downloading", progress=f"{path.name} …")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MyrmidLM"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
                total, done, last = int(r.headers.get("Content-Length") or 0), 0, 0.0
                free = shutil.disk_usage(path.parent).free
                if total and total > free - (1 << 30):
                    raise OSError(f"zu wenig Platz in {path.parent}: {total / 2**30:.1f} GB nötig, "
                                  f"{free / 2**30:.1f} GB frei")
                while job == self.job:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 2:
                        last = time.time()
                        self.progress = (f"{path.name}: {done / 2**20:.0f} von {total / 2**20:.0f} MB"
                                         if total else f"{path.name}: {done / 2**20:.0f} MB")
            if job != self.job:
                return False
            if total and done != total:
                raise OSError(f"unvollständig ({done} von {total} Bytes)")
            with open(part, "rb") as f:
                magic = f.read(4)
            if magic not in (b"lmgg", b"ggml", b"GGUF"):  # an HTML page (login, wrong link) is no model
                raise OSError("die Datei ist kein ggml-Modell für whisper.cpp (falscher Link?)")
            part.rename(path)
        except Exception as e:  # noqa: BLE001 - shown on the host card
            if job == self.job:
                self._set("error", f"Download {path.name}: {e} ({url})"[:400])
            try:
                part.unlink()
            except OSError:
                pass
            return False
        return True

    def command(self, conf: dict) -> tuple[list, dict]:
        envp = dict(os.environ)
        _url, path = self.model_file(conf)
        cmd = [str(WHISPER_DIR / "build" / "bin" / "whisper-server"), "--host", "127.0.0.1",
               "--port", str(SPEECH_PORT), "-m", str(path), "-l", conf.get("language") or "auto",
               "--inference-path", "/v1/audio/transcriptions"]
        if shutil.which("ffmpeg"):
            cmd.append("--convert")  # browsers send webm/ogg/mp3; whisper.cpp itself reads only wav
        gpu = self.gpu_name(conf)
        if gpu:
            g = next((d for d in self.all_gpus if d.name == gpu), None)
            idx = nvidia_index(g) if g is not None and gpu.upper().startswith("CUDA") else None
            envp["CUDA_VISIBLE_DEVICES"] = str(idx if idx is not None else (re.sub(r"\D", "", gpu) or "0"))
            envp["GGML_VK_VISIBLE_DEVICES"] = re.sub(r"\D", "", gpu) or "0"
            cmd += ["-fa", "-t", "2"]
        else:
            cmd += ["-ng", "-t", str(SPEECH_CPU_THREADS)]
            envp.update(CUDA_VISIBLE_DEVICES="", GGML_VK_VISIBLE_DEVICES="")
        return cmd, envp

    def _last_line(self) -> str:
        for ln in reversed(self.tail or []):
            part = _ANSI_RE.sub("", ln).strip()
            if part:
                return part[:240]
        return ""

    def _run(self, job: int) -> None:
        import traceback

        try:
            self._run_engine(job)
        except Exception as e:  # noqa: BLE001
            log("Spracherkennung: " + "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:])
            if job == self.job:
                self.started_at = 0
                self._set("error", f"whisper-server ließ sich nicht starten: {type(e).__name__}: {e}"[:400])

    def _healthy(self) -> bool:
        import urllib.error
        import urllib.request

        for path in ("/health", "/"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{SPEECH_PORT}{path}", timeout=2) as r:
                    if r.status == 200:
                        return True
            except urllib.error.HTTPError as e:
                if e.code == 503:  # /health while the model loads
                    return False
            except Exception:  # noqa: BLE001 - not up yet
                return False
        return False

    def _run_engine(self, job: int) -> None:
        import threading

        conf = dict(self.conf)
        if not self.installed() and not self._install(job):
            return
        if self.gpu_name(conf) and self.built_backend() == "cpu" and _find_nvcc():
            log("Spracherkennung: whisper.cpp was built for the CPU, a GPU is wanted and CUDA is there: rebuilding")
            try:
                (WHISPER_DIR / "backend").unlink()
            except OSError:
                pass
            if not self._install(job):
                return
        if self.gpu_name(conf) and self.built_backend() == "cpu":
            self._set("error", "whisper.cpp wurde ohne GPU-Unterstützung gebaut (kein CUDA-Toolkit): Gerät auf CPU "
                               f"stellen oder das Toolkit installieren und {WHISPER_DIR} löschen, dann neu einschalten")
            return
        if not self._download(job) or job != self.job:
            return
        fails = 0
        logf = WHISPER_DIR.parent / "whispercpp-server.log"
        while job == self.job:
            cmd, envp = self.command(conf)
            self._set("starting")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envp,
                                    cwd=str(WHISPER_DIR))  # --convert writes its temporary wav files here
            with self.lock:
                if job != self.job:
                    proc.terminate()
                    return
                self.proc, self.tail = proc, []

            def read(p=proc) -> None:
                try:
                    lf = open(logf, "a")
                except OSError:
                    lf = None
                for line in p.stdout:
                    self.tail = (self.tail + [line.rstrip()])[-80:]
                    if lf:
                        lf.write(line)
                        lf.flush()
                if lf:
                    lf.close()
            threading.Thread(target=read, daemon=True).start()
            self.started_at = time.time()
            ready = False
            while job == self.job and proc.poll() is None and time.time() - self.started_at < SPEECH_START_LIMIT_S:
                if self._healthy():
                    self.started_at = 0
                    self._set("ready", progress="" if shutil.which("ffmpeg") else
                              "ffmpeg fehlt: nur WAV-Dateien werden verstanden (sudo apt install ffmpeg)")
                    fails, ready = 0, True
                    break
                time.sleep(1)
            self.started_at = 0
            if not ready and proc.poll() is None and job == self.job:
                last = self._last_line()
                proc.terminate()
                self._set("error", f"whisper-server hat nach {SPEECH_START_LIMIT_S // 60} Min. nicht geantwortet"
                                   f"{': ' + last if last else ''}. Log: {logf}")
                return
            proc.wait()
            if job != self.job:
                return
            fails += 1
            time.sleep(0.3)
            why = ImageService.cause(self.tail)
            oom = re.search(r"out of memory|cudaMalloc|failed to allocate", why, re.I)
            self._set("error", f"whisper-server beendet (Code {proc.returncode}){': ' + why[:240] if why else ''}"
                               + (". Zu wenig Grafikspeicher: kleineres Modell, „allein“ oder die CPU wählen"
                                  if oom else "") + f". Log: {logf}")
            time.sleep(min(300, 10 * fails))


class HostNode:
    """The host on one PC: one HostAgent over all GPUs (layout "split"), or
    one per dedicated GPU ("per_gpu"), switched from the master's dashboard.
    The control port answers for each (/gpuN/status, /gpuN/assign, ...; the
    first also without prefix), the API port forwards /gpuN/... to that
    GPU's llama-server on 127.0.0.1. So the firewall needs no new ports."""

    def __init__(self, args, key: str):
        import threading

        self.args, self.key = args, key
        self.lock = threading.RLock()
        self.devices = self._probe_at_start()
        # the embedding model first: a GPU it keeps is not for the big models
        self.embed = EmbedService(args, key, [d for d in usable_gpus(self.devices, include_reserved=True)
                                              if d.type == "gpu"])
        self.image = ImageService(args, key, self.embed.all_gpus)
        self.speech = SpeechService(args, key, self.embed.all_gpus)
        RESERVED_GPUS.clear()
        RESERVED_GPUS.update(self.side_reserved())
        if RESERVED_GPUS:
            log(f"Host: {', '.join(sorted(RESERVED_GPUS))} bleibt Embeddings/Bildern/Spracherkennung vorbehalten")
        self.gpus = [d for d in usable_gpus(self.devices) if d.type == "gpu"]
        self.stats = SystemStats(self.devices)
        self.get_routes: dict = {}
        self.post_routes: dict = {}
        self.agents: list[HostAgent] = []
        self.mac, self.bcast = "", ""
        self.switching = False
        self.groups: list[list[str]] = []
        try:
            saved = json.loads(HOST_LAYOUT.read_text())
            self.layout = saved.get("layout", "split")
            self.groups = saved.get("groups") or []
        except (OSError, ValueError, AttributeError):
            self.layout = "split"
        if self.layout == "groups" and self.check_groups(self.groups):
            log(f"Host: the saved GPU groups no longer fit this PC ({self.check_groups(self.groups)}): one model "
                "over all GPUs")
            self.layout = "split"
        if self.layout not in HOST_LAYOUTS or (self.layout in ("per_gpu", "groups") and len(self.gpus) < 2):
            self.layout = "split"

    @staticmethod
    def _probe_at_start() -> list:
        """The devices, once the driver shows every NVIDIA card: right after a boot a card can take a while (the
        driver loads, a card wakes from power saving), and llama.cpp then lists fewer GPUs than the PC has; the
        saved layout ("Jede GPU ein eigenes Modell", groups) would fall back to one model and the assignments of the
        missing GPU go nowhere. Up to 3 minutes; a probe that fails meanwhile is tried again too."""
        want = 0
        if shutil.which("nvidia-smi"):
            try:
                want = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                                      timeout=20).stdout.count("GPU ")
            except (OSError, subprocess.TimeoutExpired):
                want = 0
        end, last, said = time.time() + 180, None, False
        while True:
            try:
                last = probe(bench=False)
                have = sum(1 for d in last if d.type == "gpu" and d.name.upper().startswith("CUDA"))
                if not want or have >= want or time.time() > end:
                    if want and have < want:
                        log(f"Host: llama.cpp sees {have} of the {want} NVIDIA GPUs nvidia-smi lists; going on "
                            "with those (check the card, or restart: sudo systemctl restart myrmid-host)")
                    return last
                if not said:
                    log(f"Host: llama.cpp sees {have} of {want} NVIDIA GPUs yet; waiting for the rest (up to 3 min)")
                    said = True
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
                if time.time() > end:
                    if last is not None:
                        return last
                    raise
                if not said:
                    log(f"Host: listing the devices failed ({e}); trying again (up to 3 min)")
                    said = True
            time.sleep(5)
            # nvidia-smi may list a card only now
            if shutil.which("nvidia-smi"):
                try:
                    want = max(want, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                                                    timeout=20).stdout.count("GPU "))
                except (OSError, subprocess.TimeoutExpired):
                    pass

    def check_groups(self, groups) -> str:
        """What is wrong with GPU groups ([["CUDA0"], ["CUDA1", "CUDA2"]]), "" if nothing: every GPU in exactly one
        group, at least two groups."""
        names = [g.name for g in self.gpus]
        if not isinstance(groups, list) or len(groups) < 2 or not all(isinstance(x, list) and x for x in groups):
            return "mindestens zwei Gruppen mit je einer GPU oder mehr"
        flat = [str(n) for grp in groups for n in grp]
        if sorted(flat) != sorted(names):
            return "jede GPU gehört in genau eine Gruppe (" + ", ".join(names) + ")"
        return ""

    def _make(self) -> list[HostAgent]:
        if self.layout == "groups":
            ram_gb = memory_budget(False)[0] / 1024 / len(self.groups)  # models that spill share the RAM
            agents = [HostAgent(self.args, self.key, slot=i, ram_limit_gb=ram_gb, stats=self.stats,
                                group=[d for d in self.gpus if d.name in grp])  # llama.cpp's order
                      for i, grp in enumerate(self.groups)]
        elif self.layout == "per_gpu":
            ram_gb = memory_budget(False)[0] / 1024 / len(self.gpus)  # models that spill share the RAM
            agents = [HostAgent(self.args, self.key, slot=i, gpu=g, ram_limit_gb=ram_gb, stats=self.stats)
                      for i, g in enumerate(self.gpus)]
        else:
            agents = [HostAgent(self.args, self.key, stats=self.stats)]
        for a in agents:
            a.node, a.mac, a.bcast = self, self.mac, self.bcast
        return agents

    def _set_routes(self) -> None:
        gets, posts = {}, {}
        for i, a in enumerate(self.agents):
            for prefix in ([""] if i == 0 else []) + ([a.path] if a.path else []):
                gets[f"{prefix}/status"] = a.status
                posts.update({f"{prefix}/assign": a.assign, f"{prefix}/unload": a.unload, f"{prefix}/tune": a.tune,
                              f"{prefix}/sleep": a.sleep, f"{prefix}/strata": a.strata})
        posts.update({"/layout": self.set_layout, "/role": lambda body: request_role(str(body.get("role") or "")),
                      "/update": request_update, "/embed": self.set_embed, "/image": self.set_image,
                      "/speech": self.set_speech,
                      "/power": request_gpu_power, "/models": request_models})
        gets["/embed"] = self.embed.status
        gets["/image"] = self.image.status
        gets["/speech"] = self.speech.status
        # the handler holds these dicts: change them in place
        self.get_routes.clear()
        self.get_routes.update(gets)
        self.post_routes.clear()
        self.post_routes.update(posts)

    def start(self) -> None:
        import threading

        with self.lock:
            self.agents = self._make()
            self._set_routes()
        for a in self.agents:
            threading.Thread(target=a.watch, daemon=True).start()
            a.restore()
        threading.Thread(target=self.watch_resume, daemon=True).start()
        if self.embed.conf["model"]:
            self.embed.restart()
        if self.image.conf["model"]:
            self.image.restart()
        if self.speech.conf["model"]:
            self.speech.restart()

    def side_reserved(self) -> set:
        """GPUs a side model has to itself (the big models leave them out)."""
        return self.embed.reserved() | self.image.reserved() | self.speech.reserved()

    def set_speech(self, body: dict) -> dict:
        """Speech recognition (Whisper) on/off, its model and device (dashboard)."""
        return self._set_side(self.speech, body)

    def set_embed(self, body: dict) -> dict:
        """Embedding model on/off and its device (dashboard)."""
        return self._set_side(self.embed, body)

    def set_image(self, body: dict) -> dict:
        """Image model on/off and its device (dashboard)."""
        return self._set_side(self.image, body)

    def _set_side(self, service, body: dict) -> dict:
        """A side model (embeddings, images) on/off and its device. A GPU it
        gets (or gives back) changes what the big models may use: they reload."""
        import threading

        if self.switching:
            return {"ok": False, "error": "a switch is running"}
        res = service.set(body)
        if not res.get("ok") or not res.get("reserve_changed"):
            return res
        self.switching = True

        def run() -> None:
            try:
                old = self.agents
                first = old[0].saved() if old else {}
                for a in old:
                    a.close()
                with self.lock:
                    RESERVED_GPUS.clear()
                    RESERVED_GPUS.update(self.side_reserved())
                    self.gpus = [d for d in usable_gpus(probe(bench=False)) if d.type == "gpu"]
                    if (self.layout in ("per_gpu", "groups") and len(self.gpus) < 2) or \
                            (self.layout == "groups" and self.check_groups(self.groups)):
                        log("Host: the GPU layout no longer fits without the embedding GPU: one model over all GPUs")
                        self.layout, self.groups = "split", []
                        try:
                            HOST_LAYOUT.write_text(json.dumps({"layout": "split"}))
                        except OSError:
                            pass
                    self.agents = self._make()
                    self._set_routes()
                log(f"Host: big models on {', '.join(g.name for g in self.gpus) or 'CPU'}"
                    + (f", embeddings/images on {', '.join(sorted(RESERVED_GPUS))}" if RESERVED_GPUS else ""))
                for i, a in enumerate(self.agents):
                    threading.Thread(target=a.watch, daemon=True).start()
                    a.restore(inherit=first if i == 0 else None)
            finally:
                self.switching = False

        threading.Thread(target=run, daemon=True).start()
        return res

    def layout_info(self) -> dict:
        return {"layout": self.layout, "switching": self.switching,
                "groups": self.groups if self.layout == "groups" else [],
                "slots": [{"id": a.id, "path": a.path} for a in self.agents],
                "gpus": [{"name": g.name, "description": g.description, "total_mb": g.total_mb} for g in self.gpus]}

    def set_layout(self, body: dict) -> dict:
        """Switches between one model over all GPUs and one per GPU. The
        models stop and load again; the first GPU (or all of them) keeps the
        model the other layout had there, if it has nothing of its own yet."""
        import threading

        layout = str(body.get("layout") or "")
        if layout not in HOST_LAYOUTS:
            return {"ok": False, "error": f"layout must be one of {', '.join(HOST_LAYOUTS)}"}
        if layout in ("per_gpu", "groups") and len(self.gpus) < 2:
            return {"ok": False, "error": "this PC has fewer than two GPUs"}
        groups = [[str(n) for n in grp] for grp in (body.get("groups") or [])] if layout == "groups" else []
        if layout == "groups":
            why = self.check_groups(groups)
            if why:
                return {"ok": False, "error": f"GPU-Gruppen: {why}"}
        if layout == self.layout and groups == (self.groups if layout == "groups" else []):
            return {"ok": True, **self.layout_info()}
        if self.switching:
            return {"ok": False, "error": "a switch is running"}
        self.switching = True

        def run() -> None:
            try:
                old = self.agents
                first = old[0].saved() if old else {}
                for a in old:
                    a.close()
                if layout == "groups" and groups != self.groups:  # other groups: their old models don't fit
                    for f in CONFIG_DIR.glob("host-grp*.json"):
                        f.unlink(missing_ok=True)
                with self.lock:
                    self.layout, self.groups = layout, groups
                    try:
                        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
                        HOST_LAYOUT.write_text(json.dumps({"layout": layout, **({"groups": groups} if groups else {})}))
                    except OSError as e:
                        log(f"Host: could not save the layout ({e})")
                    self.agents = self._make()
                    self._set_routes()
                log(f"Host: layout {layout} ({len(self.agents)} model(s))")
                for i, a in enumerate(self.agents):
                    threading.Thread(target=a.watch, daemon=True).start()
                    a.restore(inherit=first if i == 0 else None)
            finally:
                self.switching = False

        threading.Thread(target=run, daemon=True).start()
        return {"ok": True, **self.layout_info()}

    def sleep(self, asking: HostAgent) -> dict:
        """Stops every model and suspends this PC (the master wakes it by
        Wake-on-LAN; the models load again after waking up)."""
        busy = [a for a in self.agents if a.busy()]
        if busy:
            return {**asking.status(), "error": f"busy ({busy[0].state})"}
        for a in self.agents:
            a.park()
        ok, how = request_suspend()
        if not ok:
            log(f"Host: could not suspend ({how}); loading the models again")
            for a in self.agents:
                if a.assignment:
                    a.assign(a.assignment)
            return {**asking.status(), "error": f"suspend failed: {how}"}
        log(f"Host: suspending ({how})")
        return asking.status()

    def watch_resume(self) -> None:
        """Notices waking up (the wall clock jumps, the monotonic one doesn't)."""
        offset = time.time() - time.monotonic()
        while True:
            time.sleep(5)
            now_offset = time.time() - time.monotonic()
            if now_offset - offset > 20:
                for a in list(self.agents):
                    a.resumed()
            offset = now_offset

    def engine_on(self, port: Optional[int]) -> str:
        """The engine of the model on this internal port (llama, strata, ninfer, vllm, ...); "" if none."""
        if port is None:
            return ""
        for a in self.agents:
            if a.api_port == port:
                return str((a.assignment or {}).get("engine") or "llama")
        return ""

    def serves_vllm(self, port: Optional[int]) -> bool:
        """Whether the model on this internal port runs on vLLM (it answers only to its served name)."""
        return port is not None and any(a.api_port == port and (a.assignment or {}).get("engine") == "vllm"
                                        for a in self.agents)

    def backend_port(self, path: str) -> tuple[Optional[int], str]:
        """The llama-server for a request on the API port, and the path for it."""
        if path == "/embed" or path.startswith("/embed/"):
            return (EMBED_PORT if self.embed.state == "ready" else None), path[len("/embed"):] or "/"
        if path == "/speech" or path.startswith("/speech/"):
            return (SPEECH_PORT if self.speech.state == "ready" else None), path[len("/speech"):] or "/"
        if path == "/image" or path.startswith("/image/"):
            ok = self.image.state == "ready" and self.image.conf["engine"] == "sdcpp"
            return (IMAGE_PORT if ok else None), path[len("/image"):] or "/"
        if path == "/comfy" or path.startswith(("/comfy/", "/comfy?")):
            ok = self.image.state == "ready" and self.image.conf["engine"] == "comfyui"
            rest = path[len("/comfy"):] or "/"
            return (COMFY_PORT if ok else None), (rest if rest.startswith("/") else "/" + rest)
        agents = self.agents
        for a in agents:
            if a.path and (path == a.path or path.startswith(a.path + "/")):
                return a.api_port, path[len(a.path):] or "/"
        if path.startswith("/gpu") or path.startswith("/grp"):
            return None, path  # a GPU (group) of another layout
        return (agents[0].api_port if agents else None), path

    def stop(self) -> None:
        for a in self.agents:
            a.close()
        self.embed.stop()
        self.image.stop()
        self.speech.stop()


def _host_wait_for_master(args) -> None:
    """A host without the cluster key can't run models: it waits until a
    master takes it into its cluster (gives it its key), then goes on."""
    import threading
    from http.server import ThreadingHTTPServer

    got = threading.Event()
    pairing = Pairing("", args.pair_from, on_paired=lambda _k: got.set())

    def status() -> dict:
        return {"id": host_id(args.port), "host": socket.gethostname(), "state": "pairing", "v": 1,
                "release": own_version(), **pairing.status()}

    try:
        srv = ThreadingHTTPServer((args.host, args.port),
                                  _json_handler({"/status": status}, {"/pair": pairing.pair}))
    except OSError:
        die(f"Port {args.port} is busy.")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    address = args.advertise_ip or (args.host if args.host not in ("0.0.0.0", "") else lan_address())
    adv = None
    if not args.no_advertise:
        adv = Advertiser(HOST_TYPE, f"MyrmidLM Host {socket.gethostname()}", args.port,
                         {"id": host_id(args.port), "host": socket.gethostname(), "api": str(args.api_port),
                          "v": "1", "pair": "1"}, address)
        adv.start()
    log("No cluster key yet: waiting for a master to take this host into its cluster"
        + (f" (only {args.pair_from})" if args.pair_from else " (in the next hour; then restart the service)"))
    while not got.wait(5):
        if not pairing.waiting:
            die("No master took this host in the first hour. Restart the service, or give it the key: "
                "--key-file (on the master: myrmid key)")
    if adv:
        adv.stop()
    srv.shutdown()
    srv.server_close()


def hmac_eq(a: str, b: str) -> bool:
    import hmac

    return hmac.compare_digest(a.encode(), b.encode())


def _send_json(h, code: int, obj: dict, extra: Optional[dict] = None) -> None:
    body = json.dumps(obj).encode()
    h.send_response(code)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(body)))
    for k, v in (extra or {}).items():
        h.send_header(k, v)
    h.end_headers()
    h.wfile.write(body)


def _given_key(h) -> str:
    """The key a request brings: Bearer header or (browser, ComfyUI) the myrmid_comfy cookie."""
    auth = h.headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    from http.cookies import SimpleCookie

    try:
        c = SimpleCookie(h.headers.get("Cookie") or "")
        return c["myrmid_comfy"].value if "myrmid_comfy" in c else ""
    except Exception:  # noqa: BLE001 - a broken cookie is no key
        return ""


def _is_ws(h) -> bool:
    return "websocket" in (h.headers.get("Upgrade") or "").lower()


def _ws_tunnel(h, host: str, port: int, path: str, extra: dict) -> None:
    """Passes a WebSocket (ComfyUI's /ws) on: sends the upgrade request on,
    then copies bytes both ways until one side closes."""
    import threading

    try:
        up = socket.create_connection((host, port), timeout=10)
    except OSError as e:
        return _send_json(h, 502, {"error": {"message": f"not reachable: {e}"}})
    lines = [f"GET {path} HTTP/1.1", f"Host: {host}:{port}"]
    for k in ("Upgrade", "Connection", "Sec-WebSocket-Key", "Sec-WebSocket-Version",
              "Sec-WebSocket-Extensions", "Sec-WebSocket-Protocol"):
        v = h.headers.get(k)
        if v:
            lines.append(f"{k}: {v}")
    lines += [f"{k}: {v}" for k, v in extra.items()]
    up.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
    up.settimeout(None)
    h.connection.settimeout(None)
    h.close_connection = True

    def down() -> None:
        try:
            while True:
                d = up.recv(65536)
                if not d:
                    break
                h.connection.sendall(d)
        except OSError:
            pass
        finally:
            try:
                h.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
    t = threading.Thread(target=down, daemon=True)
    t.start()
    try:
        while True:
            d = h.rfile.read1(65536)
            if not d:
                break
            up.sendall(d)
    except (OSError, ValueError):
        pass
    finally:
        try:
            up.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        up.close()
    t.join(timeout=5)


def _relay(h, host: str, port: int, method: str, path: str, headers: dict, body: Optional[bytes],
           timeout: int = 900) -> None:
    """Passes one HTTP request on and streams the answer back (chunked)."""
    import http.client

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
        except OSError as e:
            return _send_json(h, 502, {"error": {"message": f"not reachable: {e}"}})
        try:
            h.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                    h.send_header(k, v)
            h.send_header("Transfer-Encoding", "chunked")
            h.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                h.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                h.wfile.flush()
            h.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            h.close_connection = True
    finally:
        conn.close()


PASS_HEADERS = ("content-type", "accept", "range", "if-none-match", "if-modified-since")


def comfy_generate(e: dict, body: dict) -> tuple[int, dict]:
    """An OpenAI image request (/v1/images/generations) run on a host's
    ComfyUI with the model's built-in workflow: queue it, wait for it, fetch
    the pictures. Lets Open WebUI and any OpenAI client use ComfyUI."""
    import base64
    import urllib.error
    import urllib.request

    model = e.get("model") or ""
    if model not in IMAGE_MODELS:
        return 503, {"error": {"message": f"unbekanntes Bildmodell {model!r} auf {e['where']}"}}
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        return 400, {"error": {"message": "prompt fehlt", "type": "invalid_request_error"}}
    w = h = 0
    m = re.match(r"^(\d{3,4})x(\d{3,4})$", str(body.get("size") or ""))
    if m:
        w, h = (max(256, min(2048, int(x) // 16 * 16)) for x in m.groups())
    try:
        n = int(body.get("n") or 1)
    except (TypeError, ValueError):
        n = 1
    wf = comfy_workflow(model, prompt, w, h, n, int(body.get("seed") or 0) if str(body.get("seed") or "").isdigit()
                        else 0, str(body.get("negative_prompt") or ""))
    hdr = {"Content-Type": "application/json", **({"Authorization": f"Bearer {e['key']}"} if e.get("key") else {})}
    base = e["base"].rstrip("/")

    def call(path: str, data: Optional[dict] = None, raw: bool = False, timeout: int = 30):
        req = urllib.request.Request(base + path, data=json.dumps(data).encode() if data is not None else None,
                                     headers=hdr)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read() if raw else json.loads(r.read() or b"{}")

    try:
        pid = call("/prompt", {"prompt": wf, "client_id": "myrmid-" + secrets.token_hex(4)})["prompt_id"]
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")[:600]
        return 400 if err.code == 400 else 502, {"error": {"message": f"ComfyUI lehnt den Auftrag ab: {detail}"}}
    except (OSError, ValueError, KeyError) as err:
        return 502, {"error": {"message": f"ComfyUI auf {e['where']} nicht erreichbar: {err}"}}
    deadline = time.time() + 900
    entry = None
    while time.time() < deadline:
        try:
            hist = call(f"/history/{pid}")
        except (OSError, ValueError):
            hist = {}
        entry = hist.get(pid)
        st = (entry or {}).get("status") or {}
        if st.get("status_str") == "error":
            msgs = [m[1].get("exception_message", "") for m in st.get("messages") or []
                    if isinstance(m, list) and len(m) > 1 and m[0] == "execution_error" and isinstance(m[1], dict)]
            return 500, {"error": {"message": "ComfyUI: " + ("; ".join(x for x in msgs if x) or "Fehler beim Erzeugen")}}
        if entry and (st.get("completed") or entry.get("outputs")):
            break
        time.sleep(1)
    else:
        return 504, {"error": {"message": "ComfyUI: keine Antwort nach 15 Minuten"}}
    data = []
    for img in ((entry.get("outputs") or {}).get("7") or {}).get("images") or []:
        from urllib.parse import urlencode

        q = urlencode({"filename": img.get("filename", ""), "subfolder": img.get("subfolder", ""),
                       "type": img.get("type", "output")})
        try:
            data.append({"b64_json": base64.b64encode(call(f"/view?{q}", raw=True, timeout=60)).decode()})
        except OSError as err:
            return 502, {"error": {"message": f"ComfyUI: Bild nicht abrufbar: {err}"}}
    if not data:
        return 500, {"error": {"message": "ComfyUI: kein Bild erzeugt"}}
    return 200, {"created": int(time.time()), "data": data}


def served_request_body(raw: bytes, served: str) -> bytes:
    """A request for an engine that answers only to its own model name (vLLM, ninfer): its "model" becomes that
    name (clients and the router send the cluster's names: myrmid, big, qwen32, ...; such an engine would answer
    404 "model ... not found" to any other)."""
    try:
        body = json.loads(raw)
    except ValueError:
        return raw
    if not served or not isinstance(body, dict) or "model" not in body or body.get("model") == served:
        return raw
    body["model"] = served
    return json.dumps(body).encode()


def vllm_request_body(raw: bytes) -> bytes:
    return served_request_body(raw, VLLM_SERVED)


_SERVED_IDS: dict = {}  # port -> (time, model id the engine reports)


def served_model_id(port: int, auth: str) -> str:
    """The model id an engine on this port reports on /v1/models (ninfer: the artifact's name), cached a minute."""
    hit = _SERVED_IDS.get(port)
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    import http.client
    mid = ""
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/v1/models", headers={"Authorization": auth} if auth else {})
        r = conn.getresponse()
        if r.status == 200:
            data = (json.loads(r.read() or b"{}").get("data") or [])
            mid = str((data[0] or {}).get("id") or "") if data else ""
        conn.close()
    except (OSError, ValueError, AttributeError):
        mid = ""
    if mid:
        _SERVED_IDS[port] = (time.time(), mid)
    return mid


def _host_proxy_handler(node: HostNode):
    """The host's API port: passes each request to the llama-server it is for
    (streaming, like the router), so per-GPU models need no extra ports."""
    import http.client
    from http.server import BaseHTTPRequestHandler

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _pass(self, method: str) -> None:
            side = self.path.startswith(("/image", "/comfy", "/speech"))  # these engines have no key of their own
            if side and not hmac_eq(_given_key(self), node.key):
                return _send_json(self, 401, {"error": {"message": "invalid api key"}})
            port, path = node.backend_port(self.path)
            if side and port and _is_ws(self):
                return _ws_tunnel(self, "127.0.0.1", port, path, {})
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else None
            if raw and method == "POST" and not side:
                engine = node.engine_on(port)
                if engine == "vllm":
                    raw = vllm_request_body(raw)
                elif engine == "ninfer":
                    raw = served_request_body(raw, served_model_id(port, self.headers.get("Authorization", "")))
            if port is None:
                body = b'{"error":{"message":"no model on this path"}}'
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() in ("content-type", "accept", "authorization")
                       or (side and k.lower() in PASS_HEADERS)}
            making = method == "POST" and self.path.startswith("/image/")  # sd-server makes the image while we wait
            hearing = method == "POST" and self.path.startswith("/speech/")
            if making:
                node.image.begin()
            if hearing:
                node.speech.begin()
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
            try:
                try:
                    conn.request(method, path, body=raw, headers=headers)
                    resp = conn.getresponse()
                except OSError as e:
                    body = json.dumps({"error": {"message": f"model not running: {e}"}}).encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                try:
                    self.send_response(resp.status)
                    for k, v in resp.getheaders():
                        if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                            self.send_header(k, v)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        chunk = resp.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True  # client went away; closing the backend stops generating
            finally:
                conn.close()
                if making:
                    node.image.end()
                if hearing:
                    node.speech.end()

        def do_GET(self):
            self._pass("GET")

        def do_POST(self):
            self._pass("POST")

        def do_PUT(self):
            self._pass("PUT")

        def do_DELETE(self):
            self._pass("DELETE")

        def do_PATCH(self):
            self._pass("PATCH")

    return H


def cmd_host(args) -> None:
    import threading

    key = read_cluster_key(args.key, args.key_file)
    if not key:
        _host_wait_for_master(args)  # returns with the key a master gave this PC
        key = read_cluster_key(args.key, args.key_file)
    node = HostNode(args, key)
    if not _start_http(args.host, args.port, _json_handler(node.get_routes, node.post_routes, key=key)):
        die(f"Port {args.port} is busy.")
    if not _start_http(args.host, args.api_port, _host_proxy_handler(node)):
        die(f"Port {args.api_port} is busy.")
    devices = probe(bench=True)
    gpus = usable_gpus(devices)
    address = args.advertise_ip or (args.host if args.host not in ("0.0.0.0", "") else lan_address())
    vram = sum(d.total_mb for d in gpus if d.type == "gpu")
    node.mac, node.bcast = iface_info(address)
    gpu_txt = ", ".join(sorted({d.description for d in gpus})) or "CPU"
    log(f"Host {socket.gethostname()}: control API on {address}:{args.port}, models in "
        f"{Path(args.models_dir).expanduser()}, API on port {args.api_port}; {gpu_txt}; "
        + ({"per_gpu": "one model per GPU", "groups": f"one model per GPU group {node.groups}"}
           .get(node.layout, "one model over all GPUs")))
    if not any(d.type == "gpu" for d in gpus) and shutil.which("nvidia-smi"):
        try:
            n_nv = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout.count("GPU ")
        except (OSError, subprocess.TimeoutExpired):
            n_nv = 0
        if n_nv:
            log(f"Host: nvidia-smi sees {n_nv} NVIDIA GPU(s), but this build of llama.cpp has no CUDA (built before "
                "the driver ran?). Run install.sh again: it builds with CUDA now (or: --backends cuda).")
    advs = []
    if not args.no_advertise:
        adv = Advertiser(HOST_TYPE, f"MyrmidLM Host {socket.gethostname()}", args.port,
                         {"id": host_id(args.port), "host": socket.gethostname(), "api": str(args.api_port),
                          "gpu": gpu_txt[:120], "vram": str(vram), "v": "1",
                          **({"mac": node.mac, "bcast": node.bcast} if node.mac else {})}, address)
        adv.start()
        advs.append(adv)
    NetWatch(advs, fixed=bool(args.advertise_ip) or args.host not in ("0.0.0.0", "")).start()
    node.start()

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not stopping:
        time.sleep(0.5)
    node.stop()
    for a in advs:
        a.stop()


def cmd_key(args) -> None:
    """Prints the master's API key, which hosts use as the cluster key: the
    service's (installed with the script) if there is one, else this user's."""
    for service in (Path("/var/lib/myrmid/myrmid/api_key"), Path("/var/lib/private/myrmid/myrmid/api_key"),
                    # before the rename, or moved by install.sh but the service hasn't started since:
                    Path("/var/lib/private/myrmid/privatelm-node/api_key"),
                    Path("/var/lib/privatelm-node/privatelm-node/api_key")):
        try:
            if service.is_file():
                print(service.read_text().strip())
                return
        except OSError:
            die(f"{service} is the service's key; read it with sudo: sudo {sys.argv[0]} key")
    print(_api_key())


# ── Router ───────────────────────────────────────────────────────────────────
#
# With a fast model (--fast-model or --fast-url), serve puts a router on the
# public API port: one endpoint, one model name, and each request goes to
# the fast model (short, simple) or the big one (everything else). The big
# model may be split across workers; the fast one runs on a single device,
# so simple answers come back with no network round trips.
#
# Overrides per request: model "fast" or "big", or header X-Myrmid-Route.
# On/off and the decision method can be changed live from the dashboard.

ROUTER_STATE = CONFIG_DIR / "router.json"

HARD_WORDS = re.compile(
    r"(```|\b(code|programm\w*|skript|script|funktion|function|klasse|class|debug\w*|bug|fehler\w*|"
    r"refactor\w*|implementier\w*|analys\w*|analyz\w*|vergleich\w*|compare|beweis\w*|prove|herleit\w*|"
    r"berechn\w*|calculate|schritt für schritt|step by step|ausführlich|in detail|entwirf|entwurf|design|"
    r"architektur|architecture|strategie|strategy|konzept|zusammenfass\w*|summari[sz]\w*|übersetze den|"
    r"translate the following|review|optimier\w*|sql|regex|kubernetes|ansible|docker|yaml|json)\b)",
    re.IGNORECASE)
ROUTER_PROMPT = (
    "Du entscheidest, welches Sprachmodell eine Anfrage beantwortet. Antworte nur mit einem "
    "Buchstaben: E, wenn ein kleines Modell sie gut beantworten kann (Smalltalk, kurze Fakten, "
    "kurze Umformulierungen, einfache Fragen), S, wenn sie ein großes Modell braucht "
    "(Programmieren, Analyse, Mathematik, lange Texte, mehrstufiges Denken, Fachwissen).")


def _message_text(content) -> tuple[str, bool]:
    """Text of a message content, and whether it carries an image."""
    if isinstance(content, str):
        return content, False
    text, image = [], False
    for part in content or []:
        if isinstance(part, dict):
            if part.get("type") == "text":
                text.append(part.get("text", ""))
            elif part.get("type") in ("image_url", "input_image", "image"):
                image = True
    return "\n".join(text), image


OPENWEBUI_TASKS = (  # Open WebUI's task prompts ("### Task: ..."), what they make
    ("title", "Titel"), ("tags", "Tags"), ("follow-up", "Folgefragen"), ("follow_up", "Folgefragen"),
    ("search quer", "Suchanfragen"), ("queries", "Suchanfragen"), ("autocomplet", "Vervollständigen"),
    ("emoji", "Emoji"), ("image prompt", "Bildbeschreibung"))


_HOSTNAMES: dict = {}


def client_ip(handler) -> str:
    """The asking machine: the peer, or the first X-Forwarded-For address when a proxy in the LAN passes it on."""
    ip = str(handler.client_address[0] or "")
    fwd = (handler.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
    if fwd and (ip.startswith(("127.", "10.", "192.168.", "::1", "fd", "::ffff:")) or re.match(r"172\.(1[6-9]|2\d|3[01])\.", ip)):
        ip = fwd
    return ip[7:] if ip.startswith("::ffff:") else ip


def client_host(ip: str) -> str:
    """The short host name of an address from reverse DNS (the router's names in a LAN); looked up once, in the
    background: the first answers show the address only."""
    if not ip:
        return ""
    if ip not in _HOSTNAMES:
        import threading

        _HOSTNAMES[ip] = ""

        def look() -> None:
            try:
                name = socket.gethostbyaddr(ip)[0]
            except (OSError, UnicodeError):
                return
            if name and name != ip and not re.match(r"^[\d.]+$|:", name):
                _HOSTNAMES[ip] = name.split(".")[0]

        threading.Thread(target=look, daemon=True).start()
    return _HOSTNAMES[ip]


def client_name(ua: str) -> str:
    """Who asked, from the User-Agent, short: what the monitor shows."""
    u = ua.lower()
    for key, name in (("openwebui", "Open WebUI"), ("open-webui", "Open WebUI"), ("hermes", "Hermes"),
                      ("chapper", "Chapper"), ("opencode", "opencode"), ("myrmid", "Dashboard"), ("curl", "curl"),
                      ("python-requests", "Python"), ("openai/python", "OpenAI-SDK (Python)"),
                      ("openai/js", "OpenAI-SDK (JS)"), ("aiohttp", "aiohttp")):
        if key in u:
            return name
    return ua.split("/")[0][:24] if ua else ""


def background_task(body: dict) -> str:
    """A client's background job instead of a question from a person: Open WebUI asks with a prompt that starts
    "### Task:" for a chat's title, tags, follow-up questions, search queries. Returns what it makes, "" if none."""
    msgs = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(msgs, list) or not msgs:
        return ""
    last = next((m for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "user"), None)
    text = _message_text(last.get("content"))[0] if last else ""
    if not re.match(r"\s*#{2,4}\s*Task\s*:", text):
        return ""
    head = text[:400].lower()
    return next((name for key, name in OPENWEBUI_TASKS if key in head), "Open WebUI")


def host_gpu_temp(st: dict) -> float:
    """A host's hottest GPU from its status (a GPU or group card: only its own cards), 0 if unknown."""
    gpus = ((st.get("stats") or {}).get("gpus") or [])
    own = st.get("nv_index")
    if own:
        gpus = [g for g in gpus if g.get("index") in own] or gpus
    temps = [float(g.get("temp_c") or 0) for g in gpus if g.get("temp_c")]
    return max(temps) if temps else 0.0


@dataclass
class Backend:
    name: str  # role: "big", "fast", or "extra" (only by its model name)
    base: str  # http://host:port
    key: str
    label: str  # model name for display
    healthy: bool = False
    status: str = "starting"
    group: str = ""  # name clients can ask for (model field or header)
    where: str = "Master"  # machine
    source: str = "local"  # "local" or the host's id
    ctx: int = 0
    inflight: int = 0  # requests running now
    served: int = 0
    asleep: bool = False  # a host that sleeps (or is off) and can be woken
    est_tps: float = 0.0  # the planner's estimate (tokens/s)
    ctx_at: float = 0.0  # when ctx was last read from the server
    tps: float = 0.0  # measured on requests it ran alone (moving average)
    upstream_model: str = ""  # external server: the model name it wants in requests
    vision: Optional[bool] = None  # reads images (from the server's /props; None: not known yet)
    efforts: dict = field(default_factory=dict)  # reasoning_effort a client sends -> one its template takes
    effort: str = ""  # the thinking level for requests that name none (dashboard)
    temp: float = 0.0  # its hottest GPU (°C; 0: not known): of equally busy ones, the cooler one answers

    @property
    def speed(self) -> float:
        return self.tps or self.est_tps


ROLE_WORDS = {"fast": ("fast", "schnell", "small"), "big": ("big", "large", "groß", "gross")}

# Routing by examples: a small embedding model compares each request with
# example sentences; the closest category decides (fast, big, or a model by
# its client name, e.g. a coder model for code). Edited in the dashboard.
ROUTER_EXAMPLES = CONFIG_DIR / "router-examples.json"
ROUTER_EXTERNAL = CONFIG_DIR / "external.json"  # other OpenAI servers in the router (Strata, vLLM, ...)
ROUTER_SUBJECTS = CONFIG_DIR / "router-subjects.json"  # subjects (programming, reports ...) -> a model by name
STATS_FILE = CONFIG_DIR / "stats.json"  # the router's use over time: per day, hour, model, key, client; last requests
STATS_DAYS, STATS_HOURS, STATS_RECENT = 400, 72, 300
STATS_FIELDS = ("n", "prompt", "reused", "output", "pp_ms", "tg_ms", "secs", "errors", "images", "compress", "ttft_s", "ttft_n")
STATS_MAX_FIELDS = ("fill_max",)  # kept as the highest value, not summed
COMPRESS_FROM = 0.4  # a prompt at least this full (share of the context) that shrinks to
COMPRESS_TO = 0.5    # at most this share of itself on the next request of the same client: "komprimiert?"
COMPRESS_WITHIN_S = 3 * 3600
API_KEYS = CONFIG_DIR / "api-keys.json"  # the router's keys beside the master's own: name, hash, use (0600)
API_KEY_DAYS = 400  # how many days of use per key are kept (a year and a bit, for "30 Tage" and the year)
# Subjects: a request whose text has the subject's words goes to its model (by name). Off until switched on, and a
# subject without a target does nothing.
DEFAULT_SUBJECTS = {
    "enabled": False, "ask_fast": False,
    "subjects": [
        {"name": "Programmieren", "target": "", "keywords": [
            "code", "programm", "python", "javascript", "typescript", "java", "rust", "golang", "c++", "c#", "php",
            "bash", "shell", "skript", "script", "funktion", "function", "klasse", "class", "methode", "bug",
            "stacktrace", "traceback", "exception", "compiler", "kompilier", "sql", "regex", "api", "json", "yaml",
            "docker", "kubernetes", "git", "refactor", "refaktor", "unit test", "debug", "html", "css", "react"]},
        {"name": "Berichte", "target": "", "keywords": [
            "bericht", "report", "zusammenfassung", "zusammenfassen", "protokoll", "dokumentation", "analyse",
            "auswertung", "präsentation", "management summary", "stellungnahme", "konzept", "angebot"]},
    ],
}
EMBED_MODEL = "ggml-org/embeddinggemma-300M-GGUF:Q8_0"  # 300 MB, many languages, runs on the CPU
DEFAULT_EXAMPLES = {
    "threshold": 0.05,
    "categories": [
        {"name": "leicht", "target": "fast", "examples": [
            "Was ist die Hauptstadt von Frankreich?", "Übersetze das ins Englische.",
            "Fasse diesen Absatz in einem Satz zusammen.", "Korrigiere die Rechtschreibung.",
            "Wie spät ist es in New York?", "Schreib eine kurze Antwort auf diese Mail.",
            "What does this word mean?", "Give me a synonym for fast."]},
        {"name": "schwer", "target": "big", "examples": [
            "Refaktoriere dieses Modul und erkläre die Änderungen.", "Finde den Fehler in diesem Code.",
            "Entwirf eine Architektur für ein verteiltes System.", "Beweise, dass die Aussage stimmt.",
            "Vergleiche die Vor- und Nachteile und gib eine begründete Empfehlung.",
            "Schreib ein Skript, das die Logdateien auswertet und Berichte erstellt.",
            "Analyze this contract and list the risks.", "Plan the migration step by step."]},
    ],
}


class NoVision(Exception):
    """The request has images, and the model it may go to can't read them."""


def port_open(addr: str, port, timeout: float = 1.5) -> bool:
    """The PC takes a TCP connection (it is on, even if its answers are slow)."""
    try:
        with socket.create_connection((addr, int(port)), timeout=timeout):
            return True
    except (OSError, ValueError):
        return False


def has_images(body: dict) -> bool:
    return any(_message_text(m.get("content"))[1] for m in body.get("messages") or [] if isinstance(m, dict))


class ContextTooLong(Exception):
    """No model the request may go to has room for it."""

    def __init__(self, need: int, biggest: int, what: str):
        super().__init__(f"{what}: about {need} tokens, the largest context is {biggest}")
        self.need, self.biggest, self.what = need, biggest, what


class Embedder:
    """The router's embedding model: its own small llama-server on the CPU of
    the master, started (and downloaded) the first time routing by examples
    is switched on."""

    def __init__(self, port: int):
        import threading

        self.port = port
        self.state, self.error = "off", ""
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self.cache: dict[str, list[float]] = {}

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def ensure(self) -> None:
        import threading

        with self.lock:
            if self.state in ("downloading", "loading", "ready"):
                return
            self.state, self.error = "downloading", ""
        threading.Thread(target=self._start, daemon=True).start()

    def _start(self) -> None:
        try:
            dest = Path("/srv/models") if os.access("/srv/models", os.W_OK) else CONFIG_DIR / "models"
            path = Path(env("EMBED_MODEL") or "")
            if not path.is_file():
                path = fetch_model(env("EMBED_MODEL") or EMBED_MODEL, dest, quiet=True)
            self.state = "loading"
            cmd = [str(find_bin("llama-server")), "-m", str(path), "--embeddings", "--pooling", "mean", "--host", "127.0.0.1",
                   "--port", str(self.port), "-ngl", "0", "-c", "2048", "-b", "2048", "-ub", "2048",
                   "--threads", str(max(1, min(4, (os.cpu_count() or 2) // 2)))]
            log(f"Router: embedding model {path.name} on the CPU (port {self.port})")
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not _wait_healthy(self.base, self.proc, timeout=300):
                raise RuntimeError("the embedding model did not start")
            self.state = "ready"
        except Exception as e:  # noqa: BLE001 - routing falls back to the rules
            self.state, self.error = "error", str(e)[:300]
            log(f"Router: embedding model failed: {e}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Normalized vectors; examples stay cached."""
        import math
        import urllib.request

        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            req = urllib.request.Request(self.base + "/v1/embeddings",
                                         data=json.dumps({"input": todo}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                data = json.loads(r.read())["data"]
            for t, d in zip(todo, sorted(data, key=lambda x: x.get("index", 0))):
                v = d["embedding"]
                n = math.sqrt(sum(x * x for x in v)) or 1.0
                self.cache[t] = [x / n for x in v]
            if len(self.cache) > 2000:  # requests come and go, examples stay
                self.cache = {k: v for k, v in list(self.cache.items())[-1000:]}
        return [self.cache[t] for t in texts]


GUARD_FILE = CONFIG_DIR / "guard.json"
GUARD_MODES = ("off", "report", "mask", "block")
GUARD_MODE_DE = {"off": "aus", "report": "nur melden", "mask": "maskieren", "block": "maskieren und sperren"}


class Guard:
    """The check hook: before a chat request goes to a model, its text goes to a check service (e.g. Formica's
    Presidio guard) by the "Myrmid-Prüfhaken v1" protocol:

        POST <url>  {"version": 1, "mode": "report|mask|block", "texts": ["…", …], "key": "<key name>"}
        answer      {"texts": ["…", …] (masked, same order; optional), "findings": [{"type": "IBAN", "count": 2}],
                     "block": false, "reason": ""}

    The mode is set for all requests and per API key. "mask" sends the masked texts on to the model, "block"
    also refuses a request the service marks as block (e.g. a prompt injection). Which texts: only what came
    after the model's last answer (default) or the whole conversation. If the service doesn't answer:
    let the request through (default) or refuse it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.conf = {"url": "", "mode": "off", "admin": "off", "fail": "open", "scope": "new", "timeout_s": 8,
                     "token": "", "keys": {}}
        try:
            got = json.loads(GUARD_FILE.read_text())
            if isinstance(got, dict):
                self.conf.update({k: v for k, v in got.items() if k in self.conf})
        except (OSError, ValueError):
            pass
        self.last = {"t": 0, "ok": None, "error": ""}

    def mode_for(self, kid: str) -> str:
        c = self.conf
        if not c.get("url"):
            return "off"
        if kid == "admin" or not kid:
            m = c.get("admin") or "off"
        else:
            m = (c.get("keys") or {}).get(kid) or c.get("mode") or "off"
        return m if m in GUARD_MODES else "off"

    @staticmethod
    def _slots(body: dict, scope: str) -> list:
        """Where the texts are: (container, key) pairs, so masked text goes back to the same place."""
        out = []
        msgs = body.get("messages")
        if isinstance(msgs, list):
            start = 0
            if scope != "all":  # only what came after the model's last answer: the new input
                for i in range(len(msgs) - 1, -1, -1):
                    if isinstance(msgs[i], dict) and msgs[i].get("role") == "assistant":
                        start = i + 1
                        break
            for m in msgs[start:]:
                if not isinstance(m, dict) or m.get("role") == "assistant":
                    continue
                c = m.get("content")
                if isinstance(c, str) and c.strip():
                    out.append((m, "content"))
                elif isinstance(c, list):
                    out.extend((part, "text") for part in c
                               if isinstance(part, dict) and part.get("type") in ("text", "input_text")
                               and isinstance(part.get("text"), str) and part["text"].strip())
        elif isinstance(body.get("prompt"), str) and body["prompt"].strip():
            out.append((body, "prompt"))
        return out

    def check(self, kid: str, key_name: str, body: dict, mode: str = "") -> tuple[Optional[bytes], str, str]:
        """(new raw body or None, why refused or "", note for the monitor)."""
        mode = mode or self.mode_for(kid)
        if mode == "off":
            return None, "", ""
        c = self.conf
        slots = self._slots(body, c.get("scope") or "new")
        if not slots:
            return None, "", ""
        req = {"version": 1, "mode": mode, "texts": [box[k] for box, k in slots], "key": key_name or kid}
        headers = {"Content-Type": "application/json"}
        if c.get("token"):
            headers["Authorization"] = "Bearer " + str(c["token"])
        try:
            r = urllib.request.Request(str(c["url"]), json.dumps(req).encode(), headers)
            with urllib.request.urlopen(r, timeout=float(c.get("timeout_s") or 8)) as resp:
                ans = json.loads(resp.read() or b"{}")
            self.last = {"t": int(time.time()), "ok": True, "error": ""}
        except (OSError, ValueError) as e:
            self.last = {"t": int(time.time()), "ok": False, "error": str(e)[:200]}
            if c.get("fail") == "closed":
                return None, "Die Datenschutz-Prüfung ist gerade nicht erreichbar; die Anfrage wurde nicht gesendet.", \
                    "Prüfung nicht erreichbar, gesperrt"
            return None, "", "Prüfung nicht erreichbar, durchgelassen"
        finds = [f for f in (ans.get("findings") or []) if isinstance(f, dict)]
        total = sum(int(f.get("count") or 1) for f in finds)
        kinds = ", ".join(sorted({str(f.get("type") or "?") for f in finds}))[:120]
        if ans.get("block") and mode == "block":
            why = str(ans.get("reason") or "von der Prüfung gesperrt")[:200]
            return None, f"Anfrage gesperrt: {why}", f"Prüfung: gesperrt ({why})"
        note = ""
        if ans.get("block"):
            note = f"Prüfung: würde sperren ({str(ans.get('reason') or '')[:80]})"
        new = None
        texts = ans.get("texts")
        if mode in ("mask", "block") and isinstance(texts, list) and len(texts) == len(slots) and total:
            for (box, k), t in zip(slots, texts):
                if isinstance(t, str):
                    box[k] = t
            new = json.dumps(body, ensure_ascii=False).encode()
            note = note or f"Prüfung: {total} maskiert ({kinds})"
        elif total:
            note = note or f"Prüfung: {total} gefunden ({kinds})"
        return new, "", note

    def api(self, body: dict, keys: dict) -> dict:
        act = str(body.get("action") or "get")
        with self.lock:
            if act == "set":
                c = dict(self.conf)
                url = str(body.get("url") or "").strip()
                if url and not re.match(r"^https?://[^\s]+$", url):
                    return {"error": "Adresse mit http:// oder https:// angeben"}
                c["url"] = url
                for f, allowed in (("mode", GUARD_MODES), ("admin", GUARD_MODES), ("fail", ("open", "closed")),
                                   ("scope", ("new", "all"))):
                    v = str(body.get(f) or c.get(f))
                    if v not in allowed:
                        return {"error": f"ungültiger Wert für {f}"}
                    c[f] = v
                try:
                    c["timeout_s"] = max(1, min(int(body.get("timeout_s") or c.get("timeout_s") or 8), 60))
                except (TypeError, ValueError):
                    return {"error": "Zeitlimit in Sekunden"}
                if "token" in body and body.get("token") != "***":
                    c["token"] = str(body.get("token") or "")[:300]
                ks = {}
                for kid, m in (body.get("keys") or {}).items():
                    if kid in keys and m in GUARD_MODES:
                        ks[kid] = m
                c["keys"] = ks
                try:
                    GUARD_FILE.parent.mkdir(parents=True, exist_ok=True)
                    tmp = GUARD_FILE.with_suffix(".tmp")
                    tmp.write_text(json.dumps(c, indent=2, ensure_ascii=False))
                    os.chmod(tmp, 0o600)
                    os.replace(tmp, GUARD_FILE)
                except OSError as e:
                    return {"error": f"nicht gespeichert: {e}"}
                self.conf = c
                log(f"Prüfhaken: {c['url'] or 'aus'}, Standard {c['mode']}")
        if act == "test":
            if not self.conf.get("url"):
                return {"ok": False, "error": "erst eine Adresse speichern"}
            sample = {"messages": [{"role": "user", "content": str(body.get("text") or
                      "Bitte überweise 500 € an Max Mustermann, IBAN DE89 3704 0044 0532 0130 00, max@example.com")[:4000]}]}
            new, why, note = self.check("admin", "Test", sample, mode="mask")
            return {"ok": self.last.get("ok") is True, "note": note or "nichts gefunden",
                    "error": why or self.last.get("error") or "", "masked": sample["messages"][0]["content"]}
        c = dict(self.conf)
        c["token"] = "***" if c.get("token") else ""
        return {"conf": c, "last": self.last, "modes": GUARD_MODE_DE,
                "keys": [{"id": kid, "name": k.get("name") or kid} for kid, k in keys.items()]}


SAMPLING_FILE = CONFIG_DIR / "sampling.json"
SAMPLING_KEYS = {"temperature": (0.0, 2.0), "top_p": (0.0, 1.0), "top_k": (0, 1000), "min_p": (0.0, 1.0),
                 "repeat_penalty": (0.5, 2.0), "presence_penalty": (-2.0, 2.0), "frequency_penalty": (-2.0, 2.0)}


class Sampling:
    """Sampling values per model (its name for clients): how the next token is drawn. "default" fills in what a
    client doesn't send, "force" also replaces what it sends. Nothing set: the request goes as it came (Strata
    then uses the model card's values itself)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        try:
            got = json.loads(SAMPLING_FILE.read_text())
            self.conf = got if isinstance(got, dict) else {}
        except (OSError, ValueError):
            self.conf = {}

    def apply(self, name: str, body: dict) -> str:
        """Changes body in place; returns a note for the monitor ("" when nothing changed)."""
        c = self.conf.get(name) or {}
        vals = {k: v for k, v in (c.get("values") or {}).items() if k in SAMPLING_KEYS}
        if not vals:
            return ""
        force = c.get("mode") == "force"
        changed = []
        for k, v in vals.items():
            if force or body.get(k) is None:
                if body.get(k) != v:
                    body[k] = v
                    changed.append(k)
        if changed and "repeat_penalty" in changed:
            body.setdefault("repetition_penalty", body["repeat_penalty"])  # vLLM's name for it
        return ("Sampling " + ("erzwungen" if force else "ergänzt") + ": " + ", ".join(changed)) if changed else ""

    def api(self, body: dict, names: list) -> dict:
        if str(body.get("action") or "get") == "set":
            name = str(body.get("model") or "").strip()[:120]
            if not name:
                return {"error": "Modell angeben"}
            vals = {}
            for k, (lo, hi) in SAMPLING_KEYS.items():
                v = (body.get("values") or {}).get(k)
                if v in (None, ""):
                    continue
                try:
                    v = float(str(v).replace(",", "."))
                except ValueError:
                    return {"error": f"{k}: Zahl erwarten"}
                if not lo <= v <= hi:
                    return {"error": f"{k}: Wert zwischen {lo:g} und {hi:g}"}
                vals[k] = int(v) if k == "top_k" else round(v, 4)
            mode = body.get("mode") if body.get("mode") in ("default", "force") else "default"
            with self.lock:
                if vals:
                    self.conf[name] = {"mode": mode, "values": vals}
                else:
                    self.conf.pop(name, None)
                try:
                    SAMPLING_FILE.parent.mkdir(parents=True, exist_ok=True)
                    tmp = SAMPLING_FILE.with_suffix(".tmp")
                    tmp.write_text(json.dumps(self.conf, indent=2, ensure_ascii=False))
                    os.replace(tmp, SAMPLING_FILE)
                except OSError as e:
                    return {"error": f"nicht gespeichert: {e}"}
            log(f"Sampling {name}: {mode} {vals or 'aus'}")
        return {"conf": self.conf, "models": names, "keys": list(SAMPLING_KEYS)}


class Router:
    """One endpoint in front of every model: the master's own (big, and the
    optional fast one) and those the hosts load. Requests go by model name
    when they ask for one, else by the rules (fast or big); within a group
    the backend with the fewest running requests gets the next one."""

    def __init__(self, backends: list[Backend], fast_ctx: int, enabled: bool, mode: str,
                 public_name: str, key: str):
        import threading

        self.backends = list(backends)
        self.embedders: list[dict] = []  # hosts with an embedding model: base URL, key, where
        self.embed_next = 0
        self.imagers: list[dict] = []  # hosts with an image model (sd-server)
        self.image_next = 0
        self.fast_ctx = fast_ctx
        self.enabled, self.mode = enabled, mode
        self.public_name, self.key = public_name, key
        self.lock = threading.Lock()
        self.counts = {"fast": 0, "big": 0, "extra": 0}
        self.recent: list[dict] = []
        self.on_timings = None  # callback(timings) for requests the master's big model ran alone
        # The dashboard's monitor: the last requests with their tokens and speeds.
        self.reqlog: collections.deque = collections.deque(maxlen=500)
        # Requests running now (handed to a model, answer not finished): the monitor's "Jetzt in Arbeit"
        self.active: dict = {}
        self.active_seq = 0
        self.active_conn: dict = {}  # id -> the connection to the model server (to cancel from the dashboard)
        self.reqtotals = {"since": int(time.time()), "n": 0, "prompt": 0, "reused": 0, "output": 0,
                          "pp_ms": 0.0, "tg_ms": 0.0}
        # Kept across restarts (STATS_FILE): sums per day, hour, model, key and client, and the last requests
        self.stats = self._load_stats()
        self.stats_dirty = False
        self.stats_saved = time.time()
        self.reqlog.extend(self.stats.get("recent") or [])
        self.waker = None  # callback(backend) -> backend once awake, or None: wake a sleeping host
        self.last_request = 0.0  # when the last request came in (updates wait for a quiet moment)
        self.prefer_fast = False  # within a group: the fastest first, slower ones only when it is busy
        self.examples: dict = json.loads(json.dumps(DEFAULT_EXAMPLES))
        try:
            saved = json.loads(ROUTER_EXAMPLES.read_text())
            if isinstance(saved, dict) and isinstance(saved.get("categories"), list):
                self.examples = saved
        except (OSError, ValueError):
            pass
        self.subjects: dict = json.loads(json.dumps(DEFAULT_SUBJECTS))
        try:
            saved = json.loads(ROUTER_SUBJECTS.read_text())
            if isinstance(saved, dict) and isinstance(saved.get("subjects"), list):
                self.subjects = {**self.subjects, **saved}
        except (OSError, ValueError):
            pass
        self.embedder: Optional[Embedder] = None  # set by serve; started when mode is "examples"
        self.external: list[dict] = []  # other OpenAI servers (external.json)
        self.local_big: Optional[Backend] = backends[0] if backends else None
        # API keys of their own (dashboard "Zugänge"): only a hash of each is kept; the master's key stays the admin's
        self.keys: dict = {}
        self.keys_dirty = 0.0
        try:
            saved = json.loads(API_KEYS.read_text())
            if isinstance(saved, dict) and isinstance(saved.get("keys"), dict):
                self.keys = saved["keys"]
        except (OSError, ValueError):
            pass
        self.key_index = {k["hash"]: kid for kid, k in self.keys.items() if k.get("hash")}
        self.key_inflight: dict[str, int] = {}  # running requests per own key (its "parallel" limit)
        self.guard = Guard()
        self.sampling = Sampling()
        self.hit_lookup = None  # callback(where, t) -> (hit_rate, pcie_share): Strata's expert cache for a request

    # API keys ------------------------------------------------------------------

    @staticmethod
    def _hash_key(k: str) -> str:
        import hashlib

        return hashlib.sha256(k.encode()).hexdigest()

    def key_of(self, auth: str) -> tuple[Optional[str], str]:
        """Who an Authorization header is: ("admin", "") for the master's key, (id, "") for an own key that may ask,
        (None, why) else."""
        if not auth.startswith("Bearer "):
            return None, "Invalid API Key"
        tok = auth[7:].strip()
        if self.key and secrets.compare_digest(tok.encode(), self.key.encode()):
            return "admin", ""
        kid = self.key_index.get(self._hash_key(tok))
        k = self.keys.get(kid or "")
        if not k:
            return None, "Invalid API Key"
        if k.get("disabled"):
            return None, f"API-Key „{k.get('name')}“ ist gesperrt"
        exp = (k.get("limits") or {}).get("expires") or ""
        if exp and time.strftime("%Y-%m-%d") > exp:
            return None, f"API-Key „{k.get('name')}“ ist abgelaufen (gültig bis {exp}), also gesperrt"
        return kid, ""

    def key_models_ok(self, kid: str, b: Backend) -> bool:
        allowed = {m.lower() for m in ((self.keys.get(kid) or {}).get("limits") or {}).get("models") or []}
        return not allowed or bool({x.lower() for x in (b.group, b.label, b.name) if x} & allowed)

    def key_gate(self, kid: str, b: Backend, body: Optional[dict]) -> tuple[Optional[Backend], int, str]:
        """A key's limits for one request: (backend to use, 0, "") or (None, http code, why). A model the key may
        not use is swapped for one it may (same rules), unless the request named that model itself."""
        if not kid or kid == "admin" or kid not in self.keys:
            return b, 0, ""
        k = self.keys[kid]
        lim = k.get("limits") or {}
        if not self.key_models_ok(kid, b):
            asked = str((body or {}).get("model") or "").lower()
            named = asked and asked not in (self.public_name.lower(), "big", "fast", "auto", "")
            cands = [x for x in self.backends if x.healthy and self.key_models_ok(kid, x)]
            if named or not cands:
                allowed = ", ".join(lim.get("models") or [])
                return None, 403, f"API-Key „{k.get('name')}“ darf dieses Modell nicht nutzen (erlaubt: {allowed})"
            b = self.choose(cands) or cands[0]
        with self.lock:
            today, month = time.strftime("%Y-%m-%d"), time.strftime("%Y-%m")
            used_d = used_m = 0
            for d, per in (k.get("days") or {}).items():
                if d.startswith(month):
                    n = sum(int(x.get("prompt", 0)) + int(x.get("output", 0)) for x in per.values())
                    used_m += n
                    used_d += n if d == today else 0
            de = lambda n: f"{n:,}".replace(",", ".")  # noqa: E731
            if lim.get("day_tokens") and used_d >= lim["day_tokens"]:
                return None, 429, (f"API-Key „{k.get('name')}“: Tageskontingent von {de(lim['day_tokens'])} Token "
                                   "verbraucht, morgen wieder")
            if lim.get("month_tokens") and used_m >= lim["month_tokens"]:
                return None, 429, (f"API-Key „{k.get('name')}“: Monatskontingent von {de(lim['month_tokens'])} Token "
                                   "verbraucht")
            if lim.get("parallel") and self.key_inflight.get(kid, 0) >= lim["parallel"]:
                return None, 429, (f"API-Key „{k.get('name')}“: höchstens {lim['parallel']} Anfrage(n) gleichzeitig; "
                                   "bitte kurz warten")
            self.key_inflight[kid] = self.key_inflight.get(kid, 0) + 1
        return b, 0, ""

    def key_done(self, kid: str) -> None:
        with self.lock:
            if self.key_inflight.get(kid):
                self.key_inflight[kid] -= 1

    def _save_keys(self, now: bool = False) -> None:
        """Written at once after a change by the admin, at most every 30 s for the use counters."""
        if not now and time.time() - self.keys_dirty < 30:
            self.keys_pending = True  # flush_loop writes it a little later
            return
        self.keys_dirty = time.time()
        try:
            API_KEYS.parent.mkdir(parents=True, exist_ok=True)
            tmp = API_KEYS.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump({"keys": self.keys}, f, ensure_ascii=False)
            tmp.replace(API_KEYS)
        except OSError as e:
            log(f"API keys: not saved ({e})")

    @staticmethod
    def _load_stats() -> dict:
        try:
            st = json.loads(STATS_FILE.read_text())
            if isinstance(st, dict) and isinstance(st.get("days"), dict):
                st.setdefault("total", {})
                st.setdefault("hours", {})
                st.setdefault("since", int(time.time()))
                return st
        except (OSError, ValueError):
            pass
        return {"since": int(time.time()), "total": {}, "days": {}, "hours": {}, "recent": []}

    @staticmethod
    def _bucket_add(b: dict, e: dict, pp_ms: float, tg_ms: float) -> None:
        b["n"] = b.get("n", 0) + 1
        for f in ("prompt", "reused", "output"):
            b[f] = b.get(f, 0) + int(e.get(f) or 0)
        b["pp_ms"] = round(b.get("pp_ms", 0) + pp_ms, 1)
        b["tg_ms"] = round(b.get("tg_ms", 0) + tg_ms, 1)
        b["secs"] = round(b.get("secs", 0) + float(e.get("secs") or 0), 1)
        b["errors"] = b.get("errors", 0) + (1 if (e.get("status") or 0) >= 400 else 0)
        b["images"] = b.get("images", 0) + (1 if e.get("image") else 0)
        b["compress"] = b.get("compress", 0) + (1 if e.get("compressed") else 0)
        if e.get("ttft") is not None and (e.get("status") or 0) < 400:
            b["ttft_s"] = round(b.get("ttft_s", 0) + float(e["ttft"]), 2)
            b["ttft_n"] = b.get("ttft_n", 0) + 1
        if e.get("fill"):
            b["fill_max"] = max(float(b.get("fill_max") or 0), float(e["fill"]))

    @staticmethod
    def _stats_origin(e: dict) -> str:
        """Where a request came from, for the statistics: the PC (host name, else IP) and, when the program
        sent a known User-Agent, that program: "cphubdev", "mikiai · Open WebUI"."""
        pc = e.get("host") or client_host(e.get("ip") or "") or e.get("ip") or ""
        prog = e.get("client") or ""
        return " · ".join(x for x in (pc, prog) if x) or "unbekannt"

    def _stats_add(self, e: dict, pp_ms: float, tg_ms: float) -> None:
        """One request into the lasting statistics (caller holds the lock)."""
        st = self.stats
        lt = time.localtime(e["t"])
        day, hour = time.strftime("%Y-%m-%d", lt), time.strftime("%Y-%m-%d %H", lt)
        d = st["days"].setdefault(day, {})
        who = e.get("key") or "ohne Key"
        for b in (st["total"], d.setdefault("all", {}), d.setdefault("models", {}).setdefault(e.get("model") or "?", {}),
                  d.setdefault("keys", {}).setdefault(who, {}),
                  d.setdefault("clients", {}).setdefault(self._stats_origin(e), {}),
                  st["hours"].setdefault(hour, {})):
            self._bucket_add(b, e, pp_ms, tg_ms)
        if len(st["days"]) > STATS_DAYS:
            for k in sorted(st["days"])[:-STATS_DAYS]:
                st["days"].pop(k, None)
        if len(st["hours"]) > STATS_HOURS:
            for k in sorted(st["hours"])[:-STATS_HOURS]:
                st["hours"].pop(k, None)
        self.stats_dirty = True

    def _save_stats(self, now: bool = False) -> None:
        """At most every 30 s while requests come in, and from flush_loop for the last ones."""
        if not self.stats_dirty or (not now and time.time() - self.stats_saved < 30):
            return
        with self.lock:
            self.stats["recent"] = list(self.reqlog)[-STATS_RECENT:]
            text = json.dumps(self.stats, ensure_ascii=False, separators=(",", ":"))
            self.stats_dirty, self.stats_saved = False, time.time()
        try:
            STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = STATS_FILE.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(text)
            tmp.replace(STATS_FILE)
        except OSError as e:
            log(f"Statistics: not saved ({e})")

    def flush_loop(self) -> None:
        """Writes what the 30-second limits held back (statistics, key use), so a restart loses nothing."""
        while True:
            time.sleep(20)
            try:
                self._save_stats(now=True)
                if getattr(self, "keys_pending", False):
                    self.keys_pending = False
                    self._save_keys(now=True)
            except Exception as e:  # noqa: BLE001 - never stop the loop
                log(f"Statistics: {e}")

    def stats_report(self) -> dict:
        """The dashboard's statistics: sums for today, 7, 30 days and all, per day (90 days), per hour (48 h), and
        per model, key and client for each of those ranges."""
        now = time.time()
        today = time.strftime("%Y-%m-%d")
        cut = {"today": today, "d7": time.strftime("%Y-%m-%d", time.localtime(now - 6 * 86400)),
               "d30": time.strftime("%Y-%m-%d", time.localtime(now - 29 * 86400)), "all": ""}

        def add(acc: dict, b: dict) -> None:
            for f in STATS_FIELDS:
                acc[f] = round(acc.get(f, 0) + (b.get(f) or 0), 1)
            for f in STATS_MAX_FIELDS:
                if b.get(f):
                    acc[f] = max(float(acc.get(f) or 0), float(b[f]))

        with self.lock:
            st = json.loads(json.dumps(self.stats.get("days") or {}))
            hours = dict(self.stats.get("hours") or {})
            since = self.stats.get("since")
            total = dict(self.stats.get("total") or {})
        ranges = {}
        for r, c in cut.items():
            out = {"sum": {}, "models": {}, "keys": {}, "clients": {}}
            for d, per in st.items():
                if d < c:
                    continue
                add(out["sum"], per.get("all") or {})
                for part in ("models", "keys", "clients"):
                    for name, b in (per.get(part) or {}).items():
                        add(out[part].setdefault(name, {}), b)
            ranges[r] = out
        ranges["all"]["sum"] = total or ranges["all"]["sum"]
        days = []
        for i in range(89, -1, -1):
            d = time.strftime("%Y-%m-%d", time.localtime(now - i * 86400))
            days.append({"d": d, **((st.get(d) or {}).get("all") or {})})
        hrs = []
        for i in range(47, -1, -1):
            h = time.strftime("%Y-%m-%d %H", time.localtime(now - i * 3600))
            hrs.append({"h": h, **(hours.get(h) or {})})
        return {"since": since, "ranges": ranges, "days": days, "hours": hrs, "first_day": min(st) if st else None}

    def note_key_use(self, kid: str, model: str, prompt: int, reused: int, out: int, secs: float, ok: bool,
                     ip: str) -> None:
        """Adds one request to its key's use: in total and per day and model."""
        with self.lock:
            k = self.keys.get(kid)
            if not k:
                return
            day = time.strftime("%Y-%m-%d")
            for bucket in (k.setdefault("total", {}), k.setdefault("days", {}).setdefault(day, {}).setdefault(model or "?", {})):
                bucket["n"] = bucket.get("n", 0) + 1
                bucket["prompt"] = bucket.get("prompt", 0) + prompt
                bucket["reused"] = bucket.get("reused", 0) + reused
                bucket["output"] = bucket.get("output", 0) + out
                bucket["secs"] = round(bucket.get("secs", 0) + secs, 1)
                bucket["errors"] = bucket.get("errors", 0) + (0 if ok else 1)
            k["last_used"], k["last_ip"] = int(time.time()), ip
            if len(k["days"]) > API_KEY_DAYS:
                for d in sorted(k["days"])[:-API_KEY_DAYS]:
                    k["days"].pop(d, None)
            self._save_keys()

    def keys_list(self) -> dict:
        """The dashboard's list: no hashes; use summed for today, 7 and 30 days, by model for 30 days."""
        today = time.strftime("%Y-%m-%d")
        cut = {n: time.strftime("%Y-%m-%d", time.localtime(time.time() - (n - 1) * 86400)) for n in (7, 30)}

        def add(acc: dict, b: dict) -> None:
            for f in ("n", "prompt", "reused", "output", "secs", "errors"):
                acc[f] = round(acc.get(f, 0) + b.get(f, 0), 1)

        out = []
        with self.lock:
            for kid, k in self.keys.items():
                days = k.get("days") or {}
                use = {"today": {}, "d7": {}, "d30": {}, "total": dict(k.get("total") or {})}
                models: dict = {}
                for d, per in days.items():
                    for m, b in per.items():
                        if d == today:
                            add(use["today"], b)
                        if d >= cut[7]:
                            add(use["d7"], b)
                        if d >= cut[30]:
                            add(use["d30"], b)
                            add(models.setdefault(m, {}), b)
                out.append({"id": kid, "name": k.get("name"), "note": k.get("note") or "", "prefix": k.get("prefix"),
                            "created": k.get("created"), "disabled": bool(k.get("disabled")),
                            "last_used": k.get("last_used"), "last_ip": k.get("last_ip") or "",
                            "last_host": client_host(k.get("last_ip") or "") if k.get("last_ip") else "",
                            "use": use, "models": models, "limits": k.get("limits") or {},
                            "running": self.key_inflight.get(kid, 0)})
            names = sorted({b.group or b.label for b in self.backends if b.group or b.label})
        out.sort(key=lambda k: (k["disabled"], -(k["last_used"] or 0), k["name"] or ""))
        return {"keys": out, "admin": {"prefix": (self.key or "")[:6]},
                "model_names": ["fast", "big"] + [n for n in names if n.lower() not in ("fast", "big")]}

    def keys_api(self, body: dict) -> dict:
        """The dashboard: create (the key is shown this once), rename, disable, enable, rotate, delete."""
        act, kid = str(body.get("action") or ""), str(body.get("id") or "")
        name = str(body.get("name") or "").strip()[:60]
        note = str(body.get("note") or "").strip()[:200]
        new_key, err = None, ""
        with self.lock:
            if act == "create":
                if not name:
                    err = "Namen angeben"
                elif any((k.get("name") or "").lower() == name.lower() for k in self.keys.values()):
                    err = f"Einen Key „{name}“ gibt es schon"
                else:
                    kid = secrets.token_hex(6)
                    new_key = "myr-" + secrets.token_urlsafe(32)
                    self.keys[kid] = {"name": name, "note": note, "hash": self._hash_key(new_key),
                                      "prefix": new_key[:10], "created": int(time.time()), "disabled": False,
                                      "total": {}, "days": {}}
            elif kid not in self.keys:
                err = "Diesen Key gibt es nicht (mehr)"
            elif act in ("disable", "enable"):
                self.keys[kid]["disabled"] = act == "disable"
            elif act == "rename":
                if not name:
                    err = "Namen angeben"
                else:
                    self.keys[kid].update(name=name, note=note)
            elif act == "limits":
                lim, raw = {}, body.get("limits") or {}
                models = [str(m).strip()[:80] for m in (raw.get("models") or []) if str(m).strip()]
                if models:
                    lim["models"] = models[:50]
                for f in ("day_tokens", "month_tokens", "parallel"):
                    try:
                        v = int(str(raw.get(f) or "0").replace(".", "").replace(" ", ""))
                    except ValueError:
                        v = -1
                    if v < 0 or (f == "parallel" and v > 64):
                        err = f"ungültiger Wert für {f}"
                    elif v:
                        lim[f] = v
                exp = str(raw.get("expires") or "").strip()
                if exp:
                    if re.match(r"^\d{4}-\d{2}-\d{2}$", exp):
                        lim["expires"] = exp
                    else:
                        err = "Ablaufdatum als JJJJ-MM-TT"
                if not err:
                    self.keys[kid]["limits"] = lim
            elif act == "rotate":  # a new key for the same name and use; the old one stops working at once
                new_key = "myr-" + secrets.token_urlsafe(32)
                self.keys[kid].update(hash=self._hash_key(new_key), prefix=new_key[:10], rotated=int(time.time()))
            elif act == "delete":
                self.keys.pop(kid)
            else:
                err = f"unbekannte Aktion {act!r}"
            if not err:
                self.key_index = {k["hash"]: i for i, k in self.keys.items() if k.get("hash")}
                self._save_keys(now=True)
                log(f"API keys: {act} {self.keys.get(kid, {}).get('name') or kid}")
        if err:
            return {**self.keys_list(), "error": err}
        res = self.keys_list()
        if new_key:
            res["new_key"] = {"id": kid, "key": new_key}
        return res

    @property
    def big(self) -> Backend:
        return next((b for b in self.backends if b.name == "big" and b.source == "local"),
                    next((b for b in self.backends if b.name == "big"),
                         self.backends[0] if self.backends else self.local_big))

    def set_local(self, on: bool) -> None:
        """The master's own model in the router (off: router only)."""
        b = self.local_big
        if b is None:
            return
        with self.lock:
            if on and b not in self.backends:
                self.backends.insert(0, b)
            elif not on and b in self.backends:
                self.backends.remove(b)

    @property
    def fast(self) -> Optional[Backend]:
        return next((b for b in self.backends if b.name == "fast" and b.source == "local"), None)

    def set_embedders(self, embedders: list[dict]) -> None:
        with self.lock:
            self.embedders = list(embedders)

    def set_imagers(self, imagers: list[dict]) -> None:
        with self.lock:
            self.imagers = list(imagers)

    def set_hearers(self, hearers: list[dict]) -> None:
        with self.lock:
            self.hearers = list(hearers)

    def pick_hearer(self) -> Optional[dict]:
        """A host with speech recognition: the one with the fewest requests in work, GPU before CPU."""
        with self.lock:
            hs = list(getattr(self, "hearers", []) or [])
            if not hs:
                return None
            self.hear_next = (getattr(self, "hear_next", 0) + 1) % len(hs)
            order = hs[self.hear_next:] + hs[:self.hear_next]
            return min(order, key=lambda e: (e.get("busy") or 0, e.get("device") == "cpu"))

    def pick_comfy(self) -> Optional[dict]:
        with self.lock:
            return next((e for e in self.imagers if e.get("engine") == "comfyui"), None)

    def pick_imager(self) -> Optional[dict]:
        with self.lock:
            if not self.imagers:
                return None
            self.image_next = (self.image_next + 1) % len(self.imagers)
            return self.imagers[self.image_next]

    def pick_embedder(self) -> Optional[dict]:
        with self.lock:
            if not self.embedders:
                return None
            self.embed_next = (self.embed_next + 1) % len(self.embedders)
            return self.embedders[self.embed_next]

    def set_hosts(self, hosts: list[Backend]) -> None:
        """Replaces the hosts' backends, keeping health and counters of the
        ones that stay."""
        with self.lock:
            old = {(b.source, b.base): b for b in self.backends if b.source not in ("local", "external")}
            keep = [b for b in self.backends if b.source in ("local", "external")]
            for h in hosts:
                prev = old.get((h.source, h.base))
                if prev:
                    prev.name, prev.label, prev.group, prev.where, prev.ctx = h.name, h.label, h.group, h.where, h.ctx
                    prev.temp, prev.effort = h.temp, h.effort
                    if prev.label != h.label or prev.est_tps != h.est_tps:
                        prev.est_tps = h.est_tps
                    if prev.asleep != h.asleep:
                        prev.asleep, prev.healthy = h.asleep, False
                        prev.status = "asleep" if h.asleep else "starting"
                    keep.append(prev)
                else:
                    keep.append(h)
            self.backends = keep

    def load_external(self) -> None:
        try:
            self.external = json.loads(ROUTER_EXTERNAL.read_text())
        except (OSError, ValueError):
            self.external = []
        self._apply_external()

    def _apply_external(self) -> None:
        from urllib.parse import urlsplit

        backs = []
        for e in self.external:
            backs.append(Backend(e["role"], e["url"], e.get("key") or "", e["name"], group=e["name"],
                                 where=urlsplit(e["url"]).netloc or e["url"], source="external",
                                 ctx=int(e.get("ctx") or 0), upstream_model=e.get("model") or ""))
        with self.lock:
            old = {(b.base, b.label): b for b in self.backends if b.source == "external"}
            keep = [b for b in self.backends if b.source != "external"]
            for b in backs:
                prev = old.get((b.base, b.label))
                if prev:
                    prev.name, prev.key, prev.ctx, prev.upstream_model = b.name, b.key, b.ctx, b.upstream_model
                keep.append(prev or b)
            self.backends = keep

    def set_external(self, items: list) -> str:
        out, names = [], set()
        saved = {e["name"]: e.get("key") or "" for e in self.external}
        for e in items or []:
            name = str(e.get("name") or "").strip()[:60]
            url = str(e.get("url") or "").strip().rstrip("/")
            url = url[:-3] if url.endswith("/v1") else url
            if not name and not url:
                continue
            if not name or not re.match(r"^https?://[^/\s]+", url):
                return f"„{name or url}“: Name und eine Adresse wie http://192.168.1.50:8080 nötig."
            if name.lower() in names or name.lower() in (self.public_name.lower(), "privatelm"):
                return f"Den Namen „{name}“ gibt es schon."
            names.add(name.lower())
            ctx = str(e.get("ctx") or "").strip()
            key = str(e.get("key") or "").strip()
            key = saved.get(name, "") if key == "__keep__" else key
            out.append({"name": name, "url": url, "key": key,
                        "role": e.get("role") if e.get("role") in ("big", "fast", "extra") else "extra",
                        "model": str(e.get("model") or "").strip()[:120], "ctx": int(ctx) if ctx.isdigit() else 0})
        self.external = out
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            ROUTER_EXTERNAL.write_text(json.dumps(out, indent=1))
        except OSError as e:
            return f"could not save: {e}"
        self._apply_external()
        return ""

    # State -----------------------------------------------------------------

    def save(self) -> None:
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            ROUTER_STATE.write_text(json.dumps({"enabled": self.enabled, "mode": self.mode,
                                                "prefer_fast": self.prefer_fast}))
        except OSError as e:
            log(f"Router: could not save the setting ({e})")

    def set(self, body: dict) -> dict:
        with self.lock:
            if "enabled" in body:
                self.enabled = bool(body["enabled"])
            if body.get("mode") in ("heuristic", "model", "examples"):
                self.mode = body["mode"]
            if "prefer_fast" in body:
                self.prefer_fast = bool(body["prefer_fast"])
        if isinstance(body.get("examples"), dict):
            err = self._set_examples(body["examples"])
            if err:
                return {**self.info(), "error": err}
        if isinstance(body.get("subjects"), dict):
            err = self._set_subjects(body["subjects"])
            if err:
                return {**self.info(), "error": err}
        if body.get("test_subject") is not None:
            t = str(body["test_subject"])
            hit = self.subject_of({"messages": [{"role": "user", "content": t}]}, ask=True)
            return {**self.info(), "test_subject": {"subject": hit[0]["name"] if hit else "", "why": hit[1] if hit else
                                                    "kein Fachgebiet erkannt: normale Verteilung"}}
        if isinstance(body.get("external"), list):
            err = self.set_external(body["external"])
            if err:
                return {**self.info(), "error": err}
        if body.get("test") is not None:
            return {**self.info(), "test": self.test_examples(str(body["test"]))}
        if self.mode == "examples" and self.embedder:
            self.embedder.ensure()
        self.save()
        log(f"Router {'on' if self.enabled else 'off'} ({self.mode}); "
            f"{'fastest first' if self.prefer_fast else 'fewest running requests'} within a group")
        return self.info()

    def _set_examples(self, ex: dict) -> str:
        cats = []
        for c in ex.get("categories") or []:
            name = str(c.get("name") or "").strip()[:40]
            target = str(c.get("target") or "").strip()[:80]
            lines = [str(x).strip()[:500] for x in (c.get("examples") or []) if str(x).strip()][:50]
            if not name or not target or not lines:
                continue
            cats.append({"name": name, "target": target, "examples": lines})
        if not any(c["target"] == "big" for c in cats):
            return "Mindestens eine Kategorie muss ans große Modell gehen (Ziel „groß“)."
        try:
            th = min(0.5, max(0.0, float(ex.get("threshold", 0.05))))
        except (TypeError, ValueError):
            th = 0.05
        with self.lock:
            self.examples = {"threshold": th, "categories": cats[:12]}
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            ROUTER_EXAMPLES.write_text(json.dumps(self.examples, indent=1, ensure_ascii=False))
        except OSError as e:
            return f"could not save: {e}"
        return ""

    def _set_subjects(self, sub: dict) -> str:
        out = []
        for c in sub.get("subjects") or []:
            name = str(c.get("name") or "").strip()[:40]
            target = str(c.get("target") or "").strip()[:80]
            kws = c.get("keywords") or []
            if isinstance(kws, str):
                kws = kws.split(",")
            kws = list(dict.fromkeys(str(k).strip().lower()[:60] for k in kws if str(k).strip()))[:80]
            if name:
                out.append({"name": name, "target": target, "keywords": kws})
        with self.lock:
            self.subjects = {"enabled": bool(sub.get("enabled")), "ask_fast": bool(sub.get("ask_fast")),
                             "subjects": out[:12]}
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            ROUTER_SUBJECTS.write_text(json.dumps(self.subjects, indent=1, ensure_ascii=False))
        except OSError as e:
            return f"could not save: {e}"
        log(f"Router: subjects {'on' if self.subjects['enabled'] else 'off'}: "
            + ", ".join(f"{c['name']} -> {c['target'] or '-'}" for c in out))
        return ""

    def subject_of(self, body: dict, ask: bool = False) -> Optional[tuple[dict, str]]:
        """(subject, reason) for a request, by its words (the last user message counts double); with ask_fast and
        no clear word, the fast model picks one. None: no subject (the usual routing)."""
        subs = [c for c in (self.subjects.get("subjects") or []) if c.get("keywords") or c.get("target")]
        if not subs:
            return None
        msgs = body.get("messages") or [{"role": "user", "content": body.get("prompt", "")}]
        users = [_message_text(m.get("content"))[0] for m in msgs if isinstance(m, dict) and m.get("role", "user") == "user"]
        if not users:
            return None
        last = users[-1].lower()[:6000]
        before = " ".join(users[-4:-1]).lower()[:6000]
        best, best_n, best_kw = None, 0, ""
        for c in subs:
            n, first = 0, ""
            for kw in c.get("keywords") or []:
                pat = r"(?<![\w])" + re.escape(kw) if kw[:1].isalnum() else re.escape(kw)
                k = 2 * len(re.findall(pat, last)) + len(re.findall(pat, before))
                if k and not first:
                    first = kw
                n += k
            if n > best_n:
                best, best_n, best_kw = c, n, first
        if best:
            return best, f"Fachgebiet {best['name']} (Stichwort „{best_kw}“)"
        if self.subjects.get("ask_fast"):
            return self.ask_subject(users[-1], subs)
        return None

    def ask_subject(self, text: str, subs: list[dict]) -> Optional[tuple[dict, str]]:
        """The fast model picks the subject (one letter, a few ms), or none."""
        import urllib.request

        fast = self.choose(self.role("fast"))
        if fast is None:
            return None
        letters = "ABCDEFGHIJKL"
        lines = "\n".join(f"{letters[i]}: {c['name']}" for i, c in enumerate(subs)) + "\nX: nichts davon / allgemein"
        prompt = ("Ordne die Anfrage genau einem Fachgebiet zu. Antworte nur mit dem Buchstaben.\n" + lines)
        req = {"messages": [{"role": "system", "content": prompt}, {"role": "user", "content": text[:1500]}],
               "max_tokens": 1, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        try:
            r = urllib.request.Request(fast.base + "/v1/chat/completions", data=json.dumps(req).encode(),
                                       headers={"Content-Type": "application/json",
                                                **({"Authorization": f"Bearer {fast.key}"} if fast.key else {})})
            with urllib.request.urlopen(r, timeout=3) as resp:
                ans = json.loads(resp.read())["choices"][0]["message"].get("content", "").strip().upper()[:1]
        except (OSError, ValueError, KeyError, IndexError):
            return None
        i = letters.find(ans) if ans else -1
        if 0 <= i < len(subs):
            return subs[i], f"Fachgebiet {subs[i]['name']} (schnelles Modell)"
        return None

    def score_examples(self, text: str) -> Optional[list[dict]]:
        """Each category's best similarity to the text, best first (None: no embedding model)."""
        e = self.embedder
        if not e or e.state != "ready" or not text.strip():
            return None
        cats = self.examples.get("categories") or []
        lines = [x for c in cats for x in c["examples"]]
        try:
            vecs = e.embed(lines + [text[:2000]])
            e.error = ""
        except (OSError, ValueError, KeyError) as x:
            e.error = f"Embedding fehlgeschlagen: {x}"[:300]
            return None
        q = vecs[-1]
        out, i = [], 0
        for c in cats:
            n = len(c["examples"])
            best = max((sum(a * b for a, b in zip(q, v)) for v in vecs[i:i + n]), default=0.0)
            out.append({"name": c["name"], "target": c["target"], "score": round(best, 3)})
            i += n
        return sorted(out, key=lambda x: -x["score"])

    def decide_examples(self, text: str) -> Optional[tuple[str, str]]:
        """(target, reason): fast, big or a client name. Fast only with a clear
        lead over the rest; unsure means big."""
        scores = self.score_examples(text)
        if not scores:
            return None
        best = scores[0]
        rest = max((x["score"] for x in scores if x["target"] != best["target"]), default=0.0)
        why = f"Beispiele: {best['name']} ({best['score']:.2f})"
        if best["target"] == "fast" and best["score"] - rest < float(self.examples.get("threshold", 0.05)):
            return "big", f"Beispiele: unsicher ({best['name']} {best['score']:.2f} / {rest:.2f})"
        return best["target"], why

    def test_examples(self, text: str) -> dict:
        scores = self.score_examples(text)
        if scores is None:
            e = self.embedder
            return {"error": (e.error if e and e.state == "ready" and e.error else "")
                    or "Das Embedding-Modell ist noch nicht bereit."}
        target, why = self.decide_examples(text) or ("big", "")
        return {"scores": scores, "target": target, "reason": why}

    def need(self, body: dict) -> tuple[int, int]:
        """Rough tokens a request needs (prompt, tools, room to answer): a
        careful estimate for choosing, and an optimistic one for refusing."""
        msgs = body.get("messages")
        if msgs is None:
            msgs = [{"content": body.get("prompt", "")}]
        chars = sum(len(_message_text(m.get("content"))[0]) + 16 for m in msgs)
        # an image costs roughly a thousand tokens or more, depending on its size and the model
        chars += 4000 * sum(1 for m in msgs if isinstance(m, dict) for part in (m.get("content") or [])
                            if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image")) \
            if any(isinstance(m, dict) and isinstance(m.get("content"), list) for m in msgs) else 0
        chars += len(json.dumps(body.get("tools") or body.get("functions") or []))
        try:
            answer = min(2048, int(body.get("max_tokens") or body.get("max_completion_tokens") or 256))
        except (TypeError, ValueError):
            answer = 256
        return int(chars / 3.2) + 64 + answer, int(chars / 4.2) + 16

    def info(self) -> dict:
        def brief(b: Optional[Backend]) -> Optional[dict]:
            return {"model": b.label, "status": b.status, "base": b.base} if b else None

        with self.lock:
            fast = self.fast or next((b for b in self.backends if b.name == "fast"), None)
            emb = self.embedder
            return {"available": True, "port": getattr(self, "port", None), "enabled": self.enabled, "mode": self.mode,
                    "prefer_fast": self.prefer_fast, "imagers": [{k: e.get(k) for k in ("where", "engine", "model")}
                                                                  for e in self.imagers],
                    "examples": self.examples, "subjects": self.subjects,
                    "vision": [b.group or b.label for b in self.backends if b.vision],
                    "external": [{k: v for k, v in e.items() if k != "key"} | {"has_key": bool(e.get("key"))}
                                 for e in getattr(self, "external", [])],
                    "embedder": {"state": emb.state, "error": emb.error, "model": EMBED_MODEL} if emb else None,
                    "fast": brief(fast), "big": brief(self.big),
                    "has_fast": any(b.name == "fast" for b in self.backends),
                    "counts": dict(self.counts), "recent": list(self.recent[-12:]),
                    "backends": [{"role": b.name, "group": b.group, "model": b.label, "where": b.where,
                                  "source": b.source, "status": "asleep" if b.asleep else b.status,
                                  "inflight": b.inflight, "served": b.served, "ctx": b.ctx, "vision": b.vision,
                                  "tps": round(b.speed, 1), "measured": b.tps > 0} for b in self.backends]}

    def watch_health(self) -> None:
        import urllib.request

        while True:
            for b in list(self.backends):
                if b.asleep:
                    b.healthy, b.status = False, "asleep"
                    continue
                try:
                    with urllib.request.urlopen(b.base + "/health", timeout=2) as r:
                        b.healthy, b.status = r.status == 200, "ready"
                except OSError as e:
                    b.healthy = False
                    b.status = "loading" if "503" in str(e) else "down"
                    if b.source == "external" and "503" not in str(e):  # not every server has /health
                        try:
                            req = urllib.request.Request(b.base + "/v1/models", headers={
                                "Authorization": f"Bearer {b.key}"} if b.key else {})
                            with urllib.request.urlopen(req, timeout=3) as r:
                                b.healthy, b.status = r.status == 200, "ready"
                        except OSError:
                            pass
                if b.healthy and time.time() - b.ctx_at > 60:
                    # what the server really has (a planner may have shrunk it to fit)
                    b.ctx_at = time.time()
                    try:
                        req = urllib.request.Request(b.base + "/props", headers={"Authorization": f"Bearer {b.key}"}
                                                     if b.key else {})
                        with urllib.request.urlopen(req, timeout=3) as r:
                            props = json.loads(r.read())
                        n = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
                        if n > 0:
                            b.ctx = n
                        if isinstance(props.get("modalities"), dict):
                            b.vision = bool(props["modalities"].get("vision"))
                    except (OSError, ValueError, TypeError):
                        pass
            time.sleep(3)

    # Decision ----------------------------------------------------------------

    def choose(self, cands: list[Backend]) -> Optional[Backend]:
        """The healthy backend with the fewest running requests (then the
        fewest served, so equal ones take turns). With "fastest first": the
        one that should finish soonest, (running + 1) / speed: a single
        request goes to the fastest, a slower one helps once the fastest is
        busy enough (llama-server runs several requests at once, each slower)."""
        ok = [b for b in cands if b.healthy]
        if not ok:
            return None
        known = [b.speed for b in ok if b.speed > 0]
        # Of equally good ones the cooler GPU (in 5 °C steps, so a degree back and forth doesn't flip it); a hot
        # card slows down by itself, and spreading the heat keeps all of them fast.
        def cool(b: Backend) -> int:
            return int(b.temp // 5) if b.temp else 0
        if self.prefer_fast and known and len(ok) > 1:
            slowest = min(known)  # no measurement or estimate yet: count it as the slowest
            return min(ok, key=lambda b: (round((b.inflight + 1) / (b.speed or slowest), 3), cool(b), b.served))
        return min(ok, key=lambda b: (b.inflight, cool(b), b.served))

    def role(self, role: str) -> list[Backend]:
        return [b for b in self.backends if b.name == role]

    def sleeper(self, cands: list[Backend]) -> Optional[Backend]:
        """A sleeping member to wake when none is ready (not one that just
        failed to wake: each try keeps the client waiting for minutes)."""
        failed = getattr(self, "wake_failed", {})
        return next((b for b in cands if b.asleep and time.time() - failed.get(b.source or b.base, 0) > WAKE_RETRY_S),
                    None)

    def note_wake_failed(self, b: Backend) -> None:
        if not hasattr(self, "wake_failed"):
            self.wake_failed = {}
        self.wake_failed[b.source or b.base] = time.time()

    def instead_of(self, b: Backend, body: Optional[dict]) -> Optional[Backend]:
        """A ready backend in place of one that didn't wake: the same role or
        group first, then any, each with room for the optimistic estimate."""
        loose = self.need(body)[1] if isinstance(body, dict) else 0
        same = [x for x in self.backends if x is not b and (x.name == b.name or (b.group and x.group == b.group))]
        return self.choose(self.fits(same, loose)) or self.choose(self.fits([x for x in self.backends if x is not b],
                                                                          loose))

    @staticmethod
    def fits(cands: list[Backend], need: int) -> list[Backend]:
        """The ones with room for the request (unknown context: assumed to fit)."""
        return [b for b in cands if not need or not b.ctx or need <= b.ctx]

    def _too_long(self, cands: list[Backend], loose: int, what: str) -> None:
        """Refuses when even the optimistic estimate fits none (and says so like OpenAI does)."""
        known = [b.ctx for b in cands if b.ctx]
        if known and len(known) == len(cands) and loose > max(known):
            raise ContextTooLong(loose, max(known), what)

    def _pick_role(self, role: str, reason: str, need: int = 0, loose: int = 0) -> tuple[Backend, str]:
        cands = self.fits(self.role(role), need)
        b = self.choose(cands)
        if b:
            return b, reason
        # The careful estimate is pessimistic (about 3 characters a token):
        # a ready model where the request fits by the optimistic one tries
        # first, rather than waking a host whose context isn't known.
        b = self.choose(self.fits(self.role(role), loose)) if loose else None
        if b:
            return b, reason + ", Kontext knapp"
        if self.role(role) and not cands:
            reason += f", {'schnelles' if role == 'fast' else 'großes'} Modell hat zu wenig Kontext"
        b = self.sleeper(cands)
        if b and self.waker:
            return b, f"{reason}, Host wird geweckt"
        other = "big" if role == "fast" else "fast"
        b = self.choose(self.fits(self.role(other), need))
        if b:
            return b, reason if not cands and self.role(role) else \
                f"{reason}, aber {'schnelles' if role == 'fast' else 'großes'} Modell nicht bereit"
        b = self.choose(self.fits(self.backends, need))
        if b:
            return b, reason + ", nichts anderes bereit"
        self._too_long([x for x in self.backends if x.healthy or x.asleep], loose, "every model")
        # nothing fits the careful estimate: the one with the most room tries
        roomy = sorted((x for x in self.backends if x.healthy), key=lambda x: -(x.ctx or 10**9))
        return (roomy[0] if roomy else self.big), reason + ", größter Kontext"

    def _pick_group(self, group: list[Backend], reason: str, need: int, loose: int) -> tuple[Backend, str]:
        fitting = self.fits(group, need)
        b = self.choose(fitting)
        if b:
            return b, reason
        b = self.choose(self.fits(group, loose)) if loose else None
        if b:
            return b, reason + ", Kontext knapp"
        b = self.sleeper(fitting)
        if b and self.waker:
            return b, f"{reason}, Host wird geweckt"
        if not fitting:
            self._too_long(group, loose, group[0].group or group[0].label)
            roomy = sorted((x for x in group if x.healthy), key=lambda x: -(x.ctx or 10**9))
            if roomy:
                return roomy[0], reason + ", größter Kontext"
        return group[0], f"{reason}, aber nicht bereit"

    def group(self, name: str) -> list[Backend]:
        name = name.lower()
        return [b for b in self.backends if name in (b.group.lower(), b.label.lower())]

    def decide(self, body: dict, headers) -> tuple[Backend, str]:
        """Which model answers. Raises ContextTooLong when none has room."""
        need, loose = self.need(body)
        task = background_task(body)
        if task and self.enabled and not (headers.get("X-Myrmid-Route") or "").strip() and not has_images(body):
            # Open WebUI's own small jobs (title, tags, follow-up questions ...): the fast model, without asking the
            # classifier, so they don't hold up the big one; the big one only if no fast one is ready
            if self.choose(self.fits(self.role("fast"), need)):
                return self._pick_role("fast", f"Hintergrundauftrag ({task})", need, loose)
        forced = ((headers.get("X-Myrmid-Route") or headers.get("X-PrivateLM-Route") or "").strip()
                  or str(body.get("model", "")).strip()).lower()
        # "privatelm" was the router's name before the rename: clients set up then keep working
        images = has_images(body)
        if forced and forced not in (self.public_name.lower(), "privatelm"):
            group = self.group(forced)
            if group:
                if images and all(b.vision is False for b in group):
                    raise NoVision(f"„{group[0].group or group[0].label}“ kann keine Bilder lesen")
                return self._pick_group(group, "Modell angefordert", need, loose)
            for role, words in ROLE_WORDS.items():
                if forced in words:
                    members = self.role(role)
                    if images and members and all(b.vision is False for b in members) and \
                            any(b.vision for b in self.backends):
                        break  # "big" can't read the image: the model that can (below)
                    return self._pick_role(role, "angefordert", need, loose)
        if images:
            # only to a model that reads images: the big/fast one if it does, else any
            vis = [b for b in self.backends if b.vision]
            if vis:
                for role in ("big", "fast"):
                    cands = [b for b in vis if b.name == role]
                    if cands and (self.choose(self.fits(cands, need)) or self.sleeper(cands)):
                        return self._pick_group(cands, "Bild: Modell mit Bildverständnis", need, loose)
                return self._pick_group(vis, "Bild: Modell mit Bildverständnis", need, loose)
            if self.backends and all(b.vision is False for b in self.backends if b.healthy):
                raise NoVision("Kein Modell im Cluster kann Bilder lesen")
        if self.subjects.get("enabled") and not task:
            hit = self.subject_of(body)
            if hit and hit[0].get("target"):
                target = hit[0]["target"]
                if target in ("big", "fast"):
                    if self.choose(self.fits(self.role(target), need)) or self.sleeper(self.role(target)):
                        return self._pick_role(target, hit[1], need, loose)
                else:
                    group = self.group(target)
                    if group and (self.choose(self.fits(group, need)) or self.sleeper(group)):
                        return self._pick_group(group, hit[1], need, loose)
                # its model isn't there: the usual routing, and the monitor says why
                subject_miss = f"{hit[1]}, „{target}“ nicht bereit"
            else:
                subject_miss = ""
        else:
            subject_miss = ""
        if not self.enabled:
            return self._pick_role("big", subject_miss or "Router aus", need, loose)
        by_example = None
        if self.mode == "examples":
            msgs = body.get("messages") or [{"role": "user", "content": body.get("prompt", "")}]
            users = [_message_text(m.get("content"))[0] for m in msgs if m.get("role", "user") == "user"]
            by_example = self.decide_examples(users[-1] if users else "")
            if by_example and by_example[0] not in ("fast", "big"):
                group = self.group(by_example[0])  # a category for a model by name, e.g. code
                if group:
                    return self._pick_group(group, by_example[1], need, loose)
                by_example = ("big", by_example[1] + f", „{by_example[0]}“ nicht da")
        if not self.choose(self.fits(self.role("fast"), need)):
            return self._pick_role("big", "kein schnelles Modell bereit" if not self.choose(self.role("fast"))
                                   else "Kontext zu groß fürs schnelle Modell", need, loose)
        if not self.choose(self.role("big")):
            return self._pick_role("fast", "großes Modell nicht bereit", need, loose)
        route, reason = self.classify(body)
        if route == "fast" and self.mode == "model":
            route, reason = self.ask_fast_model(body, reason)
        elif route == "fast" and self.mode == "examples":
            route, reason = by_example or ("fast", reason + " (Beispiele nicht bereit)")
        return self._pick_role(route, reason, need, loose)

    def classify(self, body: dict) -> tuple[str, str]:  # noqa: C901
        """Rules first (what the small model can't do), then the shape of the
        request. Errs towards the big model: a wrong 'big' costs time, a
        wrong 'fast' costs quality."""
        msgs = body.get("messages")
        if msgs is None:
            msgs = [{"role": "user", "content": body.get("prompt", "")}]
        if body.get("tools") or body.get("functions"):
            return "big", "Werkzeuge (Tools)"
        texts, image = [], False
        for m in msgs:
            t, img = _message_text(m.get("content"))
            texts.append(t)
            image = image or img
        if image:
            return "big", "Bild in der Anfrage"
        total = sum(len(t) for t in texts)
        fast_ctx = min((b.ctx for b in self.role("fast") if b.ctx), default=self.fast_ctx)
        if total / 3.5 > fast_ctx * 0.6:
            return "big", "langer Kontext"
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or body.get("n_predict") or 0
        if isinstance(max_tokens, int) and max_tokens > 1024:
            return "big", "lange Antwort verlangt"
        if (body.get("response_format") or {}).get("type") == "json_schema":
            return "big", "strukturierte Ausgabe"
        users = [t for m, t in zip(msgs, texts) if m.get("role") == "user"]
        last = users[-1] if users else (texts[-1] if texts else "")
        if len(users) > 8:
            return "big", "langes Gespräch"
        if len(last) > 600:
            return "big", "lange Anfrage"
        if HARD_WORDS.search(last):
            return "big", "anspruchsvolle Aufgabe"
        return "fast", "kurz und einfach"

    def ask_fast_model(self, body: dict, reason: str) -> tuple[str, str]:
        """Lets the fast model judge the request (one token, a few ms)."""
        import urllib.request

        fast = self.choose(self.role("fast"))
        if fast is None:
            return "fast", reason
        msgs = body.get("messages") or [{"role": "user", "content": body.get("prompt", "")}]
        users = [_message_text(m.get("content"))[0] for m in msgs if m.get("role", "user") == "user"]
        q = (users[-1] if users else "")[:1500]
        req = {"messages": [{"role": "system", "content": ROUTER_PROMPT}, {"role": "user", "content": q}],
               "max_tokens": 1, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        try:
            r = urllib.request.Request(fast.base + "/v1/chat/completions", data=json.dumps(req).encode(),
                                       headers={"Content-Type": "application/json",
                                                **({"Authorization": f"Bearer {fast.key}"} if fast.key else {})})
            with urllib.request.urlopen(r, timeout=3) as resp:
                ans = json.loads(resp.read())["choices"][0]["message"].get("content", "").strip().upper()
        except (OSError, ValueError, KeyError, IndexError):
            return "fast", reason + " (Modell nicht befragt)"
        if ans.startswith("S"):
            return "big", "Modell: schwer"
        if ans.startswith("E"):
            return "fast", "Modell: einfach"
        return "fast", reason

    def record(self, backend: Backend, reason: str, chars: int, stream: bool) -> None:
        with self.lock:
            self.counts[backend.name] = self.counts.get(backend.name, 0) + 1
            self.recent.append({"t": int(time.time()), "route": backend.name, "reason": reason,
                                "model": backend.group or backend.label, "where": backend.where,
                                "chars": chars, "stream": stream})
            del self.recent[:-50]

    # HTTP --------------------------------------------------------------------

    def handler(self):
        from http.server import BaseHTTPRequestHandler
        import http.client
        from urllib.parse import urlsplit

        router = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _auth(self) -> bool:
                self.key_id, self.key_why = "admin", ""
                if not router.key or self.path.startswith("/health"):
                    return True
                self.key_id, self.key_why = router.key_of(self.headers.get("Authorization", ""))
                return self.key_id is not None

            def _denied(self):
                why = getattr(self, "key_why", "") or "Invalid API Key"
                return self._json(403 if "gesperrt" in why else 401,
                                  {"error": {"message": why, "type": "authentication_error"}})

            def _json(self, code: int, obj: dict) -> None:
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _is_comfy(self) -> bool:
                return self.path == "/comfy" or self.path.startswith(("/comfy/", "/comfy?"))

            def _comfy(self, method: str) -> None:
                """/comfy/...: ComfyUI on the host that runs it (web interface,
                API, WebSocket), for browsers (key once in the address, then a
                cookie) and for Open WebUI's ComfyUI engine (Bearer key)."""
                from urllib.parse import parse_qsl, urlencode

                u = urlsplit(self.path)
                q = parse_qsl(u.query, keep_blank_values=True)
                given = dict(q).get("key")
                if router.key and given is not None:
                    if not secrets.compare_digest(given.encode(), router.key.encode()):
                        return self._json(401, {"error": {"message": "Invalid API Key"}})
                    rest = [(k, v) for k, v in q if k != "key"]
                    loc = (u.path if u.path != "/comfy" else "/comfy/") + ("?" + urlencode(rest) if rest else "")
                    self.send_response(302)
                    self.send_header("Location", loc)
                    self.send_header("Set-Cookie", f"myrmid_comfy={router.key}; Path=/comfy; HttpOnly; "
                                                   "SameSite=Lax; Max-Age=2592000")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if router.key and not secrets.compare_digest(_given_key(self).encode(), router.key.encode()):
                    body = ("ComfyUI über MyrmidLM: einmal mit dem API-Key öffnen, "
                            "z. B. /comfy/?key=DEIN-KEY\n").encode()
                    self.send_response(401)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if u.path == "/comfy":
                    self.send_response(302)
                    self.send_header("Location", "/comfy/" + ("?" + u.query if u.query else ""))
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                e = router.pick_comfy()
                if not e:
                    return self._json(503, {"error": {
                        "message": "ComfyUI läuft auf keinem Host. Im MyrmidLM-Dashboard bei einem Host unter "
                                   "„Bilder“ die Engine ComfyUI wählen.", "code": "no_comfyui"}})
                t = urlsplit(e["base"])
                path = t.path.rstrip("/") + self.path[len("/comfy"):]
                extra = {"Authorization": f"Bearer {e['key']}"} if e.get("key") else {}
                if _is_ws(self):
                    return _ws_tunnel(self, t.hostname, t.port or 80, path, extra)
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else None
                headers = {k: v for k, v in self.headers.items() if k.lower() in PASS_HEADERS}
                _relay(self, t.hostname, t.port or 80, method, path, {**headers, **extra}, raw)

            def do_PUT(self):
                if self._is_comfy():
                    return self._comfy("PUT")
                self._json(405, {"error": {"message": "method not allowed"}})

            def do_DELETE(self):
                if self._is_comfy():
                    return self._comfy("DELETE")
                self._json(405, {"error": {"message": "method not allowed"}})

            def do_PATCH(self):
                if self._is_comfy():
                    return self._comfy("PATCH")
                self._json(405, {"error": {"message": "method not allowed"}})

            def do_GET(self):
                if self._is_comfy():
                    return self._comfy("GET")
                if not self._auth():
                    return self._denied()
                path = self.path.split("?", 1)[0]
                if path in ("/v1/images/workflow", "/images/workflow"):
                    e = router.pick_comfy() or router.pick_imager()
                    model = (e or {}).get("model") or ""
                    if model not in IMAGE_MODELS:
                        return self._json(503, {"error": {"message": "Kein Bildmodell im Cluster"}})
                    return self._json(200, {"model": model, "label": IMAGE_MODELS[model]["label"],
                                            "engine": e.get("engine") or "sdcpp", "size": IMAGE_MODELS[model]["size"],
                                            "workflow": comfy_workflow(model), "nodes": comfy_nodes()})
                if path in ("/v1/models", "/models"):
                    now = int(time.time())

                    def ctx_of(bs: list) -> dict:
                        # the context a client can count on (the smallest of the servers that may answer): agents
                        # such as Hermes read it here (context_length, as OpenRouter and vLLM name it)
                        n = min((b.ctx for b in bs if b.ctx), default=0)
                        return {"context_length": n, "max_model_len": n} if n else {}

                    data = [{"id": router.public_name, "object": "model", "owned_by": "myrmid", "created": now,
                             **ctx_of(router.role("big"))}]
                    for role in ("fast", "big"):
                        bs = router.role(role)
                        if bs:
                            data.append({"id": role, "object": "model", "owned_by": "myrmid", "created": now,
                                         **ctx_of(bs), "meta": {"models": sorted({b.label for b in bs})}})
                    seen = set()
                    for b in router.backends:
                        g = b.group or b.label
                        if g.lower() in seen or g.lower() in (router.public_name.lower(), "fast", "big"):
                            continue
                        seen.add(g.lower())
                        where = sorted({x.where for x in router.backends if (x.group or x.label) == g})
                        data.append({"id": g, "object": "model", "owned_by": "myrmid", "created": now,
                                     **ctx_of([x for x in router.backends if (x.group or x.label) == g]),
                                     "meta": {"model": b.label, "hosts": where}})
                    kid = getattr(self, "key_id", "") or ""
                    allowed = {m.lower() for m in ((router.keys.get(kid) or {}).get("limits") or {}).get("models") or []}
                    if allowed:  # a key with a model list sees only those
                        data = [d for d in data if d["id"].lower() in allowed]
                    if self._external():  # own API keys: no PC names or engine models of the cluster
                        data = [{k: v for k, v in d.items() if k != "meta"} for d in data]
                    return self._json(200, {"object": "list", "data": data})
                if path == "/health":
                    ok = any(b.healthy for b in router.backends)
                    return self._json(200 if ok else 503, {"status": "ok" if ok else "loading"})
                self._forward(router.big, "GET", None, "")

            def _external(self) -> bool:
                """A request with one of the own API keys (Zugänge): it sees models, not the cluster behind them."""
                return (getattr(self, "key_id", "") or "") not in ("", "admin")

            def do_POST(self):
                if self._is_comfy():
                    return self._comfy("POST")
                if not self._auth():
                    return self._denied()
                decide_ms = 0  # how long the router took to choose (monitor)
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                path = self.path.split("?", 1)[0]
                if path.rstrip("/") in ("/v1/audio/transcriptions", "/audio/transcriptions"):
                    return self._hear(raw, getattr(self, "key_id", "") or "")  # multipart audio, no JSON
                body = {}
                try:
                    body = json.loads(raw) if raw else {}
                except ValueError:
                    pass
                if path.rstrip("/") in ("/v1/embeddings", "/embeddings"):
                    return self._embed(raw)
                if path.rstrip("/") in ("/v1/images/generations", "/v1/images/edits",
                                        "/images/generations", "/images/edits"):
                    return self._image(raw, "/v1/images/" + path.rstrip("/").rsplit("/", 1)[-1])
                if path.rstrip("/") in ("/v1/chat/completions", "/chat/completions", "/v1/completions",
                                        "/completions", "/completion") and isinstance(body, dict):
                    t_decide = time.time()
                    try:
                        backend, reason = router.decide(body, self.headers)
                        decide_ms = round((time.time() - t_decide) * 1000)
                    except NoVision as e:
                        return self._json(400, {"error": {
                            "message": f"{e}. Ein Vision-Modell laden (z. B. qwen3-vl-8b, mit seinem mmproj) und das "
                                       "Bild an dieses schicken oder den Router wählen lassen (model: myrmid).",
                            "type": "invalid_request_error", "param": "messages", "code": "model_not_vision"}})
                    except ContextTooLong as e:
                        # In OpenAI's words, so clients (opencode, ...) shorten the conversation themselves
                        return self._json(400, {"error": {
                            "message": f"This model's maximum context length is {e.biggest} tokens. However, your "
                                       f"messages resulted in about {e.need} tokens. (MyrmidLM: no model has room "
                                       f"for this request; give one more context in the dashboard.)",
                            "type": "invalid_request_error", "param": "messages",
                            "code": "context_length_exceeded"}})
                    chars = len(json.dumps(body.get("messages") or body.get("prompt") or ""))
                    router.record(backend, reason, chars, bool(body.get("stream")))
                else:
                    backend, reason = router._pick_role("big", "keine Chat-Anfrage")
                    decide_ms = 0
                if backend.asleep and router.waker:
                    woke = router.waker(backend)
                    if woke is None:
                        # Off for good, maybe: don't try it again for a while, and
                        # answer with another model that is ready, if there is one.
                        router.note_wake_failed(backend)
                        alt = router.instead_of(backend, body if isinstance(body, dict) else None)
                        if alt is None:
                            return self._json(503, {"error": {"message": f"{backend.where} sleeps and did not wake "
                                                                         f"up within {WAKE_WAIT_S} s"}})
                        log(f"Router: {backend.where} did not wake up, {alt.where} answers instead")
                        reason += f", {backend.where} nicht aufgewacht"
                        woke = alt
                    backend = woke
                self.decide_ms = decide_ms
                kid = getattr(self, "key_id", "") or ""
                gated, code, why = router.key_gate(kid, backend, body if isinstance(body, dict) else None)
                if gated is None:
                    return self._json(code, {"error": {"message": why, "type": "rate_limit_error" if code == 429
                                                       else "permission_error", "code": "myrmid_key_limit"}})
                if gated is not backend:
                    reason += f", Key erlaubt {backend.group or backend.label} nicht"
                if isinstance(body, dict) and path.rstrip("/") in ("/v1/chat/completions", "/chat/completions",
                                                                   "/v1/completions", "/completions", "/completion"):
                    snote = router.sampling.apply(gated.group or gated.label, body)
                    if snote:
                        reason += ", " + snote
                        raw = json.dumps(body, ensure_ascii=False).encode()
                    try:
                        new_raw, refused, gnote = router.guard.check(
                            kid, (router.keys.get(kid) or {}).get("name") or "", body)
                    except Exception as e:  # noqa: BLE001 - a broken check service must not break serving
                        new_raw, refused, gnote = None, "", f"Prüfung fehlerhaft: {e}"
                    if gnote:
                        reason += ", " + gnote
                    if refused:
                        if kid and kid != "admin":
                            router.key_done(kid)
                        return self._json(400, {"error": {"message": refused, "type": "invalid_request_error",
                                                          "code": "myrmid_guard"}})
                    if new_raw is not None:
                        raw = new_raw
                try:
                    if self._forward(gated, "POST", raw, reason, fallback=True) is False:
                        alt = router.instead_of(gated, body if isinstance(body, dict) else None)
                        if alt is not None and kid and kid != "admin" and not router.key_models_ok(kid, alt):
                            alt = None
                        if alt is None:
                            return self._json(502, {"error": {"message": "the model's server is unreachable"
                                                              if self._external() else
                                                              f"{gated.where} ({gated.label}) unreachable, "
                                                              "no other model ready"}})
                        self._forward(alt, "POST", raw, reason + f", {gated.where} nicht erreichbar")
                finally:
                    if kid and kid != "admin":
                        router.key_done(kid)

            def _image(self, raw: bytes, sub: str) -> None:
                """/v1/images/...: to a host's image model (sd-server), round robin."""
                tried = 0
                while True:
                    e = router.pick_imager()
                    if not e:
                        return self._json(503, {"error": {
                            "message": "Kein Bildmodell im Cluster. Im MyrmidLM-Dashboard bei einem Host unter "
                                       "„Bilder“ einschalten (z. B. Z-Image Turbo).",
                            "type": "server_error", "code": "no_image_model"}})
                    if e.get("engine") == "comfyui":
                        if sub.endswith("/edits"):
                            return self._json(400, {"error": {
                                "message": "Bilder bearbeiten geht mit ComfyUI über dessen eigene Schnittstelle "
                                           "(/comfy) und einen Bearbeitungs-Workflow.", "type": "invalid_request_error"}})
                        try:
                            req = json.loads(raw or b"{}")
                        except ValueError:
                            req = {}
                        code, obj = comfy_generate(e, req if isinstance(req, dict) else {})
                        return self._json(code, obj)
                    u = urlsplit(e["base"])
                    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=900)
                    try:
                        conn.request("POST", u.path.rstrip("/") + sub, body=raw, headers={
                            "Content-Type": self.headers.get("Content-Type") or "application/json",
                            **({"Authorization": f"Bearer {e['key']}"} if e.get("key") else {})})
                        resp = conn.getresponse()
                        data = resp.read()
                    except OSError as err:
                        tried += 1
                        if tried < len(router.imagers):
                            continue
                        return self._json(502, {"error": {"message": f"Bildmodell auf {e['where']} nicht "
                                                                     f"erreichbar: {err}", "type": "server_error"}})
                    finally:
                        conn.close()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            def _hear(self, raw: bytes, kid: str = "") -> None:
                """/v1/audio/transcriptions: the multipart upload as it came to a host's whisper-server."""
                tried = 0
                while True:
                    e = router.pick_hearer()
                    if not e:
                        return self._json(503, {"error": {
                            "message": "Keine Spracherkennung im Cluster. Im MyrmidLM-Dashboard bei einem Host unter "
                                       "„Spracherkennung“ ein Whisper-Modell einschalten (z. B. large-v3-turbo).",
                            "type": "server_error", "code": "no_speech_model"}})
                    u = urlsplit(e["base"])
                    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=900)
                    with router.lock:
                        router.active_seq += 1
                        aid = router.active_seq
                        router.active[aid] = {
                            "id": aid, "t": time.time(), "where": e["where"], "model": f"Whisper {e.get('model')}",
                            "role": "speech", "reason": "Spracherkennung", "stream": False, "first": 0.0,
                            "out_bytes": 0, "client": client_name(self.headers.get("User-Agent") or ""),
                            "ip": client_ip(self), "path": "/v1/audio/transcriptions",
                            "key": "Admin" if kid == "admin" else (router.keys.get(kid) or {}).get("name") or ""}
                        router.active_conn[aid] = conn
                    e["busy"] = (e.get("busy") or 0) + 1  # until the next host scan says otherwise
                    try:
                        conn.request("POST", u.path.rstrip("/") + "/v1/audio/transcriptions", body=raw, headers={
                            "Content-Type": self.headers.get("Content-Type") or "multipart/form-data",
                            **({"Authorization": f"Bearer {e['key']}"} if e.get("key") else {})})
                        resp = conn.getresponse()
                        data = resp.read()
                    except OSError as err:
                        cancelled = (router.active.get(aid) or {}).get("cancelled")
                        tried += 1
                        if not cancelled and tried < len(getattr(router, "hearers", []) or []):
                            continue
                        if cancelled:
                            return self._json(499, {"error": {"message": "abgebrochen", "type": "cancelled"}})
                        return self._json(502, {"error": {"message": f"Spracherkennung auf {e['where']} nicht "
                                                                     f"erreichbar: {err}", "type": "server_error"}})
                    finally:
                        e["busy"] = max(0, (e.get("busy") or 1) - 1)
                        router.active.pop(aid, None)
                        router.active_conn.pop(aid, None)
                        conn.close()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            def _embed(self, raw: bytes) -> None:
                """/v1/embeddings: to a host's embedding model (round robin), not to a chat model."""
                tried = 0
                while True:
                    e = router.pick_embedder()
                    if not e:
                        return self._json(503, {"error": {
                            "message": "Kein Embedding-Modell im Cluster. Im MyrmidLM-Dashboard bei einem Host unter "
                                       "„Embeddings“ einschalten (z. B. bge-m3).",
                            "type": "server_error", "code": "no_embedding_model"}})
                    u = urlsplit(e["base"])
                    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=300)
                    try:
                        conn.request("POST", u.path.rstrip("/") + "/v1/embeddings", body=raw,
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {e['key']}"} if e.get("key") else {})})
                        resp = conn.getresponse()
                        data = resp.read()
                    except OSError as err:
                        tried += 1
                        if tried < len(router.embedders):
                            continue
                        return self._json(502, {"error": {"message": f"Embedding-Modell auf {e['where']} nicht "
                                                                     f"erreichbar: {err}", "type": "server_error"}})
                    finally:
                        conn.close()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            def _forward(self, backend: Backend, method: str, raw: Optional[bytes], reason: str,
                         fallback: bool = False) -> Optional[bool]:
                """fallback: if the server can't be reached at all, nothing is answered yet and False comes back,
                so the caller can send the request to another model (a server that just restarted, crashed)."""
                raw = fix_effort(default_effort(raw, self.path, backend.effort), backend.efforts)
                u = urlsplit(backend.base)
                conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
                conn = conn_cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=900)
                headers = {"Content-Type": self.headers.get("Content-Type", "application/json"),
                           "Accept": self.headers.get("Accept", "*/*")}
                if backend.key:
                    headers["Authorization"] = f"Bearer {backend.key}"
                path = (u.path.rstrip("/") + self.path) if u.path not in ("", "/") else self.path
                if backend.upstream_model and raw:
                    try:  # an external server may want its own model name
                        raw = json.dumps({**json.loads(raw), "model": backend.upstream_model}).encode()
                    except (ValueError, TypeError):
                        pass
                with router.lock:
                    alone = backend.inflight == 0
                    backend.inflight += 1
                    backend.served += 1
                    router.last_request = time.time()
                    router.active_seq += 1
                    aid = router.active_seq
                    kid = getattr(self, "key_id", "") or ""
                    try:
                        stream = bool(raw and json.loads(raw).get("stream"))
                    except (ValueError, TypeError, AttributeError):
                        stream = False
                    router.active[aid] = {
                        "id": aid, "t": time.time(), "where": backend.where, "model": backend.group or backend.label,
                        "role": backend.name, "reason": reason, "stream": stream, "first": 0.0, "out_bytes": 0,
                        "client": client_name(self.headers.get("User-Agent") or ""), "ip": client_ip(self),
                        "key": "Admin" if kid == "admin" else (router.keys.get(kid) or {}).get("name") or "",
                        "path": self.path.split("?", 1)[0]}
                    router.active_conn[aid] = conn
                tail = b""
                started, status = time.time(), 0
                try:
                    try:
                        conn.request(method, path, body=raw, headers=headers)
                        resp = conn.getresponse()
                        pre = b""
                        if resp.status >= 400 and raw and b"reasoning_effort" in raw:
                            # The model's chat template knows other levels (e.g. "minimal"
                            # from Hermes, the template only low/medium/xhigh): the nearest
                            # one it takes, remembered for this backend, and once more.
                            pre = resp.read(65536)
                            sent = effort_of(raw)
                            alt = effort_instead(sent, pre.decode("utf-8", "replace"))
                            if sent and alt != sent:
                                backend.efforts[sent] = alt
                                log(f"Router: {backend.where} doesn't take reasoning_effort {sent!r}, "
                                    f"sending {alt or 'none'} instead")
                                conn.close()
                                conn = conn_cls(u.hostname, u.port or (443 if u.scheme == "https" else 80),
                                                timeout=900)
                                router.active_conn[aid] = conn
                                conn.request(method, path, body=fix_effort(raw, backend.efforts), headers=headers)
                                resp, pre = conn.getresponse(), b""
                    except (OSError, http.client.HTTPException) as e:
                        if (router.active.get(aid) or {}).get("cancelled"):
                            status = 499
                            return self._json(499, {"error": {"message": "Die Anfrage wurde im Dashboard abgebrochen.",
                                                              "type": "cancelled", "code": "myrmid_cancelled"}})
                        if not isinstance(e, OSError):
                            raise
                        status = 502
                        if fallback and not self.wfile.closed:
                            with router.lock:  # until the health check sees it again
                                backend.healthy, backend.status = False, "down"
                            log(f"Router: {backend.where} ({backend.label}) unreachable ({e}), trying another model")
                            return False
                        return self._json(502, {"error": {"message": "the model's server is unreachable"
                                                          if self._external() else
                                                          f"{backend.where} ({backend.label}) unreachable: {e}"}})
                    status = resp.status
                    try:
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                        if not self._external():  # which PC answered and why: for the admin key (dashboard, tests)
                            self.send_header("X-Myrmid-Route", backend.name)
                            self.send_header("X-Myrmid-Backend", f"{backend.group or backend.label}@{backend.where}"
                                             .encode("ascii", "replace").decode())
                            self.send_header("X-Myrmid-Backend-Utf8",
                                             urllib.parse.quote(f"{backend.group or backend.label}@{backend.where}"))
                            self.send_header("X-Myrmid-Reason", reason.encode("ascii", "replace").decode())
                            self.send_header("X-Myrmid-Reason-Utf8", urllib.parse.quote(reason))
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        if pre:
                            self.wfile.write(f"{len(pre):x}\r\n".encode() + pre + b"\r\n")
                            tail = pre[-16384:]
                        while True:
                            chunk = resp.read1(65536)
                            if not chunk:
                                break
                            act = router.active.get(aid)
                            if act is not None:
                                act["first"] = act["first"] or time.time()
                                act["out_bytes"] += len(chunk)
                            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                            self.wfile.flush()
                            tail = (tail + chunk)[-16384:]
                        self.wfile.write(b"0\r\n\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        status = 499  # client went away; closing the backend stops its generation
                    except (OSError, http.client.HTTPException):
                        if not (router.active.get(aid) or {}).get("cancelled"):
                            raise
                        status = 499  # cancelled in the dashboard: the answer ends here
                        try:
                            note = (b'data: {"error":{"message":"Die Anfrage wurde im Dashboard abgebrochen.",'
                                    b'"type":"cancelled"}}\n\n') if (router.active.get(aid) or {}).get("stream") else b""
                            if note:
                                self.wfile.write(f"{len(note):x}\r\n".encode() + note + b"\r\n")
                            self.wfile.write(b"0\r\n\r\n")
                        except OSError:
                            pass
                finally:
                    conn.close()
                    with router.lock:
                        alone = alone and backend.inflight == 1
                        backend.inflight -= 1
                        first_at = (router.active.get(aid) or {}).get("first") or 0.0
                        streamed = bool((router.active.get(aid) or {}).get("stream"))
                        router.active.pop(aid, None)
                        router.active_conn.pop(aid, None)
                    if self.path.split("?", 1)[0].rstrip("/").endswith(("completions", "messages", "responses")):
                        try:
                            router.note_request(backend, status, tail, raw, reason, started, alone,
                                                decide_ms=getattr(self, "decide_ms", 0),
                                                client=self.headers.get("User-Agent") or "", ip=client_ip(self),
                                                key_id=getattr(self, "key_id", "") or "",
                                                first_s=(first_at - started) if streamed and first_at else None)
                        except Exception as e:  # noqa: BLE001 - the monitor must never break serving
                            log(f"Monitor: {e}")
                    found = re.findall(rb'"timings"\s*:\s*(\{[^{}]*\})', tail) if alone and tail else []
                    if found:
                        try:
                            t = json.loads(found[-1])
                            tps = float(t.get("predicted_per_second") or 0)
                            if tps > 0 and (t.get("predicted_n") or 0) >= 8:  # the speed for "fastest first"
                                backend.tps = tps if not backend.tps else 0.7 * backend.tps + 0.3 * tps
                            if router.on_timings and backend.source == "local" and backend.name == "big":
                                router.on_timings(t)
                        except Exception as e:  # noqa: BLE001 - measuring must never break serving
                            log(f"Calibration: {e}")

        return H

    def note_request(self, b: Backend, status: int, tail: bytes, raw: Optional[bytes], reason: str,
                     started: float, alone: bool, decide_ms: int = 0, client: str = "", ip: str = "",
                     key_id: str = "", first_s: Optional[float] = None) -> None:
        """One line for the monitor: from llama-server's "timings" (tokens
        read, reused from the cache, written, and the speeds), else from the
        OpenAI "usage" an external server sends."""
        t: dict = {}
        found = re.findall(rb'"timings"\s*:\s*(\{[^{}]*\})', tail) if tail else []
        if found:
            try:
                t = json.loads(found[-1])
            except ValueError:
                t = {}
        def num(k: bytes) -> int:
            m = re.findall(rb'"' + k + rb'"\s*:\s*(\d+)', tail or b"")
            return int(m[-1]) if m else 0
        reused = int(t.get("cache_n") or 0)
        prompt = (int(t.get("prompt_n") or 0) + reused) if t else num(b"prompt_tokens")
        out = int(t.get("predicted_n") or 0) if t else num(b"completion_tokens")
        e = {"t": int(started), "status": status, "where": b.where, "model": b.group or b.label, "role": b.name,
             "prompt": prompt, "reused": reused, "output": out,
             "pp": round(float(t.get("prompt_per_second") or 0), 1), "tg": round(float(t.get("predicted_per_second") or 0), 1),
             "secs": round(time.time() - started, 1), "reason": reason, "ctx": b.ctx or 0, "alone": alone,
             "image": bool(raw and (b'"image_url"' in raw or b'"input_image"' in raw)),
             "decide_ms": decide_ms, "temp": round(b.temp) if b.temp else None,
             "client": client_name(client), "ip": ip,
             "key": "Admin" if key_id == "admin" else (self.keys.get(key_id) or {}).get("name") or "",
             # speculative decoding (MTP or a draft model): share of the guessed tokens the model kept
             "spec": round(int(t.get("draft_n_accepted") or 0) / int(t["draft_n"]), 2) if t.get("draft_n") else None}
        # time to the first token: measured when the answer was streamed (the first piece the server sent);
        # otherwise worked out from the engine's timings: the whole time less the time it spent writing
        tg_s = float(t.get("predicted_ms") or 0) / 1000
        if first_s is not None and first_s >= 0:
            e["ttft"] = round(first_s, 2)
        elif t and status < 400 and e["secs"] > 0:
            e["ttft"], e["ttft_est"] = round(max(e["secs"] - tg_s, 0), 2), True
        if e.get("ttft") is not None and t.get("prompt_ms") is not None:  # of it: reading the prompt, the rest waiting
            e["ttft_read"] = round(min(float(t.get("prompt_ms") or 0) / 1000, e["ttft"]), 2)
        if e["ctx"] and prompt:  # how full the context was: prompt + answer of the context the model runs with
            e["fill"] = round(min((prompt + out) / e["ctx"], 9.99), 3)
        with self.lock:
            self._note_compress(e)
            self.reqlog.append(e)
            tot = self.reqtotals
            tot["n"] += 1
            tot["prompt"] += prompt
            tot["reused"] += reused
            tot["output"] += out
            tot["pp_ms"] += float(t.get("prompt_ms") or 0)
            tot["tg_ms"] += float(t.get("predicted_ms") or 0)
            self._stats_add(e, float(t.get("prompt_ms") or 0), float(t.get("predicted_ms") or 0))
        self._save_stats()
        if key_id and key_id != "admin":
            self.note_key_use(key_id, e["model"], prompt, reused, out, e["secs"], status < 400, ip)

    def _note_compress(self, e: dict) -> None:
        """Marks a request as "komprimiert?" (caller holds the lock): its client (PC and program) and model sent a
        prompt that filled at least COMPRESS_FROM of the context, and now one at most COMPRESS_TO of that size:
        agents like Hermes summarize the conversation then. Another, shorter chat of the same client looks the
        same, so it is a hint, not a certainty."""
        if not e.get("prompt") or (e.get("status") or 0) >= 400 or not e.get("ctx"):
            return
        last = getattr(self, "ctx_last", None)
        if last is None:
            last = self.ctx_last = {}
        k = (self._stats_origin(e), e.get("model") or "")
        prev = last.get(k)
        if prev and e["t"] - prev[0] <= COMPRESS_WITHIN_S and prev[1] >= COMPRESS_FROM * e["ctx"] \
                and e["prompt"] <= COMPRESS_TO * prev[1]:
            e["compressed"] = True
            e["compressed_from"] = prev[1]
        last[k] = (e["t"], e["prompt"])
        if len(last) > 500:
            for old in sorted(last, key=lambda x: last[x][0])[:100]:
                last.pop(old, None)

    def cancel(self, body: dict) -> dict:
        """The dashboard stops a request: the connection to the model server is closed, so llama-server stops
        working on it (also when it still waits for a slot), and the client gets an error or the answer so far."""
        import socket as _socket

        try:
            aid = int(body.get("id"))
        except (TypeError, ValueError):
            return {"ok": False, "error": "id fehlt"}
        with self.lock:
            a, conn = self.active.get(aid), self.active_conn.get(aid)
            if not a:
                return {"ok": False, "error": "Die Anfrage läuft nicht mehr."}
            a["cancelled"] = True
        log(f"Router: request {aid} ({a.get('client') or '?'} -> {a.get('model')}@{a.get('where')}) cancelled "
            "in the dashboard")
        try:
            if conn is not None and conn.sock is not None:
                conn.sock.shutdown(_socket.SHUT_RDWR)
        except OSError:
            pass
        return {"ok": True}

    def requests_all(self) -> dict:
        """Every request the monitor keeps (the last 500, newest first), for the dashboard's filters."""
        with self.lock:
            reqs = list(self.reqlog)[::-1]
        return {"requests": [{**r, "host": client_host(r.get("ip") or "")} if r.get("ip") else r for r in reqs],
                "kept": self.reqlog.maxlen}

    def monitor(self) -> dict:
        with self.lock:
            reqs = list(self.reqlog)[-200:][::-1]
        reqs = [{**r, "host": client_host(r.get("ip") or "")} if r.get("ip") else r for r in reqs]
        if self.hit_lookup:  # the expert cache's hit rate: the engine reports it a moment after the request
            for r in reqs:
                if r.get("hit") is None and r.get("status") == 200 and time.time() - r["t"] < 3600:
                    try:
                        got = self.hit_lookup(r.get("where") or "", r["t"])
                    except Exception:  # noqa: BLE001 - the monitor must not break
                        got = None
                    if got:
                        r["hit"], r["pcie"] = got
                        for e in self.reqlog:  # keep it, so the host need not keep the request
                            if e["t"] == r["t"] and e.get("where") == r.get("where"):
                                e["hit"], e["pcie"] = got
        now = time.time()
        with self.lock:
            active = [dict(a) for a in self.active.values()]
            queues = {}  # what the hosts report: running and waiting in llama-server's own queue
            for b in self.backends:
                if b.inflight:
                    queues[b.where] = queues.get(b.where, 0) + b.inflight
        live = []
        for a in sorted(active, key=lambda x: x["t"]):
            secs = now - a["t"]
            # a streamed answer shows when its first tokens came; before that it waits for a slot or reads
            # the prompt (llama-server does not say which); a non-streamed one only ends
            state = "schreibt" if a["first"] else ("wartet oder liest" if a["stream"] else "in Arbeit")
            live.append({"id": a.get("id"), "cancelled": bool(a.get("cancelled")), "since": int(a["t"]), "secs": round(secs, 1), "state": state, "where": a["where"],
                         "model": a["model"], "role": a["role"], "reason": a["reason"], "client": a["client"],
                         "key": a["key"], "host": client_host(a["ip"]) if a.get("ip") else "", "ip": a.get("ip") or "",
                         "first_s": round(a["first"] - a["t"], 1) if a["first"] else None,
                         "kb": round(a["out_bytes"] / 1024, 1)})
        with self.lock:
            return {"requests": reqs, "totals": dict(self.reqtotals), "active": live}

    def start(self, host: str, port: int) -> bool:
        import threading

        threading.Thread(target=self.watch_health, daemon=True).start()
        threading.Thread(target=self.flush_loop, daemon=True).start()
        return _start_http(host, port, self.handler()) is not None


# ── Host manager (master) ───────────────────────────────────────────────────
#
# Finds the hosts (mDNS, or --hosts), polls their state every 5 s, pushes
# the model each one should load (from the dashboard or --assign, kept in
# hosts.json) and gives the router a backend for every host that is ready.
# A host keeps its model when the master restarts or forgets it.

HOSTS_STATE = CONFIG_DIR / "hosts.json"


class HostManager:
    def __init__(self, args, router: Router, key: str, known: Optional[Known] = None):
        import threading

        # Addresses where a PC worker answers right now (the dashboard's LAN scan):
        # a sleeping host there is that PC from before it became a worker.
        self.worker_ips: set[str] = set()

        self.args, self.router, self.key = args, router, key
        self.known = known or Known()
        self.sleep_min: dict[str, int] = {}  # host id -> minutes without requests before it sleeps
        self.efforts: dict[str, str] = {}  # host id -> thinking level for requests that name none
        self.last_active: dict[str, float] = {}
        self.last_served: dict[str, int] = {}
        self.lock = threading.RLock()
        self.hosts: dict[str, dict] = {}  # id -> addr, port, name, status, seen, error
        self.assign: dict[str, Optional[dict]] = {}  # id -> wanted assignment (None: unload)
        self.maint: set[str] = set()  # PCs in maintenance (dashboard): out of the routing
        self.removed: dict[str, dict] = {}  # PCs removed in the dashboard: not taken in again
        self.pending_cli = [self._parse_assign(x) for x in (args.assign or [])]
        self.extra = []
        for ep in (args.hosts or "").split(","):
            ep = ep.strip()
            if ep:
                h, _, p = ep.rpartition(":")
                self.extra.append((h or ep, int(p) if h else HOST_CTL_PORT))
        try:
            saved = json.loads(HOSTS_STATE.read_text())
            self.assign, self.sleep_min = saved.get("assign", {}), saved.get("sleep", {})
            self.efforts = {k: v for k, v in (saved.get("effort") or {}).items() if v in HOST_EFFORTS}
            self.maint = set(saved.get("maint") or [])
            self.removed = dict(saved.get("removed") or {})
        except (OSError, ValueError):
            pass
        # hosts seen before that are off or asleep now: listed, and woken on demand
        for mid, rec in self.known.machines.items():
            if rec.get("kind") == "host" and rec.get("ip") and rec.get("port") and \
                    (rec.get("pc") or mid) not in self.removed:
                self.hosts[mid] = {"addr": rec["ip"], "port": int(rec["port"]), "path": rec.get("path") or "",
                                   "name": rec.get("name", rec["ip"]), "status": {}, "seen": 0, "error": "",
                                   "asleep": True, "pc": rec.get("pc") or mid}
        self.last_scan = 0.0
        self.rescan = False  # a PC changed its layout: ask every host again
        self.pushed: dict[str, tuple] = {}  # id -> (assignment, time) last sent

    @staticmethod
    def _parse_assign(text: str) -> dict:
        """HOST=MODEL[,role=big|fast|extra][,name=NAME][,ctx=N]"""
        target, _, rest = text.partition("=")
        parts = [p.strip() for p in rest.split(",")]
        a = {"match": target.strip(), "model": parts[0], "role": "big", "name": "", "ctx": None}
        for p in parts[1:]:
            k, _, v = p.partition("=")
            if k == "role" and v in ("big", "fast", "extra"):
                a["role"] = v
            elif k == "name":
                a["name"] = v
            elif k == "ctx" and v.isdigit():
                a["ctx"] = int(v)
            elif k == "kv" and v in KV_BYTES:
                a["kv"] = v
        if not a["match"] or not a["model"]:
            die(f"--assign {text}: expected HOST=MODEL[,role=big|fast|extra][,name=NAME][,ctx=N]")
        return a

    def save(self) -> None:
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            HOSTS_STATE.write_text(json.dumps({"assign": self.assign, "sleep": self.sleep_min, "effort": self.efforts,
                                               "maint": sorted(getattr(self, "maint", set())),
                                               "removed": getattr(self, "removed", {})}))
        except OSError as e:
            log(f"Hosts: could not save the assignments ({e})")

    # Talking to hosts ----------------------------------------------------------

    def _call(self, h: dict, path: str, body: Optional[dict] = None, timeout: float = 5) -> dict:
        import urllib.request

        req = urllib.request.Request(f"http://{h['addr']}:{h['port']}{h.get('path') or ''}{path}",
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": f"Bearer {self.key}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def discover(self) -> None:
        found = []
        try:
            found = [(p.host, p.port) for p in scan(3.0) if p.kind == "host"]
        except Exception:  # noqa: BLE001 - mDNS trouble: --hosts still works
            pass
        for addr, port in found + self.extra:
            # A PC with one model per GPU has a host for each GPU (path /gpuN); the
            # first answers without a path too and lists them all.
            known_here = [h for h in self.hosts.values() if h["addr"] == addr and h["port"] == port]
            if known_here and all(not h.get("asleep") for h in known_here) and \
                    time.time() - min(h.get("seen", 0) for h in known_here) < 60 and not self.rescan:
                continue
            try:
                root = self._call({"addr": addr, "port": port}, "/status")
            except Exception as e:  # noqa: BLE001
                if not known_here:
                    log(f"Host {addr}:{port} doesn't answer ({e}); a wrong key gives HTTP 401")
                continue
            if root.get("state") == "pairing":
                continue  # waits for its key (the pairer gives it this master's)
            if (root.get("pc") or root.get("id")) in self.removed:
                continue  # removed in the dashboard: only "Wieder aufnehmen" brings it back
            for slot in root.get("slots") or [{"id": root["id"], "path": ""}]:
                if slot["id"] in self.hosts and not self.hosts[slot["id"]].get("asleep"):
                    continue
                try:
                    st = root if slot["id"] == root["id"] else \
                        self._call({"addr": addr, "port": port, "path": slot["path"]}, "/status")
                except Exception:  # noqa: BLE001 - switching layouts: next time
                    continue
                name = st.get("name") or st.get("host", addr)
                with self.lock:
                    self.hosts[st["id"]] = {"addr": addr, "port": port, "path": slot["path"], "name": name,
                                            "status": st, "seen": time.time(), "error": "",
                                            "asleep": st.get("state") == "asleep", "pc": st.get("pc") or st["id"]}
                self.known.note(st["id"], "host", name, addr, {**st, "port": port, "path": slot["path"]})
                log(f"Host {name} ({addr}:{port}{slot['path']}) found: {st.get('state')}"
                    + (f", {st.get('model')}" if st.get("model") else ""))
        self.rescan = False

    def _prune(self, st: dict) -> None:
        """A PC switched its layout: its hosts that no longer exist go (their
        assignment stays, for when it switches back)."""
        pc, slots = st.get("pc"), st.get("slots")
        if not pc or slots is None:
            return
        valid = {x["id"] for x in slots}
        with self.lock:
            gone = [hid for hid, h in self.hosts.items() if h.get("pc") == pc and hid not in valid]
            for hid in gone:
                log(f"Host {self.hosts[hid]['name']}: gone (the PC now has {len(valid)} model slot(s))")
                del self.hosts[hid]
                self.known.forget(hid)
        if len(valid) > sum(1 for h in self.hosts.values() if h.get("pc") == pc):
            self.rescan = True
            self.last_scan = 0  # find the new ones now

    def poll(self) -> None:
        for hid, h in list(self.hosts.items()):
            if hid not in self.hosts:
                continue  # pruned by a sibling
            try:
                st = self._call(h, "/status", timeout=3)
                if st.get("id") != hid:  # the PC switched layouts: this path belongs to another host now
                    self._prune(st)
                    if hid in self.hosts and st.get("pc") == self.hosts[hid].get("pc"):
                        with self.lock:
                            self.hosts.pop(hid, None)
                        self.known.forget(hid)
                    self.rescan, self.last_scan = True, 0
                    continue
                with self.lock:
                    h.update(status=st, seen=time.time(), error="", asleep=st.get("state") == "asleep",
                             pc=st.get("pc") or hid, fails=0)
                self.known.note(hid, "host", h["name"], h["addr"], {**st, "port": h["port"], "path": h.get("path", "")})
                self._prune(st)
            except Exception as e:  # noqa: BLE001
                with self.lock:
                    h["fails"] = h.get("fails", 0) + 1
                    if hid in self.known.machines and h["fails"] < 3 and not h.get("asleep"):
                        pass  # one slow answer (busy loading, nvidia-smi hanging) isn't sleep yet
                    elif hid in self.known.machines and not h.get("asleep") and port_open(h["addr"], h["port"]):
                        # it takes the connection but /status is slow (busy CPU, nvidia-smi hanging): awake, not
                        # asleep; marking it asleep would show "schläft" and send wake-ups to a running PC
                        if h["fails"] in (3, 20) or h["fails"] % 100 == 0:
                            log(f"Host {h['name']}: status slow ({e}), the PC is on")
                    elif hid in self.known.machines:
                        h["asleep"] = True  # off or asleep: it can be woken
                        h["error"] = ""
                    else:
                        h["error"] = str(e)[:160]
                        if time.time() - h["seen"] > 300:  # gone for 5 minutes: forget it until it's back
                            del self.hosts[hid]
                continue
            self._apply_cli(hid, h)
            self.ensure(hid)

    def _apply_cli(self, hid: str, h: dict) -> None:
        for a in list(self.pending_cli):
            if a["match"] in (hid, h["name"], h["addr"], f"{h['addr']}:{h['port']}"):
                self.assign[hid] = {k: a.get(k) for k in ("model", "role", "name", "ctx", "kv")}
                self.pending_cli.remove(a)
                self.save()

    def ensure(self, hid: str, force: bool = False) -> None:
        """Sends the wanted assignment when the host has another one (force:
        anyway, e.g. to retry after an error)."""
        h = self.hosts.get(hid)
        if not h or hid not in self.assign:
            return
        want = self.assign[hid]
        have = (h["status"] or {}).get("assignment")
        if want is None:
            if have:
                self._send(hid, "/unload", {})
            return
        keys = ("model", "role", "name", "ctx")
        if not force and have and all(have.get(k) == want.get(k) for k in keys) \
                and (have.get("kv") or "f16") == (want.get("kv") or "f16") \
                and (have.get("vision") or "auto") == (want.get("vision") or "auto") \
                and (have.get("engine") or "llama") == (want.get("engine") or "llama") \
                and (have.get("strata_gpus") or "") == (want.get("strata_gpus") or "") \
                and (have.get("spec") or "off") == (want.get("spec") or "off") \
                and (have.get("parallel") or 0) == (want.get("parallel") or 0):  # older hosts: no such fields
            return
        last = self.pushed.get(hid)
        if last and last[0] == json.dumps(want, sort_keys=True) and time.time() - last[1] < 60:
            return  # sent a moment ago; the host reports it soon
        self._send(hid, "/assign", want)

    def _send(self, hid: str, path: str, body: dict) -> None:
        h = self.hosts[hid]
        try:
            st = self._call(h, path, body, timeout=10)
            with self.lock:
                h["status"] = st
            self.pushed[hid] = (json.dumps(body, sort_keys=True), time.time())
            log(f"Host {h['name']}: {path.strip('/')}" + (f" {body['model']}" if body.get("model") else ""))
        except Exception as e:  # noqa: BLE001
            h["error"] = f"{path}: {e}"[:160]

    def remove(self, hid: str) -> dict:
        """The dashboard: a PC that is gone or no longer wanted. Its hosts
        unload their models (if they answer), and the master forgets them,
        their assignments and settings, and doesn't take the PC in again when
        it shows up, until "Wieder aufnehmen"."""
        h = self.hosts.get(hid) or {}
        pc = h.get("pc") or hid
        with self.lock:
            mine = [x for x, y in self.hosts.items() if (y.get("pc") or x) == pc]
        for x in mine:
            if not self.hosts[x].get("asleep"):
                try:
                    self._call(self.hosts[x], "/unload", {}, timeout=5)
                except Exception:  # noqa: BLE001 - off, or gone: forget it anyway
                    pass
        with self.lock:
            name = (h.get("status") or {}).get("host") or h.get("name") or pc
            self.removed[pc] = {"name": str(name).split(" · ")[0], "addr": h.get("addr", ""), "at": int(time.time())}
            for x in mine:
                self.hosts.pop(x, None)
                self.assign.pop(x, None)
                self.sleep_min.pop(x, None)
                self.efforts.pop(x, None)
                self.pushed.pop(x, None)
                self.known.forget(x)
            self.maint.discard(pc)
        log(f"Host {name}: removed from the dashboard")
        self.save()
        self.update_router()
        return self.info()

    def restore(self, pc: str) -> dict:
        with self.lock:
            rec = self.removed.pop(pc, None)
        if rec:
            log(f"Host {rec.get('name')}: taken in again")
            self.save()
            self.rescan, self.last_scan = True, 0
        return self.info()

    def in_maint(self, hid: str) -> bool:
        """Maintenance (dashboard): the PC is out of the routing, not woken
        and not put to sleep, e.g. while it is off or being worked on."""
        h = self.hosts.get(hid) or {}
        return (h.get("pc") or hid) in getattr(self, "maint", set())

    def expert_hit(self, where: str, t: float) -> Optional[tuple]:
        """Strata's (Maya's) expert cache hit rate for the request that started on host `where` at time t."""
        best = None
        with self.lock:
            for h in self.hosts.values():
                if h.get("name") != where:
                    continue
                for rec in ((h.get("status") or {}).get("metrics") or {}).get("expert_hits") or []:
                    d = abs(float(rec[0]) - t)
                    if d <= 3 and (best is None or d < best[0]):
                        best = (d, rec[1], rec[2])
        return (best[1], best[2]) if best else None

    def update_router(self) -> None:
        backends = []
        with self.lock:
            for hid, h in self.hosts.items():
                if self.in_maint(hid):
                    continue
                st = h.get("status") or {}
                rec = self.known.machines.get(hid, {})
                if h.get("asleep") and h["addr"] in self.worker_ips:
                    continue  # the PC is a worker now
                if h.get("asleep"):
                    # still offered: the router wakes it when a request needs it
                    a = (st.get("assignment") or self.assign.get(hid) or {})
                    label = st.get("model") or rec.get("model") or ""
                    if not a or not label:
                        continue
                    backends.append(Backend(a.get("role") or "big",
                                            f"http://{h['addr']}:{st.get('api_port') or rec.get('api_port') or HOST_API_PORT}"
                                            f"{h.get('path') or ''}",
                                            self.key, label, group=a.get("name") or label, where=h["name"],
                                            source=hid, ctx=st.get("ctx") or 0, asleep=True, status="asleep",
                                            effort=self.efforts.get(hid, "")))
                    continue
                a = st.get("assignment") or {}
                if st.get("state") != "ready" or not st.get("model") or h.get("error"):
                    continue
                backends.append(Backend(a.get("role") or "big",
                                        f"http://{h['addr']}:{st.get('api_port', HOST_API_PORT)}{h.get('path') or ''}",
                                        self.key, st["model"], group=a.get("name") or st["model"],
                                        where=h["name"], source=hid, ctx=st.get("ctx") or 0,
                                        est_tps=float(st.get("estimate_tps") or 0), temp=host_gpu_temp(st),
                                        effort=self.efforts.get(hid, "")))
            embedders = []
            for hid, h in self.hosts.items():
                st = h.get("status") or {}
                em = st.get("embed") or {}
                if em.get("state") == "ready" and not h.get("asleep") and not h.get("error") and not self.in_maint(hid):
                    embedders.append({"base": f"http://{h['addr']}:{st.get('api_port', HOST_API_PORT)}/embed",
                                      "key": self.key, "where": h["name"], "model": em.get("model")})
            imagers = []
            for hid, h in self.hosts.items():
                st = h.get("status") or {}
                im = st.get("image") or {}
                if im.get("state") == "ready" and not h.get("asleep") and not h.get("error") and not self.in_maint(hid):
                    engine = im.get("engine") or "sdcpp"
                    imagers.append({"base": f"http://{h['addr']}:{st.get('api_port', HOST_API_PORT)}"
                                            + ("/comfy" if engine == "comfyui" else "/image"),
                                    "key": self.key, "where": h["name"], "model": im.get("model"),
                                    "engine": engine})
            hearers = []
            for hid, h in self.hosts.items():
                st = h.get("status") or {}
                sp = st.get("speech") or {}
                if sp.get("state") == "ready" and not h.get("asleep") and not h.get("error") and not self.in_maint(hid):
                    hearers.append({"base": f"http://{h['addr']}:{st.get('api_port', HOST_API_PORT)}/speech",
                                    "key": self.key, "where": h["name"], "model": sp.get("model"),
                                    "device": sp.get("device") or "cpu", "busy": sp.get("busy") or 0})
        self.router.set_hosts(backends)
        self.router.set_embedders(embedders)
        self.router.set_imagers(imagers)
        self.router.set_hearers(hearers)

    # Sleep and wake ------------------------------------------------------------

    def check_sleep(self) -> None:
        """Hosts with a sleep time that had no request for that long go to sleep."""
        now = time.time()
        for hid, h in list(self.hosts.items()):
            if self.in_maint(hid):
                continue
            st = h.get("status") or {}
            mins = int(self.sleep_min.get(hid, self.args.host_sleep or 0) or 0)
            served = sum(b.served for b in self.router.backends if b.source == hid)
            busy = any(b.inflight for b in self.router.backends if b.source == hid) or \
                (st.get("metrics") or {}).get("requests_processing")
            if busy or served != self.last_served.get(hid) or st.get("state") != "ready":
                self.last_active[hid] = now
                self.last_served[hid] = served
                continue
            if not mins or h.get("asleep") or not st.get("can_sleep") or hid not in self.known.machines:
                continue
            if now - self.last_active.setdefault(hid, now) > mins * 60:
                # a PC with a model per GPU sleeps only when all of them may
                siblings = [x for x, y in self.hosts.items() if y.get("pc") == h.get("pc") and x != hid]
                if all(self._may_sleep(x, now) for x in siblings):
                    self.sleep(hid, f"{mins} min without requests")

    def _may_sleep(self, hid: str, now: float) -> bool:
        h = self.hosts[hid]
        st = h.get("status") or {}
        mins = int(self.sleep_min.get(hid, self.args.host_sleep or 0) or 0)
        if h.get("asleep") or not st.get("assignment"):
            return True
        return bool(mins) and st.get("state") == "ready" and now - self.last_active.get(hid, now) > mins * 60

    def sleep(self, hid: str, why: str) -> None:
        h = self.hosts.get(hid)
        if not h:
            return
        log(f"Host {h['name']}: going to sleep ({why})")
        self._send(hid, "/sleep", {})
        if (h.get("status") or {}).get("state") == "asleep":
            with self.lock:
                for y in self.hosts.values():  # the whole PC sleeps
                    if y.get("pc") == h.get("pc"):
                        y["asleep"] = True
            self.update_router()

    def wake(self, hid: str, force: bool = False) -> bool:
        ok = self.known.wake(hid, force)
        if ok:
            self.last_active[hid] = time.time()
        return ok

    def wake_and_wait(self, backend: Backend) -> Optional[Backend]:
        """For the router: wakes the host behind a backend and waits until its
        model answers (the request waits that long). Returns the backend to
        use then (while loading, the host has none, so it is a new one)."""
        hid = backend.source
        if not self.wake(hid) and not self.known.recently_woken(hid):
            return None
        deadline = time.time() + WAKE_WAIT_S
        while time.time() < deadline:
            ready = next((b for b in self.router.backends if b.source == hid and b.healthy and not b.asleep), None)
            if ready:
                return ready
            time.sleep(2)
        return None

    def loop(self) -> None:
        while True:
            try:
                if time.time() - self.last_scan > 30:
                    self.last_scan = time.time()
                    self.discover()
                self.poll()
                self.update_router()
                self.check_sleep()
            except Exception as e:  # noqa: BLE001 - keep managing
                log(f"Hosts: {e}")
            time.sleep(5)

    def start(self) -> None:
        import threading

        threading.Thread(target=self.loop, daemon=True).start()

    # Dashboard ---------------------------------------------------------------

    def api(self, body: dict) -> dict:
        import threading

        if body.get("restore"):
            return self.restore(str(body["restore"]))
        hid = str(body.get("host") or "")
        if hid not in self.hosts:
            return {"error": "unknown host"}
        if body.get("remove"):
            return self.remove(hid)
        if "maintenance" in body:
            key = self.hosts[hid].get("pc") or hid
            if not hasattr(self, "maint"):
                self.maint = set()
            if body["maintenance"]:
                self.maint.add(key)
            else:
                self.maint.discard(key)
                self.last_active[hid] = time.time()  # the sleep timer starts afresh
            log(f"Host {self.hosts[hid]['name']}: maintenance {'on' if body['maintenance'] else 'off'}")
            self.save()
            self.update_router()
            return self.info()
        if body.get("wake"):
            self.wake(hid, force=True)
            return self.info()
        if body.get("tune"):
            try:
                res = self._call(self.hosts[hid], "/tune", {"action": str(body["tune"]), "name": body.get("name"),
                                                            "id": body.get("id")}, timeout=10)
            except Exception as e:  # noqa: BLE001
                return {**self.info(), "error": f"autotune: {e}"}
            if res.get("error"):
                return {**self.info(), "error": res["error"]}
            return self.info()
        if body.get("models"):
            h = dict(self.hosts[hid], path="")  # the PC's first host speaks for its drives
            m = body["models"] if isinstance(body["models"], dict) else {"action": str(body["models"])}
            try:
                res = self._call(h, "/models", {k: m.get(k) for k in ("action", "id", "mode", "mount")}, timeout=150)
            except Exception as e:  # noqa: BLE001
                return {**self.info(), "error": f"Modelle: {e}"}
            if res.get("error"):
                return {**self.info(), "error": res["error"]}
            if m.get("action") == "delete":
                log(f"Host {self.hosts[hid]['name']}: model deleted ({(res.get('result') or {}).get('deleted')})")
            return {**self.info(), "models_result": res.get("result") or {}}
        if body.get("power"):
            h = dict(self.hosts[hid], path="")  # the PC's first host speaks for its cards
            try:
                res = self._call(h, "/power", {"limits": body["power"]}, timeout=30)
            except Exception as e:  # noqa: BLE001
                return {**self.info(), "error": f"Power-Limit: {e}"}
            if not res.get("ok"):
                return {**self.info(), "error": res.get("error") or "Power-Limit fehlgeschlagen"}
            log(f"Host {self.hosts[hid]['name']}: power limits {body['power']}")
            return self.info()
        if body.get("strata"):
            try:
                res = self._call(self.hosts[hid], "/strata",
                                 {"action": str(body["strata"]),
                                  **{k: body[k] for k in ("config", "context", "kv", "user", "model", "gpus", "engine", "family", "roles")
                                     if k in body}},
                                 timeout=10)
            except Exception as e:  # noqa: BLE001
                return {**self.info(), "error": f"{EXTS.get(str(body.get('engine') or ''), STRATA_X).label}: {e}"}
            if res.get("error"):
                return {**self.info(), "error": res["error"]}
            with self.lock:
                self.hosts[hid]["status"] = res
            return self.info()
        if body.get("layout"):
            h = dict(self.hosts[hid], path="")  # the PC's first host answers for the layout
            try:
                res = self._call(h, "/layout", {"layout": str(body["layout"]), "groups": body.get("groups") or []},
                                 timeout=10)
            except Exception as e:  # noqa: BLE001
                return {**self.info(), "error": f"layout: {e}"}
            if not res.get("ok"):
                return {**self.info(), "error": res.get("error") or "layout failed"}
            log(f"Host {h['name']}: layout {body['layout']}")
            # The model the PC's first host ran keeps running on the new first host
            # (the host does that too; the master must not push the old wish back).
            pc = self.hosts[hid].get("pc") or hid
            with self.lock:
                old_first = next((x for x, y in self.hosts.items()
                                  if y.get("pc") == pc and (y.get("status") or {}).get("layout_owner")), None)
                want = self.assign.get(old_first) if old_first else None
                if want is None and old_first:
                    want = (self.hosts[old_first].get("status") or {}).get("assignment")
                new_first = {"split": pc, "groups": f"{pc}-grp0"}.get(body["layout"], f"{pc}-gpu0")
                if want:
                    self.assign[new_first] = {k: want.get(k) for k in ("model", "role", "name", "ctx", "kv", "engine",
                                                                              "strata_gpus", "spec", "parallel")
                                              if want.get(k) is not None or k not in ("engine", "strata_gpus", "spec", "parallel")}
                    self.pushed.pop(new_first, None)
            self.save()
            self.rescan, self.last_scan = True, 0
            return self.info()
        for kind, label in (("embed", "Embeddings"), ("image", "Bilder"), ("speech", "Spracherkennung")):
            if kind not in body:
                continue
            h = dict(self.hosts[hid], path="")  # the PC's first host answers for its side models
            em = body.get(kind) or {}
            try:
                res = self._call(h, "/" + kind, {"model": str(em.get("model") or ""),
                                                 "device": str(em.get("device") or "cpu"),
                                                 **{k: str(em[k]) for k in ("engine", "language", "url")
                                                    if em.get(k)}},
                                 timeout=15)
            except Exception as e:  # noqa: BLE001
                return {**self.info(), "error": f"{label}: {e}"}
            if not res.get("ok"):
                return {**self.info(), "error": res.get("error") or f"{label}: fehlgeschlagen"}
            log(f"Host {h['name']}: {label} {em.get('model') or 'aus'} ({em.get('device') or 'cpu'})")
            if res.get("reserve_changed"):
                self.rescan, self.last_scan = True, 0
            return self.info()
        if body.get("sleep"):
            threading.Thread(target=self.sleep, args=(hid, "from the dashboard"), daemon=True).start()
            return self.info()
        if "effort" in body:  # the router's default for this model: no reload
            v = str(body.get("effort") or "")
            if v and v not in HOST_EFFORTS:
                return {**self.info(), "error": f"Denkstufe: {', '.join(HOST_EFFORTS)} oder leer"}
            if v:
                self.efforts[hid] = v
            else:
                self.efforts.pop(hid, None)
            self.save()
            self.update_router()
            return self.info()
        if "sleep_min" in body:
            v = str(body.get("sleep_min") or "0")
            self.sleep_min[hid] = int(v) if v.isdigit() else 0
            self.last_active[hid] = time.time()
            self.save()
            return self.info()
        if body.get("unload"):
            self.assign[hid] = None
        else:
            model = str(body.get("model") or "").strip()
            if not model:
                return {"error": "model missing"}
            ctx = body.get("ctx")
            self.assign[hid] = {"model": model, "role": body.get("role") if body.get("role") in ("big", "fast", "extra")
                                else "big", "name": str(body.get("name") or "").strip(),
                                "ctx": parse_ctx(ctx),
                                "kv": body.get("kv") if body.get("kv") in KV_BYTES else "f16",
                                "vision": body.get("vision") if body.get("vision") in ("auto", "cpu", "off") else "auto"}
            if body.get("spec") in ("mtp", "draft") and body.get("engine") not in EXTS:
                self.assign[hid]["spec"] = body["spec"]
            if parse_parallel(body.get("parallel")):
                self.assign[hid]["parallel"] = parse_parallel(body.get("parallel"))
            if body.get("engine") in EXTS:  # Strata's or Maya's <engine>-*.json brings context and the rest
                gpus = str(body.get("strata_gpus") or "").replace(" ", "")
                self.assign[hid].update(engine=body["engine"], ctx=None, kv="f16", vision="auto",
                                        strata_gpus=gpus if STRATA_GPU_RE.match(gpus) else "")
        self.save()
        self.pushed.pop(hid, None)
        # a click always reaches the host, also when it has this assignment already
        # (after a failed download or start the same "Laden" must try again)
        threading.Thread(target=self.ensure, args=(hid, True), daemon=True).start()
        return self.info()

    def info(self) -> dict:
        with self.lock:
            hosts = []
            for hid, h in self.hosts.items():
                st = h.get("status") or {}
                if h.get("asleep") and h["addr"] in self.worker_ips:
                    continue  # the PC is a worker now; switched back to host, it shows up again
                hosts.append({"id": hid, "name": h["name"], "addr": f"{h['addr']}:{h['port']}",
                              "error": h.get("error", ""), "want": self.assign.get(hid, "–"),
                              "asleep": bool(h.get("asleep")), "wakeable": hid in self.known.machines,
                              "waking": self.known.recently_woken(hid),
                              "sleep_min": int(self.sleep_min.get(hid, self.args.host_sleep or 0) or 0),
                              "effort": self.efforts.get(hid, ""),
                              "maintenance": self.in_maint(hid),
                              "can_sleep": bool((h.get("status") or {}).get("can_sleep")),
                              "switchable": bool((h.get("status") or {}).get("switchable")),
                              "pc": h.get("pc"), "path": h.get("path") or "",
                              # reachable now (answered the last poll), apart from what its model does
                              "online": not h.get("asleep") and not h.get("error") and not h.get("fails")
                              and time.time() - (h.get("seen") or 0) < 60,
                              "slow": bool(h.get("fails")) and not h.get("asleep"),
                              "seen_ago": int(time.time() - h["seen"]) if h.get("seen") else None,
                              **{k: st.get(k) for k in ("state", "error", "assignment", "model", "ctx",
                                                       "estimate_tps", "progress", "models", "stats", "layout",
                                                       "gpus", "layout_owner", "slot", "gpu", "switching", "tune_job", "tuned", "groups", "group", "nv_index",
                                                       "note", "snapshots", "rollback", "engine", "strata", "strata_install", "maya", "maya_install", "polystrata", "polystrata_install", "ninfer", "ninfer_install", "vllm", "vllm_install", "spec_info",
                                                       "embed", "image", "speech", "power", "storage", "ext_progress",
                                                       "nvidia_error")},
                              "busy": (st.get("metrics") or {}).get("requests_processing"),
                              "waiting": (st.get("metrics") or {}).get("requests_deferred")})
                if h.get("error"):
                    hosts[-1]["state"], hosts[-1]["error"] = "unreachable", h["error"]
                elif h.get("asleep"):
                    hosts[-1]["state"] = "asleep"
        return {"hosts": sorted(hosts, key=lambda x: x["name"]),
                "removed": [{"pc": pc, **r} for pc, r in sorted(self.removed.items(), key=lambda x: x[1].get("name", ""))],
                "catalog": [{"key": k, "desc": d} for k, _r, _q, d in CATALOG]}


def _router_initial(arg: str, has_fast: bool) -> tuple[bool, str]:
    saved = {}
    try:
        saved = json.loads(ROUTER_STATE.read_text())
    except (OSError, ValueError):
        pass
    mode = saved.get("mode", "heuristic")
    if arg == "on":
        return True, mode
    if arg == "off":
        return False, mode
    return bool(saved.get("enabled", has_fast)), mode


def plan_fast(args, devices: list[Device]) -> tuple[list[str], dict, dict]:
    """Where the fast model runs: --fast-device, or the local GPU it fits on
    best (smallest that fits), or the CPU. Returns the llama-server command,
    the VRAM to keep free on that GPU for the big model's planning, and info."""
    model = str(Path(args.fast_model).expanduser().resolve())
    if not Path(model).is_file():
        die(f"No such model: {model}")
    m = gguf_info(model, args.fast_ctx, getattr(args, "kv", "f16"))
    need = m.size_mb + m.kv_layer_mb * m.n_layer + GPU_RESERVE_MB
    gpus = usable_gpus(devices)
    dev: Optional[Device] = None
    if args.fast_device:
        if args.fast_device.upper() != "CPU":
            dev = next((d for d in devices if d.name == args.fast_device), None)
            if dev is None:
                die(f"--fast-device {args.fast_device}: no such device ({', '.join(d.name for d in devices)})")
    else:
        fits = [d for d in gpus if d.free_mb * GPU_SHARE >= need]
        dev = min(fits, key=lambda d: d.free_mb) if fits else None
        if dev is None:
            log(f"Fast model ({need/1024:.1f} GB with cache) fits on no GPU here: it runs on the CPU.")
    port = args.port + 2
    cmd = [find_bin("llama-server"), "-m", model, "-c", str(args.fast_ctx), "--fit", "off",
           "--host", "127.0.0.1", "--port", str(port), "--metrics"] + kv_flags(getattr(args, "kv", "f16"))
    cmd += ["-ngl", "999", "--device", dev.name] if dev else ["-ngl", "0", "--device", "none"]
    reserve = {dev.name: need} if dev else {}
    if dev is None or dev.type == "igpu":
        reserve["__host__"] = need  # on the CPU or an iGPU it lives in this PC's RAM
    info = {"model": Path(model).stem, "device": f"{dev.name} {dev.description}" if dev else "CPU",
            "size_gb": round(m.size_mb / 1024, 1), "ctx": args.fast_ctx, "port": port,
            "need_gb": round(need / 1024, 1)}
    return cmd, reserve, info


# ── Draft model (speculative decoding) ──────────────────────────────────────
#
# A small model of the same family (same tokenizer) writes a few tokens
# ahead; the big model checks them in one pass and keeps the ones it would
# have written. Same output, often 1.5-2x the tokens per pass. It pays most
# when the big model is split over the network: every pass costs network
# round trips, and the draft runs on the master without any.

DRAFT_CATALOG = [
    # key, repo, quant, for which architectures (prefix match; vocab is checked anyway)
    ("qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF", "Q8_0", ("qwen35", "qwen36", "qwen37", "qwen38")),
    ("qwen3-0.6b", "bartowski/Qwen_Qwen3-0.6B-GGUF", "Q8_0", ("qwen3",)),
    ("llama-3.2-1b", "bartowski/Llama-3.2-1B-Instruct-GGUF", "Q8_0", ("llama",)),
]
DRAFT_MAX_SHARE = 0.12  # a draft larger than this share of the big model rarely pays off
DRAFT_MIN_MB = 500  # the smallest catalog drafts (Q8_0) are about this size
DRAFT_N_MAX = 8
HOST_MTP_DEPTH = 2  # tokens MTP guesses ahead on a host (more rarely pays off: later guesses miss more often)


def gguf_vocab(path: str) -> Optional[dict]:
    """Tokenizer type, BOS/EOS and the token list from a GGUF header."""
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    want = {"tokenizer.ggml.model", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token", "tokenizer.ggml.tokens"}
    out: dict = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            _v, _nt, n_kv = struct.unpack("<IQQ", f.read(20))

            def read_str() -> str:
                (n,) = struct.unpack("<Q", f.read(8))
                return f.read(n).decode("utf-8", "replace")

            def read_val(t: int, keep: bool):
                if t in scalar:
                    fmt = "<" + scalar[t]
                    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                if t == 8:
                    return read_str()
                if t == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if et in scalar and not keep:
                        f.seek(struct.calcsize("<" + scalar[et]) * n, 1)
                        return None
                    vals = [read_val(et, keep) for _ in range(n)]
                    return vals if keep else None
                raise ValueError(f"GGUF value type {t}")

            for _ in range(n_kv):
                key = read_str()
                (t,) = struct.unpack("<I", f.read(4))
                v = read_val(t, key in want)
                if key in want:
                    out[key] = v
                if len(out) == len(want):
                    break
    except (OSError, struct.error, ValueError):
        return None
    return out


def vocab_compatible(target: str, draft: str) -> tuple[bool, str]:
    """llama.cpp's own check (common_speculative_are_compatible): same
    tokenizer type, same BOS/EOS, sizes within 128, same tokens from id 5."""
    a, b = gguf_vocab(target), gguf_vocab(draft)
    if not a or not b:
        return False, "could not read the tokenizer"
    if a.get("tokenizer.ggml.model") != b.get("tokenizer.ggml.model"):
        return False, f"tokenizer {a.get('tokenizer.ggml.model')} vs {b.get('tokenizer.ggml.model')}"
    for k, d in (("add_bos_token", False), ("add_eos_token", False)):
        if bool(a.get(f"tokenizer.ggml.{k}", d)) != bool(b.get(f"tokenizer.ggml.{k}", d)):
            return False, k.replace("_", " ") + " differs"
    for k, flag in (("bos_token_id", "add_bos_token"), ("eos_token_id", "add_eos_token")):
        if a.get(f"tokenizer.ggml.{flag}") and a.get(f"tokenizer.ggml.{k}") != b.get(f"tokenizer.ggml.{k}"):
            return False, k.replace("_", " ") + " differs"
    ta, tb = a.get("tokenizer.ggml.tokens") or [], b.get("tokenizer.ggml.tokens") or []
    if not ta or not tb or abs(len(ta) - len(tb)) > 128:
        return False, f"vocab size {len(ta)} vs {len(tb)}"
    n = min(len(ta), len(tb))
    if ta[5:n] != tb[5:n]:
        return False, "different tokens"
    return True, ""


def find_draft(args, main: str) -> Optional[str]:
    """The draft model for --draft-model: a path, or auto (a fitting GGUF on
    this PC, else a small model of the same family from the catalog)."""
    choice = (args.draft_model or "off").strip()
    if choice.lower() in ("off", "none", "no", "0", ""):
        return None
    if choice.lower() != "auto":
        p = Path(choice).expanduser()
        if not p.is_file():
            log(f"Draft model {choice}: no such file; running without")
            return None
        ok, why = vocab_compatible(main, str(p))
        if not ok:
            log(f"Draft model {p.name} doesn't match {Path(main).name} ({why}); running without")
            return None
        return str(p.resolve())
    main_mb = os.path.getsize(main) / 2**20
    cands = [Path(e["path"]) for e in local_models()
             if e["size_mb"] <= main_mb * DRAFT_MAX_SHARE and Path(e["path"]).resolve() != Path(main).resolve()]
    for p in sorted(cands, key=lambda c: -c.stat().st_size):  # the largest that is small enough
        if vocab_compatible(main, str(p))[0]:
            log(f"Draft model: {p.name} (found on this PC)")
            return str(p.resolve())
    arch = _gguf_arch(main)
    entry = next((e for e in DRAFT_CATALOG if any(arch == a or (a != "qwen3" and arch.startswith(a))
                                                  or (a == "qwen3" and arch in ("qwen3", "qwen3moe"))
                                                  for a in e[3])), None)
    if entry is not None and main_mb * DRAFT_MAX_SHARE < DRAFT_MIN_MB:
        # 0.6B drafting for 1.7B: the draft costs nearly as much as it saves
        log(f"No draft model: {Path(main).name} is small ({main_mb / 1024:.1f} GB); a draft pays off from "
            f"about {DRAFT_MIN_MB / DRAFT_MAX_SHARE / 1024:.0f} GB on")
        return None
    if entry is None:
        log(f"No draft model known for architecture {arch or '?'}; give one with --draft-model PATH")
        return None
    dest = Path(main).parent if os.access(Path(main).parent, os.W_OK) else CONFIG_DIR / "models"
    try:
        p = fetch_model(f"{entry[1]}:{entry[2]}", dest, quiet=True)
    except ModelError as e:
        log(f"Draft model {entry[0]}: {e}; running without")
        return None
    ok, why = vocab_compatible(main, str(p))
    if not ok:
        log(f"Draft model {p.name} doesn't match {Path(main).name} ({why}); running without")
        return None
    log(f"Draft model: {p.name} (downloaded)")
    return str(p)


def plan_draft(args, path: str, devices: list[Device]) -> tuple[list[str], dict, dict]:
    """Where the draft runs: the local GPU with the most room (it is small,
    and every pass needs it), else the CPU. Returns its llama-server
    options, the memory to keep free for it, and info."""
    m = gguf_info(path, args.ctx or CTX_STEPS[0])
    need = m.size_mb + m.kv_layer_mb * m.n_layer + 300
    gpus = [d for d in usable_gpus(devices) if d.free_mb * GPU_SHARE - (getattr(args, "reserve_mb", None) or {}).get(d.name, 0) >= need]
    dev = max(gpus, key=lambda d: d.free_mb) if gpus else None
    opts = ["--spec-type", "draft-simple", "-md", path, "--spec-draft-n-max", str(args.draft_max)]
    opts += ["-devd", dev.name, "-ngld", "all"] if dev else ["-devd", "none", "-ngld", "0"]
    reserve = {dev.name: need} if dev else {}
    if dev is None or dev.type == "igpu":
        reserve["__host__"] = need
    info = {"model": Path(path).stem, "device": f"{dev.name} {dev.description}" if dev else "CPU",
            "size_gb": round(m.size_mb / 1024, 2), "n_max": args.draft_max}
    return opts, reserve, info


# ── Models ───────────────────────────────────────────────────────────────────
#
# myrmid models   GGUF files on this PC plus a small catalog, each
#                         rated: fits here / needs workers / too big, and
#                         whether this build knows its architecture.
# myrmid download fetches a catalog model (or repo[:quant]) from
#                         Hugging Face, resumable, checked by SHA-256.
#
# The catalog names repositories only; file names, sizes and architectures
# are looked up at run time, so it doesn't go stale with renamed files.

CATALOG = [
    # key, Hugging Face repo, quantization, description
    ("qwen3-1.7b", "bartowski/Qwen_Qwen3-1.7B-GGUF", "Q4_K_M", "sehr klein: Router, schwache Rechner"),
    ("qwen3-4b", "bartowski/Qwen_Qwen3-4B-GGUF", "Q4_K_M", "klein: Alltag, Router"),
    ("qwen3.5-9b", "unsloth/Qwen3.5-9B-GGUF", "Q4_K_M", "mittel"),
    ("qwen3-14b", "bartowski/Qwen_Qwen3-14B-GGUF", "Q4_K_M", "mittel bis groß"),
    ("qwen3.8-27b", "unsloth/Qwen3.8-27B-GGUF", "Q4_K_M", "groß, dicht: lohnt den Verbund"),
    ("qwen3-32b", "bartowski/Qwen_Qwen3-32B-GGUF", "Q4_K_M", "groß, dicht: lohnt den Verbund"),
    ("muse-glimmer-1.5-30b", "unsloth/Muse-Glimmer-1.5-30B-GGUF", "UD-Q4_K_XL",
     "Meta, dicht 30B, Vision, Agenten/Coding, ≈ 16 GB (aus Metas INT4-QAT): eine 24/32-GB-Karte"),
    ("muse-glimmer-1.5-30b-q8", "unsloth/Muse-Glimmer-1.5-30B-GGUF", "Q8_0",
     "wie oben in Q8, ≈ 30 GB: zwei Karten (z. B. 32 + 16 GB); kaum besser als Q4, halb so schnell"),
    ("nemochonk-nano-95b", "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "UD-Q4_K_XL",
     "Mistral 5 Nano (Mistral/NVIDIA), MoE 95B/7B aktiv, Vision, ≈ 53 GB: 48 GB GPU + Experten im RAM"),
    ("nemochonk-nano-95b-iq2", "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "UD-IQ2_XXS",
     "wie oben in 2 Bit, ≈ 27 GB: passt auf eine 32-GB-Karte, spürbar ungenauer"),
    ("qwen3.6-35b-a3b", "unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q4_K_M", "MoE: schnell bei viel RAM im Master"),
    ("qwen3-vl-4b", "Qwen/Qwen3-VL-4B-Instruct-GGUF", "Q4_K_M", "Vision: liest Bilder, Fotos, Scans (OCR); 6-GB-GPU"),
    ("qwen3-vl-8b", "Qwen/Qwen3-VL-8B-Instruct-GGUF", "Q4_K_M", "Vision: Bilder, Dokumente, OCR; ab 8 GB VRAM"),
    ("qwen3.8-flash-next", "unsloth/Qwen3.8-Flash-Next-GGUF", "UD-IQ3_XXS",
     "MoE 125B (6B aktiv), ≈ 82 GB: ein Host mit GPU und ≥ 96 GB RAM, danach Autotune"),
]
MODEL_DIRS = ["~/models", "~/Models", "~/Downloads", "/srv/models", "/opt/models", "~/.cache/llama.cpp",
              "~/.cache/huggingface/hub", "~/.lmstudio/models", "~/.cache/lm-studio/models"]
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
HF_BASE = env("HF_BASE", "https://huggingface.co").rstrip("/")  # or a mirror


def supported_archs() -> Optional[set]:
    """Architectures this build's llama.cpp knows (written by build.sh)."""
    for p in (BIN_DIR / "supported-archs.txt", BIN_DIR.parent / "build" / "bin" / "supported-archs.txt"):
        if p.exists():
            return {x.strip() for x in p.read_text().splitlines() if x.strip()}
    return None


def _gguf_arch(path: str) -> str:
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            _v, _n, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(min(n_kv, 8)):
                (kl,) = struct.unpack("<Q", f.read(8))
                key = f.read(kl).decode("utf-8", "replace")
                (t,) = struct.unpack("<I", f.read(4))
                if t != 8:
                    return ""
                (vl,) = struct.unpack("<Q", f.read(8))
                val = f.read(vl).decode("utf-8", "replace")
                if key == "general.architecture":
                    return val
    except (OSError, struct.error):
        pass
    return ""


def local_models() -> list[dict]:
    seen, out = set(), []
    for d in MODEL_DIRS:
        root = Path(os.path.expanduser(d))
        try:
            if not root.is_dir():
                continue
        except OSError:  # e.g. a service without a home: ~ is /, and /.cache belongs to root
            continue
        for dirpath, dirnames, files in os.walk(root, followlinks=True):
            if dirpath.count(os.sep) - str(root).count(os.sep) > 6:
                dirnames[:] = []
                continue
            for fn in files:
                if not fn.lower().endswith(".gguf") or "mmproj" in fn.lower():
                    continue
                m = SPLIT_RE.search(fn)
                if m and m.group(1) != "00001":
                    continue
                p = Path(dirpath) / fn
                try:
                    real = p.resolve()
                    size = real.stat().st_size
                except OSError:
                    continue
                if size < 50 * 2**20 or real in seen:
                    continue
                seen.add(real)
                if m:  # all parts together
                    size = sum(q.stat().st_size for q in real.parent.glob(SPLIT_RE.sub("-*-of-" + m.group(2) + ".gguf", real.name)))
                out.append({"source": "local", "name": p.stem, "path": str(real), "size_mb": size // 2**20,
                            "arch": _gguf_arch(str(real)), "vision": bool(find_mmproj(str(p)))})
    return sorted(out, key=lambda x: x["size_mb"])


def hf_resolve(repo: str, quant: str) -> dict:
    """The files of one quantization in a Hugging Face repo, with sizes,
    SHA-256 and the GGUF architecture."""
    import urllib.request

    headers = {"User-Agent": "myrmid"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    req = urllib.request.Request(f"{HF_BASE}/api/models/{repo}?blobs=true", headers=headers)
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read())
    q = quant.lower()
    files, projs = [], []
    for sib in data.get("siblings", []):
        fn = sib.get("rfilename", "")
        low = fn.lower()
        if low.endswith(".gguf") and "mmproj" in low:  # the vision part of a vision model
            lfs = sib.get("lfs") or {}
            projs.append({"file": fn, "size": sib.get("size") or lfs.get("size") or 0, "sha256": lfs.get("sha256")})
            continue
        if not low.endswith(".gguf"):
            continue
        base = low.rsplit("/", 1)[-1]
        if base.startswith("mtp-") or "/mtp/" in f"/{low}":  # the MTP head for speculative decoding, no model
            continue
        if not (base.endswith(f"-{q}.gguf") or base.endswith(f".{q}.gguf") or f"-{q}-0000" in base
                or f"/{q}/" in f"/{low}" or base == f"{q}.gguf"):
            continue
        lfs = sib.get("lfs") or {}
        files.append({"file": fn, "size": sib.get("size") or lfs.get("size") or 0, "sha256": lfs.get("sha256")})
    if not files:
        raise ValueError(f"no {quant} GGUF in {repo}")
    # One model: a single file, or the parts of one split file.
    files.sort(key=lambda f: f["file"])
    first = files[0]
    m = SPLIT_RE.search(first["file"])
    if m:
        stem = SPLIT_RE.sub("", first["file"])
        files = [f for f in files if SPLIT_RE.sub("", f["file"]) == stem]
    else:
        files = [first]
    arch = (data.get("gguf") or {}).get("architecture", "")
    proj = pick_mmproj(projs)
    return {"repo": repo, "quant": quant, "files": files,
            "size_mb": (sum(f["size"] for f in files) + (proj["size"] if proj else 0)) // 2**20,
            "arch": arch, "name": Path(first["file"]).stem.split("-00001-of-")[0], "mmproj": proj}


def pick_mmproj(projs: list[dict]) -> Optional[dict]:
    """The vision part to use when a repo has several: F16 (the usual and
    the safest: a quantized one costs image quality), then BF16, Q8_0, any."""
    def rank(p: dict) -> tuple:
        low = p["file"].lower()
        order = next((i for i, k in enumerate(("f16", "bf16", "q8_0", "f32")) if re.search(rf"[-_.]{k}\.gguf$", low)
                      and not (k == "f16" and "bf16" in low)), 9)
        return order, p["size"]
    return sorted(projs, key=rank)[0] if projs else None


def mmproj_sidecar(model: Path) -> Path:
    """The file noting which vision part belongs to a model (written at download)."""
    base = re.sub(r"-\d{5}-of-\d{5}$", "", model.stem)
    return model.with_name(base + ".mmproj")


def find_mmproj(model: str) -> Optional[Path]:
    """The vision part (mmproj) of a model: the one noted at download, else
    the only mmproj file in its folder whose name matches the model's."""
    path = Path(model).expanduser()
    try:
        side = mmproj_sidecar(path)
        if side.is_file():
            name = side.read_text().strip()  # empty: looked up, the repo has none
            p = path.with_name(name) if name else None
            return p if p and p.is_file() else None
        base = re.sub(r"-\d{5}-of-\d{5}$", "", path.stem).lower()
        base = re.sub(r"[-_.](ud-)?(i?q\d[\w]*|f16|bf16|f32)$", "", base)
        norm = lambda x: re.sub(r"[^a-z0-9]", "", x)  # noqa: E731
        cands = [p for p in path.parent.glob("*.gguf") if "mmproj" in p.name.lower()
                 and norm(base) and (norm(base) in norm(p.stem.lower()) or
                                     norm(p.stem.lower().replace("mmproj", "")).startswith(norm(base)[:12]))]
        return cands[0] if len(cands) == 1 else None
    except OSError:
        return None


def memory_budget(use_workers: bool) -> tuple[int, int]:
    """MB a model may use on this PC, and on the workers found on the LAN."""
    devices = probe(bench=False)
    host = host_available_mb() * HOST_SHARE - HOST_RESERVE_MB
    local = max(0.0, host)
    for d in usable_gpus(devices):
        if d.type == "gpu":
            local += max(0.0, d.free_mb * GPU_SHARE - GPU_RESERVE_MB)
    remote = 0.0
    if use_workers:
        me = machine_id()
        for p in scan(3.0):
            if p.kind == "worker" and p.txt.get("id", "").split("-ram")[0] != me and p.ram_mb:
                share = GPU_SHARE if p.is_gpu else PC_RAM_SHARE if p.txt.get("kind") == "cpu" else PHONE_SHARE
                remote += p.ram_mb * share
    return int(local), int(remote)


def _rate(size_mb: int, local: int, remote: int) -> str:
    need = size_mb * 1.1 + 600  # + KV cache for ~8k tokens and buffers
    if need <= local:
        return "here"
    if need <= local + remote:
        return "workers"
    return "too_big"


def list_models(use_workers: bool = True, small_only: bool = False) -> dict:
    local, remote = memory_budget(use_workers)
    archs = supported_archs()
    entries = []
    for m in local_models():
        entries.append(m)
    for key, repo, quant, desc in CATALOG:
        e = {"source": "catalog", "key": key, "repo": repo, "quant": quant, "desc": desc}
        try:
            r = hf_resolve(repo, quant)
            e.update(name=r["name"], size_mb=r["size_mb"], arch=r["arch"])
        except Exception as ex:  # noqa: BLE001 - offline, renamed repo: show it, don't fail
            e.update(name=key, size_mb=0, arch="", error=str(ex)[:120])
        entries.append(e)
    for e in entries:
        e["fit"] = _rate(e["size_mb"], local, remote) if e.get("size_mb") else "unknown"
        e["arch_ok"] = None if not e.get("arch") or archs is None else e["arch"] in archs
        if e["source"] == "catalog" and any(x["source"] == "local" and x["name"].lower() == e["name"].lower()
                                              for x in entries):
            e["have"] = True
    if small_only:
        entries = [e for e in entries if 0 < e.get("size_mb", 0) <= 5 * 1024]
    usable = [e for e in entries if e.get("size_mb") and e["arch_ok"] is not False and not e.get("error")]
    here = [e for e in usable if e["fit"] == "here"]
    if small_only:
        rec = min(here or usable, key=lambda e: e["size_mb"], default=None)
    else:
        rec = max(here, key=lambda e: e["size_mb"], default=None) or min(usable, key=lambda e: e["size_mb"], default=None)
    return {"local_mb": local, "workers_mb": remote, "models": entries,
            "recommended": entries.index(rec) if rec else None}


def cmd_models(args) -> None:
    res = list_models(not args.no_workers, args.small)
    if args.json:
        print(json.dumps(res))
        return
    fit = {"here": "passt auf diesen PC", "workers": "nur mit Workern", "too_big": "zu groß",
           "unknown": "unbekannt"}
    print(f"Platz für Modelle: {res['local_mb']/1024:.1f} GB auf diesem PC"
          + (f", {res['workers_mb']/1024:.1f} GB auf Workern im Netz" if res['workers_mb'] else "") + "\n")
    for i, e in enumerate(res["models"], 1):
        size = f"{e['size_mb']/1024:5.1f} GB" if e.get("size_mb") else "    –   "
        state = e.get("error") and "nicht abrufbar" or fit[e["fit"]]
        if e.get("arch_ok") is False:
            state = f"Architektur {e['arch']} braucht neuere llama.cpp"
        where = e.get("path") or f"{e['repo']} ({e['quant']})"
        mark = " *" if res["recommended"] == i - 1 else ""
        print(f"{i:>2}. {e['name']:<34} {size}  {state:<26} {where}{mark}")
    if res["recommended"] is not None:
        print("\n* Empfehlung. Herunterladen mit: myrmid download <Name aus der Liste oder Nummer>")


class ModelError(Exception):
    pass


def resolve_spec(target: str) -> tuple[str, str]:
    """(repo, quant) for a catalog name, a number from `models`, or user/repo[:QUANT]."""
    for key, repo, quant, _d in CATALOG:
        if target.lower() in (key, repo.lower()):
            return repo, quant
    repo, _, quant = target.partition(":")
    if "/" not in repo:
        raise ModelError(f"Unknown model {target}: a catalog name (myrmid models), or user/repo[:QUANT]")
    return repo, quant or "Q4_K_M"


def fetch_model(target: str, out_dir: Path, force: bool = False, quiet: bool = False,
                on_resolved=None, max_mb: Optional[int] = None) -> Path:
    """Downloads a model (resumable, checked against its SHA-256) and returns
    the path of its first file. on_resolved(info) is called once the files
    are known; max_mb refuses models that won't fit before downloading."""
    spec = resolve_spec(target)
    try:
        r = hf_resolve(*spec)
    except Exception as e:  # noqa: BLE001
        raise ModelError(f"Could not look up {spec[0]} ({spec[1]}) on Hugging Face: {e}") from e
    archs = supported_archs()
    if r["arch"] and archs is not None and r["arch"] not in archs and not force:
        raise ModelError(f"{r['name']} uses architecture {r['arch']}, which this llama.cpp build doesn't know. "
                         "Pick another model, or --force.")
    if max_mb is not None and r["size_mb"] * 1.1 + 600 > max_mb:
        raise ModelError(f"{r['name']} needs about {(r['size_mb'] * 1.1 + 600) / 1024:.1f} GB, "
                         f"this PC has {max_mb / 1024:.1f} GB for models")
    out_dir.mkdir(parents=True, exist_ok=True)
    if on_resolved:
        on_resolved({**r, "dir": str(out_dir)})
    paths = []
    for f in r["files"]:
        dest = out_dir / Path(f["file"]).name
        paths.append(dest)
        with _download_lock(dest):
            _fetch_file(r, f, dest, quiet)
    _fetch_mmproj(r, paths[0], out_dir, quiet)
    return paths[0]


def fetch_mmproj_later(target: str, model: Path, out_dir: Path, on_resolved=None) -> None:
    """For a model downloaded before its repo had a vision part (or before
    MyrmidLM fetched one): looks it up once and fetches it. Notes "none" when
    the repo has none, so it asks only once."""
    side = mmproj_sidecar(model)
    if side.exists() or Path(target).expanduser().is_file():
        return
    try:
        r = hf_resolve(*resolve_spec(target))
    except Exception as e:  # noqa: BLE001 - offline: try again next time
        log(f"Vision part: could not look up {target} ({e})")
        return
    if r.get("mmproj"):
        if on_resolved:
            on_resolved({**r, "files": [], "dir": str(out_dir)})
        try:
            _fetch_mmproj(r, model, out_dir, True)
        except Exception as e:  # noqa: BLE001 - the text model runs anyway
            log(f"Vision part: download failed ({e}); the model runs without it")
    else:
        try:
            side.write_text("")
        except OSError:
            pass


def _fetch_mmproj(r: dict, model: Path, out_dir: Path, quiet: bool) -> None:
    proj = r.get("mmproj")
    if proj:  # a vision model: its image part, noted next to the model
        name = Path(proj["file"]).name
        if name.lower() in ("mmproj-f16.gguf", "mmproj-bf16.gguf", "mmproj-q8_0.gguf", "mmproj.gguf"):
            name = f"{r['name']}-{name}"  # generic names of different repos would overwrite each other
        dest = out_dir / name
        with _download_lock(dest):
            _fetch_file(r, proj, dest, quiet)
        try:
            mmproj_sidecar(model).write_text(dest.name)
        except OSError as e:
            log(f"Could not note the vision part ({e})")


def _download_lock(dest: Path):
    """One download per file at a time: two GPU slots of a host loading the
    same model wrote into the same .part file and broke it (checksum
    mismatch). The second one waits, then finds the file there."""
    import contextlib
    import fcntl

    @contextlib.contextmanager
    def held():
        lock = dest.with_name(dest.name + ".lock")
        with open(lock, "a") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log(f"{dest.name}: another download of this file is running, waiting for it")
                fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
        # the small .lock file stays: deleting it could let a third download
        # lock a new file while the second still runs
    return held()


def _fetch_file(r: dict, f: dict, dest: Path, quiet: bool) -> None:
    if dest.exists() and (not f["size"] or dest.stat().st_size == f["size"]):
        log(f"{dest.name} is already there")
        return
    url = f"{HF_BASE}/{r['repo']}/resolve/main/{f['file']}"
    part = dest.with_suffix(dest.suffix + ".part")
    log(f"Downloading {dest.name} ({f['size']/2**30:.1f} GB) to {dest.parent}")
    if shutil.which("curl"):
        cmd = ["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(part), url]
        if quiet:
            cmd.insert(1, "-sS")
        if os.environ.get("HF_TOKEN"):
            cmd[1:1] = ["-H", f"Authorization: Bearer {os.environ['HF_TOKEN']}"]
        if subprocess.run(cmd).returncode != 0:
            raise ModelError(f"Download failed; run the same command again to resume ({part})")
    else:
        _download_urllib(url, part)
    if f.get("sha256"):
        log("Checking SHA-256...")
        h = hashlib.sha256()
        with open(part, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != f["sha256"]:
            part.unlink(missing_ok=True)
            raise ModelError(f"{dest.name}: Prüfsumme falsch (Download beschädigt), Datei gelöscht. "
                             "Noch einmal „Laden“ drücken.")
    part.rename(dest)
    dest.chmod(0o644)


def cmd_download(args) -> None:
    target = args.model
    if target.isdigit():
        e = list_models(False)["models"][int(target) - 1]
        if e["source"] == "local":
            print(e["path"])
            return
        target = f"{e['repo']}:{e['quant']}"
    try:
        print(fetch_model(target, Path(args.dir).expanduser(), args.force))
    except ModelError as e:
        die(str(e))


def _download_urllib(url: str, part: Path) -> None:
    import urllib.request

    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "myrmid", **({"Range": f"bytes={have}-"} if have else {})}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r, \
            open(part, "ab" if have and r.status == 206 else "wb") as out:
        shutil.copyfileobj(r, out, 8 << 20)


def main() -> None:
    ap = argparse.ArgumentParser(prog="myrmid", description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version=f"MyrmidLM {own_version()} ({RPC_VERSION})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("detect", help="list devices, free memory and bandwidth").set_defaults(fn=cmd_detect)

    w = sub.add_parser("worker", help="lend this PC's GPU(s) to phone/PC masters")
    w.add_argument("--host", default="0.0.0.0", help="address to listen on (default all)")
    w.add_argument("--port", type=int, default=DEFAULT_RPC_PORT)
    w.add_argument("--devices", help="e.g. CUDA0,CUDA1 or Vulkan0 (default: all GPUs)")
    w.add_argument("--threads", type=int, help="CPU threads (CPU worker only)")
    w.add_argument("--cache", action="store_true", help="cache model tensors on disk (faster reloads)")
    w.add_argument("--advertise-ip", help="address announced via mDNS/QR (e.g. the VPN address)")
    w.add_argument("--no-advertise", action="store_true")
    w.add_argument("--no-bench", action="store_true", help="skip the bandwidth test")
    w.add_argument("--ram", action="store_true",
                   help="also lend this PC's RAM, as a second worker on port+1")
    w.add_argument("--ram-port", type=int, help="port of the RAM worker (default: port+1)")
    w.add_argument("--ram-reserve", type=float, default=4.0,
                   help="GB of RAM kept free for this PC (default 4)")
    w.add_argument("--ram-limit", type=float, help="lend at most this many GB of RAM")
    w.add_argument("--status-port", type=int, default=STATUS_PORT,
                   help=f"read-only status for the master's dashboard (default {STATUS_PORT})")
    w.add_argument("--no-status", action="store_true")
    w.add_argument("--key", help="cluster key (the master's API key): lets the master switch this PC to host. "
                                 "Without it the first master that sees this PC gives it its key")
    w.add_argument("--key-file", help="file with the cluster key")
    w.add_argument("--pair-from", metavar="IP[,IP]",
                   help="without a key: only this master may take the PC into its cluster "
                        "(otherwise any master, in the first hour after the start)")
    w.set_defaults(fn=cmd_worker)

    h = sub.add_parser("host", help="load whole models for a master's router (the master picks the model)")
    h.add_argument("--key", help="cluster key: the master's API key (better: --key-file). "
                                 "Without it the first master that sees this PC gives it its key")
    h.add_argument("--key-file", help="file with the cluster key")
    h.add_argument("--pair-from", metavar="IP[,IP]",
                   help="without a key: only this master may take the PC into its cluster")
    h.add_argument("--host", default="0.0.0.0", help="address to listen on (default all)")
    h.add_argument("--port", type=int, default=HOST_CTL_PORT, help=f"control API (default {HOST_CTL_PORT})")
    h.add_argument("--api-port", type=int, default=HOST_API_PORT,
                   help=f"the models' API for the master (default {HOST_API_PORT}; the llama-servers "
                        f"themselves listen on 127.0.0.1:{HOST_INTERNAL_PORT} and up)")
    h.add_argument("--models-dir", default="/srv/models" if os.access("/srv/models", os.W_OK) else "~/models",
                   help="where downloaded models go")
    h.add_argument("--advertise-ip")
    h.add_argument("--no-advertise", action="store_true")
    h.add_argument("extra", nargs=argparse.REMAINDER, help="-- further llama-server options")
    h.set_defaults(fn=cmd_host)

    c = sub.add_parser("calibration", help="show (or --reset) what the planner learned from measurements")
    c.add_argument("--reset", action="store_true", help="forget all measurements")
    c.set_defaults(fn=cmd_calibration)

    k = sub.add_parser("key", help="print the master's API key (the cluster key for hosts)")
    k.set_defaults(fn=cmd_key)

    s = sub.add_parser("serve", help="run a model here and serve an OpenAI-compatible API")
    s.add_argument("-m", "--model", required=True)
    s.add_argument("--workers", default="auto",
                   help="auto (workers only where they pay off), all (every worker with room), off, or host:port,...")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=DEFAULT_API_PORT)
    s.add_argument("--ctx", type=int, default=None,
                   help="context length (default 8192, shrunk automatically down to 2048 if it doesn't fit)")
    s.add_argument("--api-key", help="default: generated once, kept in ~/.config/myrmid")
    s.add_argument("--mtp", type=int, default=0,
                   help="MTP draft depth (models with MTP layers; find the best with tune-mtp)")
    s.add_argument("--ram-limit", type=float,
                   help="GB of this PC's RAM the model may use (layers that don't fit go to workers)")
    s.add_argument("--fast-model", help="router: small model for simple requests (runs on one device here)")
    s.add_argument("--fast-url", help="router: use an existing OpenAI-compatible server as the fast model")
    s.add_argument("--fast-key", help="API key for --fast-url")
    s.add_argument("--fast-device", help="device for --fast-model, e.g. CUDA0 or CPU (default: best fit)")
    s.add_argument("--fast-ctx", type=int, default=8192, help="context of the fast model (default 8192)")
    s.add_argument("--kv-cache", dest="kv", choices=list(KV_BYTES), default="f16",
                   help="KV cache type of the big and the fast model: q8_0 halves its memory at almost no "
                        "quality cost (default f16; the dashboard's choice wins)")
    s.add_argument("--router", choices=["auto", "on", "off"], default="auto",
                   help="route requests between the models (auto: last setting from the dashboard, else on)")
    s.add_argument("--router-mode", choices=["heuristic", "model", "examples"],
                   help="heuristic: rules on the request; model: the fast model judges (default: last setting)")
    s.add_argument("--model-name", default="myrmid", help="model name clients see with the router")
    s.add_argument("--moe-cache", default="auto",
                   help="MoE models whose experts don't all fit on the GPU: auto (GPU memory left over caches "
                        "the most used experts), MIB (at most this much), or off (fixed split, --n-cpu-moe)")
    s.add_argument("--moe-cpu-share", type=float,
                   help=f"share of expert-cache misses the CPU computes (default: from tune-moe, else {MOE_CPU_SHARE})")
    s.add_argument("--draft-model", default="off",
                   help="small model of the same family for speculative decoding: PATH, auto (find or "
                        "download one), or off (default)")
    s.add_argument("--draft-max", type=int, default=DRAFT_N_MAX,
                   help=f"tokens the draft writes ahead (default {DRAFT_N_MAX})")
    s.add_argument("--assign", action="append", metavar="HOST=MODEL[,role=..][,name=..][,ctx=N]",
                   help="have a host load a whole model (repeatable): HOST is its name or IP, MODEL a catalog "
                        "name, user/repo[:QUANT] or a file on the host; role big (default), fast, or extra "
                        "(only by name); name is what clients ask for")
    s.add_argument("--hosts", help="hosts mDNS doesn't find: IP[:PORT],... (default port 50070)")
    s.add_argument("--auto-pair", choices=("on", "off"), default="on",
                   help="give new workers and hosts (installed without the key) this master's key, so it can "
                        "switch and update them (default on)")
    s.add_argument("--host-sleep", type=int, default=0, metavar="MIN",
                   help="hosts sleep after MIN minutes without requests and are woken by Wake-on-LAN "
                        "when a request needs them (default 0: never; per host in the dashboard)")
    s.add_argument("--rebalance", choices=["auto", "on", "off"], default="auto",
                   help="re-plan when workers come or go, and wait for workers if the model doesn't fit "
                        "(auto: last setting from the dashboard, else on; off: plan once, exit 2 if it doesn't fit)")
    s.add_argument("--dashboard-port", type=int, default=DASHBOARD_PORT,
                   help=f"web dashboard (default {DASHBOARD_PORT}; same API key as the server)")
    s.add_argument("--no-dashboard", action="store_true")
    s.add_argument("--advertise-ip")
    s.add_argument("--no-advertise", action="store_true")
    s.add_argument("--scan-timeout", type=float, default=4.0)
    s.add_argument("extra", nargs=argparse.REMAINDER, help="-- further llama-server options")
    s.set_defaults(fn=cmd_serve)

    b = sub.add_parser("bench", help="measure tokens/s and network traffic per token (run on the master)")
    b.add_argument("--url", default=f"http://127.0.0.1:{DEFAULT_API_PORT}")
    b.add_argument("--api-key", help="default: the key myrmid serve created")
    b.add_argument("--tokens", type=int, default=64)
    b.add_argument("--temp", type=float, default=0.7, help="the temperature you actually use (default 0.7)")
    b.add_argument("--context", type=int, default=0, help="fill the prompt with ~N tokens first")
    b.add_argument("--runs", type=int, default=1)
    b.add_argument("--route", choices=["big", "fast", "auto"], default="big",
                   help="with the router: which model to measure (default big)")
    b.add_argument("--iface", help="count only these interfaces, e.g. eth0 (default: all but lo)")
    b.set_defaults(fn=cmd_bench)

    tu = sub.add_parser("tune", help="autotune: measure batch size, threads and MoE settings for a model here "
                                     "(stop the service first); serve uses the result")
    tu.add_argument("-m", "--model", required=True)
    tu.add_argument("--ctx", type=int, default=None)
    tu.add_argument("--kv-cache", dest="kv", choices=list(KV_BYTES), default="f16")
    tu.add_argument("--ram-limit", type=float)
    tu.add_argument("--port", type=int, default=18080)
    tu.add_argument("--scan-timeout", type=float, default=1.0)
    tu.set_defaults(fn=cmd_tune, api_key="", extra=[], mtp=0)

    tm = sub.add_parser("tune-moe", help="measure the best MoE expert cache and CPU share here (stop the server first)")
    tm.add_argument("-m", "--model", required=True)
    tm.add_argument("--ctx", type=int, default=8192)
    tm.add_argument("--ram-limit", type=float)
    tm.add_argument("--max-mib", type=int, help="largest cache to try (default: what fits)")
    tm.add_argument("--port", type=int, default=18080)
    tm.add_argument("--scan-timeout", type=float, default=1.0)
    tm.set_defaults(fn=cmd_tune_moe, api_key="", extra=[], mtp=0)

    t = sub.add_parser("tune-mtp", help="find the best MTP depth at your temperature (stop the server first)")
    t.add_argument("-m", "--model", required=True)
    t.add_argument("--depths", default="0,1,2,3")
    t.add_argument("--temp", type=float, default=0.7, help="the temperature you actually use (default 0.7)")
    t.add_argument("--context", type=int, default=0, help="fill the prompt with ~N tokens first")
    t.add_argument("--tokens", type=int, default=128)
    t.add_argument("--runs", type=int, default=2)
    t.add_argument("--workers", default="auto")
    t.add_argument("--ctx", type=int, default=8192)
    t.add_argument("--ram-limit", type=float)
    t.add_argument("--port", type=int, default=18080)
    t.add_argument("--load-timeout", type=float, default=900)
    t.add_argument("--scan-timeout", type=float, default=4.0)
    t.set_defaults(fn=cmd_tune_mtp, api_key="", extra=[], mtp=0)

    mo = sub.add_parser("models", help="models on this PC and to download, rated by fit")
    mo.add_argument("--json", action="store_true")
    mo.add_argument("--small", action="store_true", help="only models up to 5 GB (e.g. for the router)")
    mo.add_argument("--no-workers", action="store_true", help="rate by this PC alone")
    mo.set_defaults(fn=cmd_models)

    dl = sub.add_parser("download", help="download a model (catalog name, number from 'models', or user/repo[:QUANT])")
    dl.add_argument("model")
    dl.add_argument("--dir", default="/srv/models" if os.access("/srv/models", os.W_OK) else "~/models")
    dl.add_argument("--force", action="store_true", help="download even if the architecture looks unsupported")
    dl.set_defaults(fn=cmd_download)

    sc = sub.add_parser("scan", help="list workers and servers on the LAN")
    sc.add_argument("--timeout", type=float, default=4.0)
    sc.add_argument("--json", action="store_true")
    sc.set_defaults(fn=cmd_scan)

    for key, label, url, example in (("strata", "Strata", "github.com/Niko1221/Strata", "IQ3_S"),
                                      ("maya", "Project Maya", "github.com/mw00/project-maya", "glm-maya-s"),
                                      ("polystrata", "PolyStrata", "github.com/simplexai-labs/PolyStrata",
                                       "qwen36:UD-Q4_K_M"),
                                      ("ninfer", "ninfer", "github.com/ashalliants/ninfer-3090", "qwen38-27b"),
                                      ("vllm", "vLLM", "pypi.org/project/vllm", "qwen38-27b-int4 or owner/name")):
        st = sub.add_parser(key, help=f"{label} as a host's engine: install or setup (once, sudo), status",
                            description=f"install: clone {label} ({url}) into the user's home, run its setup.sh as "
                                        "that user (choose the model there), then do what setup does. "
                                        f"setup: take an installed {label} into MyrmidLM: writes myrmid-{key}.service "
                                        "for the user who installed it, the request helper and log rotation. The "
                                        "master's dashboard then switches the host's engine.")
        st.add_argument("what", nargs="?", default="status", choices=("status", "install", "setup", "apply-request"))
        st.add_argument("--no-setup", action="store_true", help="install: don't run setup.sh (already done)")
        st.add_argument("setup_args", nargs="*", help="install: passed on to setup.sh, after --")
        st.add_argument("--dir", help=f"{label}'s folder (default: /home/*/{key})")
        st.add_argument("--user", help=f"the user {label} runs as (default: the folder's owner)")
        st.add_argument("--keep-old", action="store_true", help=f"leave an existing {key}.service running and enabled")
        st.add_argument("--model", help=f"install: the model (e.g. {example}) without questions (--yes)")
        st.add_argument("--context", type=int, help="install with --model: context length")
        st.add_argument("--kv", choices=("int8", "q4_0", "k8v4", "fp16"), help="install with --model: KV cache (Strata)")
        st.set_defaults(fn=cmd_strata, engine_key=key)

    up = sub.add_parser("update", help="versions and updates (check, prepare, activate need sudo)",
                        description="status: this PC's release and the newest one. check: ask the repo. "
                                    "prepare [VERSION]: build it next to the running one. activate [VERSION]: "
                                    "switch to it (the master's dashboard does this for the whole cluster). "
                                    "rollback: back to the previous release. auto [on|off]: the daily timer's "
                                    "run, or switch automatic updates on or off.")
    up.add_argument("what", nargs="?", default="status",
                    choices=("status", "check", "prepare", "activate", "rollback", "auto", "apply-request",
                             "install-units"))
    up.add_argument("version", nargs="?", help="release (e.g. 1.2.0); for auto: on or off")
    up.add_argument("--json", action="store_true")
    up.set_defaults(fn=cmd_update)

    gp = sub.add_parser("gpu-power", help="power limits of the NVIDIA cards (set and apply need sudo)",
                        description="status: each card's limit, its range and what is saved. "
                                    "set GPU WATT: limit a card (its nvidia-smi number or PCI address; 0 = default) "
                                    "and keep it across reboots (myrmid-gpu-power.service). apply: set the saved "
                                    "limits again (the service does this at boot).")
    gp.add_argument("what", nargs="?", default="status", choices=("status", "set", "apply"))
    gp.add_argument("gpu", nargs="?")
    gp.add_argument("watts", nargs="?")
    gp.set_defaults(fn=cmd_gpu_power)

    sto = sub.add_parser("storage", help="the models of all engines on this PC, and the drive they are on (sudo)",
                         description="scan: list every engine's models (size, drive, in use). move --to MOUNT|system: "
                                     "move all model folders to <MOUNT>/myrmid-models (symlinks stay in their place) "
                                     "or back. fix-owner: the host service's models on another drive belong to it "
                                     "again (its ExecStartPre). auto: with Modellablage automatisch, move to a new drive.")
    sto.add_argument("what", choices=("scan", "move", "fix-owner", "auto"))
    sto.add_argument("--to")
    sto.set_defaults(fn=cmd_storage)

    args = ap.parse_args()
    if getattr(args, "extra", None) and args.extra[:1] == ["--"]:
        args.extra = args.extra[1:]
    args.fn(args)


if __name__ == "__main__":
    main()
