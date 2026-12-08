"""Cross-vendor GEMM on the GPU via wgpu (Vulkan on Windows/Linux, D3D12 fallback, Metal on macOS).

Refuses CPU / software adapters: results are never silently produced on the CPU.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

SOFTWARE_ADAPTER_HINTS = ("llvmpipe", "swiftshader", "microsoft basic render", "warp", "lavapipe", "softpipe")

_GEMM_WGSL = """
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> C: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> dims: vec4<u32>;

// 64x64 output tile per workgroup, 16x16 threads, each thread a 4x4 block held in vec4 registers.
var<workgroup> As: array<f32, 1024>;       // [k 0..15][row 0..63]  (transposed for broadcast reads)
var<workgroup> Bs: array<vec4<f32>, 256>;  // [k 0..15][col4 0..15]

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let n = dims.x;
  let n4 = n / 4u;
  let row0 = wg.y * 64u;
  let col0 = wg.x * 64u;
  let tx = lid.x;
  let ty = lid.y;
  let tid = ty * 16u + tx;
  var c0 = vec4<f32>(0.0);
  var c1 = vec4<f32>(0.0);
  var c2 = vec4<f32>(0.0);
  var c3 = vec4<f32>(0.0);
  for (var k0 = 0u; k0 < n; k0 += 16u) {
    for (var l = 0u; l < 4u; l++) {
      let e = tid + l * 256u;          // 0..1023
      let r = e / 16u;
      let kk = e % 16u;
      As[kk * 64u + r] = A[(row0 + r) * n + k0 + kk];
    }
    let bk = tid / 16u;
    let bc = tid % 16u;
    Bs[tid] = B[(k0 + bk) * n4 + col0 / 4u + bc];
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) {
      let b = Bs[k * 16u + tx];
      let base = k * 64u + ty * 4u;
      c0 = fma(vec4<f32>(As[base]), b, c0);
      c1 = fma(vec4<f32>(As[base + 1u]), b, c1);
      c2 = fma(vec4<f32>(As[base + 2u]), b, c2);
      c3 = fma(vec4<f32>(As[base + 3u]), b, c3);
    }
    workgroupBarrier();
  }
  let r = row0 + ty * 4u;
  let c = col0 / 4u + tx;
  C[r * n4 + c] = c0;
  C[(r + 1u) * n4 + c] = c1;
  C[(r + 2u) * n4 + c] = c2;
  C[(r + 3u) * n4 + c] = c3;
}
"""


class NoGpuError(RuntimeError):
    pass


@dataclass
class AdapterInfo:
    name: str
    vendor: str
    backend: str  # vulkan | d3d12 | metal
    adapter_type: str  # discrete | integrated | cpu | unknown
    driver: Optional[str]
    vendor_id: int
    device_id: int

    def as_dict(self) -> dict:
        return {"name": self.name, "vendor": self.vendor, "backend": self.backend,
                "adapterType": self.adapter_type, "driver": self.driver}


_VENDOR_IDS = {0x10DE: "nvidia", 0x1002: "amd", 0x1022: "amd", 0x8086: "intel", 0x106B: "apple"}
_BACKENDS = {"vulkan": "vulkan", "d3d12": "d3d12", "metal": "metal"}
_TYPES = {"discretegpu": "discrete", "integratedgpu": "integrated", "cpu": "cpu"}


def describe_adapter(adapter) -> AdapterInfo:
    info = adapter.info
    name = info.get("device") or info.get("description") or "unknown"
    vid = int(info.get("vendor_id") or 0)
    vendor = _VENDOR_IDS.get(vid)
    if vendor is None:
        low = name.lower()
        vendor = next((v for v in ("nvidia", "amd", "intel", "apple") if v in low or (v == "amd" and "radeon" in low)), "unknown")
    driver = info.get("description") or None
    return AdapterInfo(
        name=name,
        vendor=vendor,
        backend=_BACKENDS.get(str(info.get("backend_type", "")).lower(), "unknown"),
        adapter_type=_TYPES.get(str(info.get("adapter_type", "")).lower(), "unknown"),
        driver=driver,
        vendor_id=vid,
        device_id=int(info.get("device_id") or 0),
    )


def list_adapters() -> List[AdapterInfo]:
    import wgpu
    return [describe_adapter(a) for a in wgpu.gpu.enumerate_adapters_sync()]


def is_software(a: AdapterInfo) -> bool:
    return a.adapter_type == "cpu" or any(h in a.name.lower() for h in SOFTWARE_ADAPTER_HINTS)


def adapter_index_from_env() -> Optional[int]:
    """`gpu-worker --adapter N` / GPUFY_ADAPTER=N: index into `gpu-worker doctor`'s adapter list."""
    raw = os.environ.get("GPUFY_ADAPTER", "").strip()
    if not raw:
        return None
    if not raw.isdigit():
        raise NoGpuError(f"GPUFY_ADAPTER must be an adapter index from `gpu-worker doctor`, got {raw!r}")
    return int(raw)


def select_adapter(index: Optional[int] = None, prefer_backend: Optional[str] = None):
    """Returns (adapter, AdapterInfo, reason). The same choice is used for detection and execution, so the
    reported hardware is always the adapter that actually runs the kernel. CPU/software adapters are refused."""
    import wgpu

    adapters = list(wgpu.gpu.enumerate_adapters_sync())
    described = [(a, describe_adapter(a)) for a in adapters]
    if index is None:
        index = adapter_index_from_env()
    if index is not None:
        if not 0 <= index < len(described):
            raise NoGpuError(f"adapter index {index} does not exist ({len(described)} adapters; see `gpu-worker doctor`)")
        a, d = described[index]
        if is_software(d) or d.backend == "unknown":
            raise NoGpuError(f"adapter {index} ({d.name}, {d.backend}) is a CPU/software adapter and is refused")
        return a, d, f"explicitly selected adapter #{index}"
    candidates = [(a, d) for a, d in described if not is_software(d) and d.backend != "unknown"]
    if prefer_backend:
        candidates = [(a, d) for a, d in candidates if d.backend == prefer_backend]
    if not candidates:
        raise NoGpuError("no hardware GPU adapter found (software/CPU adapters are refused)")
    rank = {"vulkan": 0, "d3d12": 1, "metal": 1}
    candidates.sort(key=lambda ad: (ad[1].adapter_type != "discrete", rank.get(ad[1].backend, 9)))
    a, d = candidates[0]
    return a, d, "auto: discrete before integrated, Vulkan preferred"


def _plausible_gpu_ms(gpu_ms: float, host_ms: float) -> bool:
    # wgpu-py exposes no timestamp period, so ticks are only trusted as ns when they agree with the host
    # clock for the same submit (a kernel can't take longer than its submit→done wall time).
    return host_ms >= 5.0 and 0.5 * host_ms <= gpu_ms <= 1.02 * host_ms


class WgpuGemm:
    """Holds one device + compiled pipeline on the selected hardware adapter."""

    def __init__(self, prefer_backend: Optional[str] = None, adapter_index: Optional[int] = None):
        import wgpu

        self.wgpu = wgpu
        self.adapter, self.info, self.selection_reason = select_adapter(adapter_index, prefer_backend)
        lim = self.adapter.limits
        need = 2048 * 2048 * 4
        self.timestamps = "timestamp-query" in self.adapter.features
        self.device = self.adapter.request_device_sync(
            required_features=["timestamp-query"] if self.timestamps else [],
            required_limits={
                "max-storage-buffer-binding-size": min(lim["max-storage-buffer-binding-size"], max(need, 256 * 2**20)),
                "max-buffer-size": min(lim["max-buffer-size"], max(need, 256 * 2**20)),
            })
        # per-iteration GPU kernel time in ms (None when unsupported/implausible), accumulated across gemm() calls
        self.gpu_ms_log: List[Optional[float]] = []
        shader = self.device.create_shader_module(code=_GEMM_WGSL)
        self.pipeline = self.device.create_compute_pipeline(layout="auto", compute={"module": shader, "entry_point": "main"})

    def _buf(self, data: Optional[np.ndarray], size: int, usage):
        if data is not None:
            return self.device.create_buffer_with_data(data=data, usage=usage)
        return self.device.create_buffer(size=size, usage=usage)

    def gemm(self, a: np.ndarray, b: np.ndarray, iterations: int, should_stop: Callable[[], bool] = lambda: False):
        """Returns (C as int32, [kernel ms per iteration]). a/b are int32 n×n with small values."""
        BU = self.wgpu.BufferUsage
        n = a.shape[0]
        if n % 64:
            raise ValueError("n must be a multiple of 64")
        ba = self._buf(a.astype(np.float32), 0, BU.STORAGE)
        bb = self._buf(b.astype(np.float32), 0, BU.STORAGE)
        bc = self._buf(None, n * n * 4, BU.STORAGE | BU.COPY_SRC)
        bd = self._buf(np.array([n, 0, 0, 0], dtype=np.uint32), 0, BU.UNIFORM)
        bind = self.device.create_bind_group(layout=self.pipeline.get_bind_group_layout(0), entries=[
            {"binding": i, "resource": {"buffer": buf, "offset": 0, "size": buf.size}} for i, buf in enumerate((ba, bb, bc, bd))
        ])
        times: List[float] = []
        qs = ts_buf = None
        if self.timestamps:
            qs = self.device.create_query_set(type="timestamp", count=2)
            ts_buf = self.device.create_buffer(size=16, usage=BU.QUERY_RESOLVE | BU.COPY_SRC)
        # one warm-up dispatch (shader compile / clocks), excluded from timing
        for it in range(iterations + 1):
            if should_stop():
                raise KeyboardInterrupt("benchmark stopped")
            enc = self.device.create_command_encoder()
            tw = {"query_set": qs, "beginning_of_pass_write_index": 0, "end_of_pass_write_index": 1} if qs else None
            p = enc.begin_compute_pass(timestamp_writes=tw) if tw else enc.begin_compute_pass()
            p.set_pipeline(self.pipeline)
            p.set_bind_group(0, bind)
            p.dispatch_workgroups(n // 64, n // 64, 1)
            p.end()
            if qs:
                enc.resolve_query_set(qs, 0, 2, ts_buf, 0)
            t0 = time.perf_counter()
            self.device.queue.submit([enc.finish()])
            self.device.queue.on_submitted_work_done_sync()
            dt = (time.perf_counter() - t0) * 1000  # host wall clock: submit → completion
            if it > 0:
                times.append(dt)
                gpu_ms = None
                if qs:
                    t = np.frombuffer(self.device.queue.read_buffer(ts_buf), dtype=np.uint64)
                    cand = (int(t[1]) - int(t[0])) / 1e6
                    gpu_ms = cand if _plausible_gpu_ms(cand, dt) else None
                self.gpu_ms_log.append(gpu_ms)
        if ts_buf is not None:
            ts_buf.destroy()
        c = np.frombuffer(self.device.queue.read_buffer(bc), dtype=np.float32).reshape(n, n)
        for buf in (ba, bb, bc, bd):
            buf.destroy()
        ci = np.rint(c).astype(np.int32)
        if not np.array_equal(ci.astype(np.float32), c):
            raise RuntimeError("GPU produced non-integer GEMM output — hardware or driver fault")
        return ci, times

    def lane_stage(self, words, stage):
        """v2 lane stage (arx/gather) on this adapter. Kernels compiled and warmed once."""
        if getattr(self, "_lanes", None) is None:
            from .lanes_wgpu import LaneKernels
            self._lanes = LaneKernels(self)
            for warm in ({"kind": "arx", "lanes": 4096, "rounds": 8}, {"kind": "gather", "lanes": 4096, "rounds": 8, "tableLog2": 12}):
                self._lanes.run(words, warm)
        return self._lanes.run(words, stage)

    def copy_bandwidth(self, mib: int = 256, reps: int = 5) -> float:
        """Device-local buffer→buffer copy; returns GB/s (read+write). Host wall-clock timed, best of `reps`.
        Self-reported: not part of verification."""
        BU = self.wgpu.BufferUsage
        size = mib * 2**20
        src = self._buf(None, size, BU.COPY_SRC | BU.COPY_DST)
        dst = self._buf(None, size, BU.COPY_DST)
        best = float("inf")
        for _ in range(reps):
            enc = self.device.create_command_encoder()
            enc.copy_buffer_to_buffer(src, 0, dst, 0, size)
            t0 = time.perf_counter()
            self.device.queue.submit([enc.finish()])
            self.device.queue.on_submitted_work_done_sync()
            best = min(best, time.perf_counter() - t0)
        src.destroy()
        dst.destroy()
        return 2 * size / best / 1e9
