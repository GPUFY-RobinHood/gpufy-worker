"""GPU kernels for the v2 lane stages (arx, gather). Same maths as challenges/stages.py.

Runs on the adapter WgpuGemm selected (never on a CPU/software adapter).
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

_FMIX = """
fn fmix(h0: u32) -> u32 { var h = h0; h ^= h >> 16u; h *= 0x85EBCA6Bu; h ^= h >> 13u; h *= 0xC2B2AE35u; h ^= h >> 16u; return h; }
fn fmix4(h0: vec4<u32>) -> vec4<u32> { var h = h0; h ^= h >> vec4(16u); h *= vec4(0x85EBCA6Bu); h ^= h >> vec4(13u); h *= vec4(0xC2B2AE35u); h ^= h >> vec4(16u); return h; }
"""

# 4 lanes per thread (vec4): measured 1.9x faster than one lane per thread on the M5 (more independent work in flight)
ARX_WGSL = _FMIX + """
@group(0) @binding(0) var<storage, read_write> outv: array<vec4<u32>>;
@group(0) @binding(1) var<uniform> w: array<vec4<u32>, 3>;   // w[0..1] = seed words, w[2].x = rounds, w[2].y = lanes/4
fn rotl(x: vec4<u32>, r: u32) -> vec4<u32> { return (x << vec4(r)) | (x >> vec4(32u - r)); }
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let t = g.x + g.y * 65535u * 256u;
  if (t >= w[2].y) { return; }
  let l = vec4(4u * t) + vec4(0u, 1u, 2u, 3u);
  var a = fmix4(l * vec4(0x9E3779B1u) + vec4(w[0].x));
  var b = fmix4(a ^ vec4(w[0].y));
  var c = l ^ vec4(w[0].z);
  var d = vec4(w[0].w) + l;
  for (var r = 0u; r < w[2].x; r++) {
    a += b; d = rotl(d ^ a, 16u); c += d; b = rotl(b ^ c, 12u);
    a += b; d = rotl(d ^ a, 8u);  c += d; b = rotl(b ^ c, 7u);
  }
  outv[t] = a ^ b ^ c ^ d;
}
"""

TABLE_WGSL = _FMIX + """
@group(0) @binding(0) var<storage, read_write> T: array<vec4<u32>>;
@group(0) @binding(1) var<uniform> w: array<vec4<u32>, 3>;   // w[2].y = tableSize/4
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let t = g.x + g.y * 65535u * 256u;
  if (t >= w[2].y) { return; }
  let j = vec4(4u * t) + vec4(0u, 1u, 2u, 3u);
  T[t] = fmix4(j * vec4(0x85EBCA77u) + vec4(w[1].x)) ^ vec4(w[1].y);
}
"""

GATHER_WGSL = _FMIX + """
@group(0) @binding(0) var<storage, read_write> outs: array<u32>;
@group(0) @binding(1) var<uniform> w: array<vec4<u32>, 3>;   // w[2].x = rounds, w[2].y = lanes, w[2].z = table mask
@group(0) @binding(2) var<storage, read> T: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let l = g.x + g.y * 65535u * 256u;
  if (l >= w[2].y) { return; }
  var x = fmix(l * 0x9E3779B1u + w[1].z) ^ w[1].w;
  for (var r = 0u; r < w[2].x; r++) {
    let v = (x ^ T[x & w[2].z]) * 0x9E3779B1u + r;
    x = v ^ (v >> 15u);
  }
  outs[l] = x;
}
"""


def _groups(threads: int) -> Tuple[int, int]:
    g = (threads + 255) // 256
    return (g, 1) if g <= 65535 else (65535, (g + 65534) // 65535)


class LaneKernels:
    def __init__(self, gemm):
        """Shares the device of a WgpuGemm (same adapter that was reported and selected)."""
        self.g = gemm
        dev = gemm.device
        self.pipes = {}
        for name, code in (("arx", ARX_WGSL), ("table", TABLE_WGSL), ("gather", GATHER_WGSL)):
            mod = dev.create_shader_module(code=code)
            self.pipes[name] = dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": "main"})

    def _dispatch(self, pipe, buffers, threads: int, timed: bool) -> Tuple[float, Optional[float]]:
        g, dev, BU = self.g, self.g.device, self.g.wgpu.BufferUsage
        bind = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
            {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}} for i, b in enumerate(buffers)])
        qs = ts = None
        if timed and g.timestamps:
            qs = dev.create_query_set(type="timestamp", count=2)
            ts = dev.create_buffer(size=16, usage=BU.QUERY_RESOLVE | BU.COPY_SRC)
        enc = dev.create_command_encoder()
        p = enc.begin_compute_pass(timestamp_writes={"query_set": qs, "beginning_of_pass_write_index": 0, "end_of_pass_write_index": 1}) if qs else enc.begin_compute_pass()
        p.set_pipeline(pipe)
        p.set_bind_group(0, bind)
        p.dispatch_workgroups(*_groups(threads), 1)
        p.end()
        if qs:
            enc.resolve_query_set(qs, 0, 2, ts, 0)
        t0 = time.perf_counter()
        dev.queue.submit([enc.finish()])
        dev.queue.on_submitted_work_done_sync()
        host_ms = (time.perf_counter() - t0) * 1000
        gpu_ms = None
        if ts is not None:
            from .gemm_wgpu import _plausible_gpu_ms
            t = np.frombuffer(dev.queue.read_buffer(ts), dtype=np.uint64)
            cand = (int(t[1]) - int(t[0])) / 1e6
            gpu_ms = cand if _plausible_gpu_ms(cand, host_ms) else None
            ts.destroy()
        return host_ms, gpu_ms

    def run(self, words: Sequence[int], stage: dict) -> Tuple[np.ndarray, dict]:
        """Returns (u32 outputs for every lane, timing). Timing covers the kernel only (host + GPU clocks)."""
        dev, BU = self.g.device, self.g.wgpu.BufferUsage
        lanes, rounds = stage["lanes"], stage["rounds"]
        size_log2 = stage.get("tableLog2") or 0
        uni = np.array(list(words) + [rounds, lanes // 4 if stage["kind"] == "arx" else lanes, (1 << size_log2) - 1, 0], dtype=np.uint32)
        u = dev.create_buffer_with_data(data=uni, usage=BU.UNIFORM)
        out = dev.create_buffer(size=lanes * 4, usage=BU.STORAGE | BU.COPY_SRC)
        extra: List = []
        timing = {"tableHostMs": None}
        if stage["kind"] == "arx":
            if lanes % 4:
                raise ValueError("arx lanes must be a multiple of 4")
            host_ms, gpu_ms = self._dispatch(self.pipes["arx"], [out, u], lanes // 4, True)
        else:
            table = dev.create_buffer(size=4 << size_log2, usage=BU.STORAGE)
            tu = dev.create_buffer_with_data(data=np.concatenate([uni[:8], [rounds, (1 << size_log2) // 4, 0, 0]]).astype(np.uint32), usage=BU.UNIFORM)
            timing["tableHostMs"] = round(self._dispatch(self.pipes["table"], [table, tu], (1 << size_log2) // 4, False)[0], 3)
            host_ms, gpu_ms = self._dispatch(self.pipes["gather"], [out, u, table], lanes, True)
            extra += [table, tu]
        t0 = time.perf_counter()
        res = np.frombuffer(dev.queue.read_buffer(out), dtype=np.uint32).copy()
        timing.update(kernelHostMs=round(host_ms, 3), kernelGpuMs=round(gpu_ms, 3) if gpu_ms else None,
                      readbackMs=round((time.perf_counter() - t0) * 1000, 3))
        for b in [out, u] + extra:
            b.destroy()
        return res, timing
