"""Adapter selection, GPU-timestamp plausibility and the doctor report. No GPU needed except where marked."""
import os

import pytest

from gpu_worker.benchmarks import gemm_wgpu as g


class FakeAdapter:
    def __init__(self, device, backend, kind, vendor_id=0x1002):
        self.info = {"device": device, "backend_type": backend, "adapter_type": kind, "vendor_id": vendor_id, "device_id": 1}


def _patch(monkeypatch, adapters):
    import types
    fake = types.SimpleNamespace(gpu=types.SimpleNamespace(enumerate_adapters_sync=lambda: adapters))
    monkeypatch.setitem(__import__("sys").modules, "wgpu", fake)


def test_auto_prefers_discrete_vulkan_and_refuses_software(monkeypatch):
    _patch(monkeypatch, [FakeAdapter("llvmpipe", "Vulkan", "CPU"), FakeAdapter("Intel UHD", "D3D12", "IntegratedGPU", 0x8086),
                         FakeAdapter("AMD Radeon RX 9060 XT", "D3D12", "DiscreteGPU"), FakeAdapter("AMD Radeon RX 9060 XT", "Vulkan", "DiscreteGPU")])
    monkeypatch.delenv("GPUFY_ADAPTER", raising=False)
    _, info, _ = g.select_adapter()
    assert (info.name, info.backend, info.vendor) == ("AMD Radeon RX 9060 XT", "vulkan", "amd")


def test_explicit_selection_and_refusals(monkeypatch):
    _patch(monkeypatch, [FakeAdapter("Microsoft Basic Render Driver", "D3D12", "CPU"), FakeAdapter("AMD Radeon RX 9060 XT", "Vulkan", "DiscreteGPU")])
    monkeypatch.setenv("GPUFY_ADAPTER", "1")
    assert g.select_adapter()[1].name == "AMD Radeon RX 9060 XT"
    monkeypatch.setenv("GPUFY_ADAPTER", "0")
    with pytest.raises(g.NoGpuError, match="software"):
        g.select_adapter()
    monkeypatch.setenv("GPUFY_ADAPTER", "5")
    with pytest.raises(g.NoGpuError, match="does not exist"):
        g.select_adapter()
    monkeypatch.setenv("GPUFY_ADAPTER", "abc")
    with pytest.raises(g.NoGpuError):
        g.select_adapter()


def test_no_hardware_adapter(monkeypatch):
    _patch(monkeypatch, [FakeAdapter("SwiftShader Device", "Vulkan", "CPU")])
    monkeypatch.delenv("GPUFY_ADAPTER", raising=False)
    with pytest.raises(g.NoGpuError):
        g.select_adapter()


@pytest.mark.parametrize("gpu,host,ok", [(9.0, 10.0, True), (10.1, 10.0, True), (16.0, 10.0, False),
                                         (0.25, 10.0, False), (4.9, 10.0, False), (1.0, 1.2, False)])
def test_gpu_timestamp_plausibility(gpu, host, ok):
    # rejects ticks that aren't nanoseconds (e.g. a 40 ns period reads 40x too small) and short, noisy kernels
    assert g._plausible_gpu_ms(gpu, host) is ok


@pytest.mark.skipif(os.environ.get("GPUFY_SKIP_GPU") == "1", reason="no GPU in this environment")
def test_doctor_runs_exact_on_real_gpu(monkeypatch):
    monkeypatch.delenv("GPUFY_ADAPTER", raising=False)
    from gpu_worker.diagnostics import run
    r = run(test_n=512)
    assert r["exitCode"] == 0 and r["gpuExecutionAvailable"] and r["executionTest"]["exact"] is True
    assert r["selected"]["backend"] in ("vulkan", "d3d12", "metal")
