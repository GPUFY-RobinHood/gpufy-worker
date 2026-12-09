<p align="center"><img src="assets/repository-banner.png" alt="GPUfy — Native GPU worker" width="100%" /></p>

Executes GPUfy verification challenges locally using wgpu (Metal, Vulkan or D3D12), with revocable worker credentials and explicit benchmark consent.

[Website](https://gpufy.xyz) · [Documentation](https://github.com/GPUFY-RobinHood/gpufy-docs) · [Organization](https://github.com/GPUFY-RobinHood)

## Installation

Python 3.10+ and a supported GPU driver are required. Install from this repository; no published package or binary is assumed.

macOS / Linux:

```sh
git clone https://github.com/GPUFY-RobinHood/gpufy-worker.git
cd gpufy-worker
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[dev]'
gpu-worker doctor
```

Windows PowerShell:

```powershell
git clone https://github.com/GPUFY-RobinHood/gpufy-worker.git
Set-Location gpufy-worker
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ".[dev]"
gpu-worker doctor
```

Use `gpu-worker --adapter N doctor` to select an adapter reported by the doctor. CPU/software adapters are refused for real verification. Install current vendor drivers before diagnosing Vulkan or D3D12 problems.

## Enroll and verify

1. Connect your wallet at [the dashboard](https://gpufy.xyz/dashboard), create a node draft and obtain your own one-time enrollment code.
2. Run `gpu-worker register --api https://gpufy.xyz --code YOUR_ONE_TIME_CODE` locally. Do not share the code or generated credential.
3. Complete node registration in the dashboard with your wallet. The worker never needs your wallet key.
4. Run `gpu-worker connect`, request verification in the dashboard and consent to the challenge. `--yes` opts into automatic challenge consent.
5. If successful, review and publish the signed attestation onchain, then issue the passport through the dashboard. A signed attempt alone is not an onchain verification.

`gpu-worker status` inspects server-side status. `gpu-worker disconnect` revokes the credential and removes its local configuration. `gpu-worker benchmark` is a local, self-reported benchmark; it does not publish evidence. `gpu-worker calibrate --quick` measures local calibration data without submitting it.

## Platform and hardware coverage

| Platform / hardware | Implemented path | Evidence and limitations |
|---|---|---|
| macOS / Apple M5 | Metal via wgpu | Real GPU exactness and mainnet verification completed; calibrated performance profile available |
| macOS / other Apple Silicon | Metal | Implemented; no per-model performance validation claim |
| Windows / NVIDIA or AMD | D3D12 / Vulkan where available | Implemented, not validated on real NVIDIA/AMD hardware; Windows exe not validated |
| Linux / NVIDIA or AMD | Vulkan where available | Implemented, not validated on real NVIDIA/AMD hardware |
| Intel or unprofiled physical adapters | wgpu hardware backend where available | Experimental, no calibrated performance guarantee |
| CPU/software adapters, simulation | Development only | Not eligible for attestations |

Exact GEMM, ARX and gather stages are implemented. ONNX inference is not. Hardware telemetry is best-effort and self-reported. The worker may reject a challenge whose buffers exceed its safe working set.

## Credentials and consent

Configuration defaults to `~/.gpufy-worker/config.json`, or the directory selected by `GPUFY_WORKER_HOME`. It contains a revocable token; keep it private. The implementation requests file mode 0600 where supported; check user-profile ACLs on Windows. `config.example.json` is explanatory and contains no credential. TLS is required except for loopback development URLs. Temperature limits and local interruption bound execution; use Ctrl-C to stop.

## Dependency baseline

This public distribution requires Python 3.10+ so that AnyIO 4.14.2+ and pytest 9.0.3+ can be installed. The historical source package allowed Python 3.9, which resolves older dependencies with known advisories. Runtime algorithms are unchanged; production installations were not modified. Use a supported modern Python for new installations.

## Version

The standalone package metadata is 0.2.0, aligned with the existing worker runtime version. The source monorepo package metadata still said 0.1.0; no worker algorithm or runtime version was changed.

## Tests and future releases

```sh
python -m pytest tests
# Only on a machine without a usable physical GPU:
GPUFY_SKIP_GPU=1 python -m pytest tests
```

Cross-language protocol vectors are bundled under `tests/fixtures/`. The real-GPU test must pass on a release target before claiming platform validation.

For a future native binary, install `'.[build]'` and run `pyinstaller --noconfirm packaging/gpu-worker.spec`. Build on each target OS, test the resulting binary, retain upstream license notices, publish a checksum and attest release provenance before creating a GitHub Release. No untested executable is included here.

## Security and license

GPUfy is experimental and unaudited. Compute verification does not prove physical GPU identity or ownership. HARDWARE_ATTESTED is unavailable. Compute mining and GPUFY reward earning are live on Robinhood Chain Mainnet (chain ID 4663). Public reward claims open only after on-chain activation; current status is shown at https://gpufy.xyz/mining. Legacy virtual mining is disabled.

See [SECURITY.md](SECURITY.md), [LICENSE](LICENSE) and [dependency notices](THIRD-PARTY-NOTICES.md).
