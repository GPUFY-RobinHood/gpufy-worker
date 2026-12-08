# PyInstaller spec for the single-file worker. Build from worker/: pyinstaller packaging/gpu-worker.spec
# wgpu loads its wgpu-native shared library at runtime, so it must be collected explicitly.
import os
import shutil

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

# the source dir is `worker/` but the package is `gpu_worker` (setuptools package-dir mapping), which
# PyInstaller cannot follow through an editable install: stage a copy under the real package name.
src = os.path.join(workpath, "src")
shutil.rmtree(src, ignore_errors=True)
shutil.copytree(os.path.dirname(SPECPATH), os.path.join(src, "gpu_worker"),
                ignore=shutil.ignore_patterns(".venv", "tests", "packaging", "build", "dist", "*.egg-info", "__pycache__"))

a = Analysis(
    ["entry.py"],
    pathex=[src],
    binaries=collect_dynamic_libs("wgpu"),
    datas=collect_data_files("wgpu"),
    hiddenimports=collect_submodules("wgpu.backends"),
    excludes=["tkinter", "matplotlib", "onnx", "onnxruntime"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, name="gpu-worker", console=True, upx=False)
