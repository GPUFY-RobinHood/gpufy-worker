"""PyInstaller entry point: the frozen exe runs the same CLI as `gpu-worker`."""
from gpu_worker.main import main

if __name__ == "__main__":
    main()
