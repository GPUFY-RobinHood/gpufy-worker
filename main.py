"""gpu-worker CLI: doctor | detect | register | benchmark | connect | status | disconnect."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import statistics
import sys
import threading
import time
from typing import Optional

from . import __version__
from .security import config


def _engine(simulate: bool):
    if simulate:
        from .challenges.runner import SimulatedGemm
        print("!! SIMULATION MODE: CPU results, labelled 'simulated', never eligible for verification.")
        return SimulatedGemm()
    from .benchmarks.gemm_wgpu import WgpuGemm
    return WgpuGemm()


def cmd_doctor(args) -> int:
    from .diagnostics import render, run
    r = run()
    print(json.dumps(r, indent=2) if args.json else render(r))
    return r["exitCode"]


def cmd_detect(args) -> int:
    from .hardware.detect import detect
    profile, telemetry, fingerprint, adapters = detect()
    print(json.dumps({"hardware": profile, "telemetry": telemetry, "fingerprintDigest": fingerprint,
                      "adapters": adapters}, indent=2))
    if profile["backend"] == "simulated":
        print("\nNo hardware GPU adapter found. Only `--simulate` mode is available.", file=sys.stderr)
        return 2
    return 0


def cmd_register(args) -> int:
    from .client import Api
    from .hardware.detect import detect
    url = config.validate_api_url(args.api)
    profile, _, fingerprint, _ = detect()
    if args.simulate:
        profile.update(backend="simulated", adapterType="cpu")
    from .client import ApiError
    api, code = Api(url), args.code.strip().upper()
    try:
        res = api.enroll(code, profile, fingerprint)
    except ApiError as e:
        if e.status != 401:
            raise
        res = api.reenroll(code, profile, fingerprint)  # code issued after a credential revocation
        if res.get("hardwareChanged"):
            print("WARNING: hardware differs from the original enrollment; verifications will be flagged HW_MISMATCH.")
    config.save({"api": url, "nodeId": res["gpuId"], "token": res["token"], "simulate": bool(args.simulate),
                 "adapter": os.environ.get("GPUFY_ADAPTER") or None, "adapterName": None if args.simulate else profile["model"]})
    print(f"Enrolled GPU {res['gpuId']} ({profile['model']}). Credential saved to {config.CONFIG_FILE}.")
    print("Next: register the node on-chain from the provider dashboard, then run `gpu-worker connect`.")
    return 0


def _consent(args, p: dict) -> bool:
    if args.yes:
        return True
    gflop = 2 * p["n"] ** 3 * p["batch"] * (p["iterations"] + 1) / 1e9
    lanes = ", ".join(f"{s['kind']} {s['lanes']}x{s['rounds']}" for s in p.get("stages", []))
    ans = input(f"Run benchmark n={p['n']} batch={p['batch']} iterations={p['iterations']} (~{gflop:.0f} GFLOP) + stages [{lanes}]? [y/N] ")
    return ans.strip().lower() in ("y", "yes")


def cmd_benchmark(args) -> int:
    """Local benchmark with a locally generated challenge. Nothing is submitted."""
    import secrets
    from .challenges.runner import ChallengeRun, StopFlag
    from .hardware.detect import detect
    profile, _, _, _ = detect()
    now = int(time.time())
    p = {"challengeId": "0x" + secrets.token_hex(32), "nodeId": "0x" + "00" * 32, "seed": "0x" + secrets.token_hex(32),
         "suite": "gpufy-multistage-v2", "suiteVersion": 2, "n": args.n, "batch": args.batch, "iterations": args.iterations,
         "spotChecks": 16, "validation": "merkle-row-spotcheck-v2", "issuedAt": now, "expiresAt": now + 600,
         "maxDurationMs": 120000, "includeStability": True, "profileId": None,
         "stages": [{"kind": "arx", "lanes": 1 << 20, "rounds": 4096, "leafLanes": 64},
                    {"kind": "gather", "lanes": 1 << 20, "rounds": 64, "tableLog2": 20, "leafLanes": 64}]}
    from .challenges.protocol import validate_challenge
    validate_challenge(p, profile["vramMiB"])
    if not _consent(args, p):
        print("Cancelled.")
        return 1
    stop = StopFlag()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    engine = _engine(args.simulate)
    print(f"Adapter: {engine.info.name} [{engine.info.backend}, {engine.info.adapter_type}]  (Ctrl-C to stop)")
    run = ChallengeRun(p, engine, profile["vendor"], profile["model"], should_stop=stop)
    res = run.execute()
    stages = [run.run_stage(k, "0x" + secrets.token_hex(32))["metrics"] for k in (1, 2)]
    med = statistics.median([statistics.median(x) for x in res["metrics"]["kernelMs"]])
    gpu = [x for x in getattr(engine, "gpu_ms_log", []) if x is not None]
    print(json.dumps({"backend": engine.info.backend, "medianKernelMs": round(med, 3), "timingSource": "host wall clock (submit to completion)",
                      "gpuTimestampMedianMs": round(statistics.median(gpu), 3) if gpu else None,
                      "tflops": round(2 * p["n"] ** 3 / med / 1e9, 3), "commitment": res["commitment"],
                      "stability": res["metrics"]["stability"], "bandwidthGBs": res["metrics"]["bandwidthGBs"],
                      "stages": [{"kind": s["kind"], "work": s["lanes"] * s["rounds"], **m, "rateGPerS": round(s["lanes"] * s["rounds"] / m["kernelHostMs"] / 1e6, 2)}
                                 for s, m in zip(p["stages"], stages)],
                      "label": "simulated" if args.simulate else "self-reported (unverified local run)"}, indent=2))
    return 0


def cmd_calibrate(args) -> int:
    """Repeated local measurements for building a performance profile. Nothing is submitted."""
    from .benchmarks import calibrate
    engine = _engine(False)
    print(f"Adapter: {engine.info.name} [{engine.info.backend}, {engine.info.adapter_type}]  runs={args.runs}")
    res = calibrate.run(engine, args.runs, quick=args.quick)
    from .hardware.detect import detect
    res["hardware"] = detect()[0]
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print(f"wrote {args.out}")
    else:
        print(json.dumps(res, indent=2))
    return 0


def _require_cfg() -> dict:
    cfg = config.load()
    if not cfg:
        raise SystemExit("Not enrolled. Run `gpu-worker register --api <url> --code XXXX-XXXX` first.")
    return cfg


class Connector:
    def __init__(self, args, cfg: dict):
        from .client import Api
        from .hardware.detect import detect
        self.args = args
        self.cfg = cfg
        self.api = Api(cfg["api"], cfg["token"])
        self.profile, _, _, _ = detect()
        if cfg.get("adapterName") and not cfg.get("simulate") and self.profile["model"] != cfg["adapterName"]:
            raise SystemExit(f"Enrolled on '{cfg['adapterName']}' but the selected adapter is now '{self.profile['model']}'. "
                             "Select it with --adapter N (see `gpu-worker doctor`) or re-enroll.")
        self.simulate = bool(cfg.get("simulate") or args.simulate)
        if self.simulate:
            self.profile.update(backend="simulated", adapterType="cpu")
        self.engine = _engine(self.simulate)
        from .challenges.runner import StopFlag
        self.stop = StopFlag()
        self.busy = False
        self.wake = threading.Event()
        self.rtt: Optional[float] = None

    def heartbeat_loop(self):
        from .monitoring.telemetry import read_telemetry
        while not self.stop():
            try:
                self.rtt = self.api.heartbeat(self.rtt, self.busy, read_telemetry(self.profile["vendor"], self.profile["model"]))
            except Exception as e:  # network blips must not kill the worker
                print(f"heartbeat failed: {e}")
            self.stop.wait(30)

    def ws_loop(self):
        """Server push channel. Only allowlisted message types are honoured; payloads are never executed."""
        import websockets.sync.client as wsc
        while not self.stop():
            try:
                with wsc.connect(self.api.ws_url(), additional_headers={"authorization": f"Bearer {self.cfg['token']}"},
                                 open_timeout=10, max_size=64 * 1024) as ws:
                    print("push channel connected")
                    while not self.stop():
                        try:
                            msg = json.loads(ws.recv(timeout=60))
                        except TimeoutError:
                            continue
                        kind = msg.get("type") if isinstance(msg, dict) else None
                        if kind not in config.ALLOWED_SERVER_MESSAGES:
                            print(f"ignored non-allowlisted server message: {str(kind)[:40]}")
                        elif kind == "challenge_available":
                            self.wake.set()
                        elif kind == "revoked":
                            print("Server revoked this worker credential. Stopping.")
                            self.stop.set()
                            self.wake.set()
            except Exception as e:
                if not self.stop():
                    print(f"push channel unavailable ({type(e).__name__}); falling back to polling")
                    self.stop.wait(15)

    def handle(self, p: dict):
        from .challenges.protocol import ChallengeRejected, validate_challenge
        from .challenges.runner import ChallengeRun
        cid = p.get("challengeId", "?")
        try:
            validate_challenge(p, self.profile["vramMiB"])
        except (ChallengeRejected, ValueError) as e:
            print(f"rejected challenge {cid[:10]}…: {e}")
            self.api.decline(cid, f"rejected: {e}")
            return
        if not _consent(self.args, p):
            self.api.decline(cid, "provider declined consent")
            return
        print(f"running challenge {cid[:10]}… n={p['n']} batch={p['batch']} iters={p['iterations']}")
        self.busy = True
        try:
            run = ChallengeRun(p, self.engine, self.profile["vendor"], self.profile["model"], should_stop=self.stop)
            res = run.execute()
            from .monitoring.telemetry import read_telemetry
            res["hardware"] = self.profile
            res["telemetry"] = read_telemetry(self.profile["vendor"], self.profile["model"])
            spot = self.api.submit(res)
            # v2: each lane stage's seed arrives only after the previous commitment (server times every stage)
            while "nextStage" in spot:
                nxt = spot["nextStage"]
                k, seed = nxt.get("index"), nxt.get("seed", "")
                if not isinstance(k, int) or not 1 <= k <= len(p["stages"]) or not (isinstance(seed, str) and len(seed) == 66):
                    raise ValueError("malformed stage reveal from server")
                spot = self.api.stage(cid, k, run.run_stage(k, seed))
            out = self.api.openings(cid, run.openings(spot["spotIndices"]))
            print(f"challenge {cid[:10]}… submitted; verification status: {out.get('status')}")
        except Exception as e:
            print(f"challenge {cid[:10]}… failed: {e}")
            try:
                self.api.decline(cid, f"worker error: {type(e).__name__}: {e}")
            except Exception:
                pass
        finally:
            self.busy = False

    def run(self):
        me = self.api.me()
        print(f"Connected as GPU {me['gpuId']} ({me['model']}), status={me['status']}. Ctrl-C to stop.")
        signal.signal(signal.SIGINT, lambda *_: (self.stop.set(), self.wake.set()))
        threading.Thread(target=self.heartbeat_loop, daemon=True).start()
        threading.Thread(target=self.ws_loop, daemon=True).start()
        while not self.stop():
            try:
                for p in self.api.challenges():
                    if self.stop():
                        break
                    self.handle(p)
            except Exception as e:
                print(f"poll failed: {e}")
            self.wake.wait(self.args.poll)
            self.wake.clear()
        print("worker stopped.")


def cmd_connect(args) -> int:
    cfg = _require_cfg()
    if cfg.get("adapter") and not os.environ.get("GPUFY_ADAPTER"):
        os.environ["GPUFY_ADAPTER"] = str(cfg["adapter"])
    Connector(args, cfg).run()
    return 0


def cmd_status(args) -> int:
    from .client import Api
    cfg = _require_cfg()
    print(json.dumps(Api(cfg["api"], cfg["token"]).me(), indent=2))
    return 0


def cmd_disconnect(args) -> int:
    from .client import Api
    cfg = config.load()
    if cfg:
        try:
            Api(cfg["api"], cfg["token"]).revoke_self()
            print("Credential revoked on server.")
        except Exception as e:
            print(f"Could not reach server to revoke ({e}); revoke it from the dashboard.")
        config.delete()
    print("Local credential removed.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gpu-worker", description="GPUfy GPU verification worker")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--adapter", type=int, default=None, help="GPU adapter index from `gpu-worker doctor` (default: auto)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("doctor", help="diagnose GPU, driver and backend support (runs a small exact GEMM on the GPU)")
    d.add_argument("--json", action="store_true")
    sub.add_parser("detect", help="show detected hardware")
    r = sub.add_parser("register", help="enroll this machine with a one-time code from the dashboard")
    r.add_argument("--api", required=True)
    r.add_argument("--code", required=True)
    r.add_argument("--simulate", action="store_true", help="dev only: enroll as a simulated (never verified) node")
    b = sub.add_parser("benchmark", help="run a local benchmark (not submitted)")
    b.add_argument("--n", type=int, default=1024, choices=[512, 1024, 2048])
    b.add_argument("--batch", type=int, default=4)
    b.add_argument("--iterations", type=int, default=3)
    b.add_argument("--simulate", action="store_true")
    b.add_argument("--yes", action="store_true", help="skip the consent prompt")
    cal = sub.add_parser("calibrate", help="repeated GPU/CPU measurements for performance profiles (not submitted)")
    cal.add_argument("--runs", type=int, default=10)
    cal.add_argument("--quick", action="store_true")
    cal.add_argument("--out", default=None)
    c = sub.add_parser("connect", help="stay online: heartbeats + execute verification challenges")
    c.add_argument("--yes", action="store_true", help="consent to run challenges automatically")
    c.add_argument("--simulate", action="store_true")
    c.add_argument("--poll", type=float, default=20.0)
    sub.add_parser("status", help="show this node's server-side status")
    sub.add_parser("disconnect", help="revoke this worker's credential and delete it locally")
    args = ap.parse_args(argv)
    if args.adapter is not None:
        os.environ["GPUFY_ADAPTER"] = str(args.adapter)
    handlers = {"doctor": cmd_doctor, "detect": cmd_detect, "register": cmd_register, "benchmark": cmd_benchmark, "calibrate": cmd_calibrate, "connect": cmd_connect,
                "status": cmd_status, "disconnect": cmd_disconnect}
    try:
        return handlers[args.cmd](args)
    except KeyboardInterrupt:
        print("stopped.")
        return 130
    except Exception as e:
        from .benchmarks.gemm_wgpu import NoGpuError
        if isinstance(e, NoGpuError):
            print(f"error: {e}\nRun `gpu-worker doctor` for details.", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
