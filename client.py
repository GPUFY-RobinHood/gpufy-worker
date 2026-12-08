"""HTTP client for the GPUfy API (TLS verified by default via httpx)."""
from __future__ import annotations

import time
from typing import Optional, Tuple

import httpx

from . import __version__


class ApiError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"API {status}: {body[:300]}")
        self.status = status


class Api:
    def __init__(self, base_url: str, token: Optional[str] = None):
        self.base = base_url.rstrip("/")
        headers = {"user-agent": f"gpufy-worker/{__version__}"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        self.http = httpx.Client(base_url=self.base + "/api/v1", headers=headers, timeout=30.0, verify=True)

    def _call(self, method: str, path: str, **kw) -> Tuple[dict, float]:
        t0 = time.perf_counter()
        r = self.http.request(method, path, **kw)
        rtt = (time.perf_counter() - t0) * 1000
        if r.status_code >= 400:
            raise ApiError(r.status_code, r.text)
        return (r.json() if r.content else {}), rtt

    def enroll(self, code: str, hardware: dict, fingerprint: Optional[str]) -> dict:
        return self._call("POST", "/worker/enroll", json={"code": code, "hardware": hardware, "fingerprintDigest": fingerprint})[0]

    def reenroll(self, code: str, hardware: dict, fingerprint: Optional[str]) -> dict:
        return self._call("POST", "/worker/reenroll", json={"code": code, "hardware": hardware, "fingerprintDigest": fingerprint})[0]

    def heartbeat(self, rtt_ms: Optional[float], busy: bool, telemetry: dict) -> float:
        return self._call("POST", "/worker/heartbeat", json={"rttMs": rtt_ms, "busy": busy, "telemetry": telemetry})[1]

    def me(self) -> dict:
        return self._call("GET", "/worker/me")[0]

    def challenges(self) -> list:
        return self._call("GET", "/worker/challenges")[0].get("challenges", [])

    def submit(self, result: dict) -> dict:
        return self._call("POST", "/worker/results", json=result)[0]

    def stage(self, challenge_id: str, k: int, body: dict) -> dict:
        return self._call("POST", f"/worker/challenges/{challenge_id}/stages/{int(k)}", json=body)[0]

    def openings(self, challenge_id: str, body: dict) -> dict:
        return self._call("POST", f"/worker/challenges/{challenge_id}/openings", json=body)[0]

    def decline(self, challenge_id: str, reason: str) -> None:
        self._call("POST", f"/worker/challenges/{challenge_id}/decline", json={"reason": reason[:200]})

    def revoke_self(self) -> None:
        self._call("DELETE", "/worker/credential")

    def ws_url(self) -> str:
        return ("wss://" + self.base[len("https://"):] if self.base.startswith("https://") else "ws://" + self.base[len("http://"):]) + "/ws/worker"
