#!/usr/bin/env python3
"""SLO probe for the SerenQuant backend.

Probes a small set of indicators against a deployed backend and emits a
structured result the hourly SLO routine can act on.

Exit codes:
  0  green           - all probed indicators within bound
  1  red             - one or more indicators exceeded their bound
  2  not_configured  - no production backend URL / token wired
  3  unreachable     - backend configured but probe could not complete
                       (DNS / connect / auth / 5xx) - reported as a
                       connectivity incident, not a red SLO

Configuration (CLI flag overrides env var):
  --backend-url   / SLO_BACKEND_URL    Base URL of the backend.
                                       Treated as not_configured if unset
                                       or set to a localhost default.
  --token         / SLO_TOKEN          Bearer token for authenticated probes.
  --timeout       / SLO_TIMEOUT        Per-request timeout seconds (default 10).
  --latency-budget-ms / SLO_LATENCY_BUDGET_MS
                                       p95 health-latency bound (default 500).
  --samples       / SLO_LATENCY_SAMPLES
                                       Health-latency samples (default 5).
  --json                               Emit a single JSON line on stdout.

The script is intentionally framework-light - only `requests` - so it can
run from a routine runner without pulling in the application.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlparse

try:
    import requests
except ImportError:
    sys.stderr.write(
        "check_slos: 'requests' not available. Install via "
        "'pip install -r requirements-routines.txt'.\n"
    )
    sys.exit(3)


GREEN = 0
RED = 1
NOT_CONFIGURED = 2
UNREACHABLE = 3

LOCALHOST_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0"}


@dataclass
class IndicatorResult:
    name: str
    status: str  # "green" | "red" | "skipped" | "error"
    observed: Any = None
    bound: Any = None
    detail: str | None = None


@dataclass
class ProbeResult:
    state: str  # green | red | not_configured | unreachable
    backend_url: str | None
    summary: str
    indicators: list[IndicatorResult] = field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None


def _is_configured(url: str | None) -> bool:
    if not url:
        return False
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if host in LOCALHOST_HOSTS:
        return False
    return True


def _request(
    method: str,
    url: str,
    *,
    token: str | None,
    timeout: float,
) -> tuple[requests.Response | None, str | None, float]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    started = time.perf_counter()
    try:
        resp = requests.request(method, url, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return None, f"{type(exc).__name__}: {exc}", elapsed_ms
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return resp, None, elapsed_ms


def probe_health(
    base_url: str,
    token: str | None,
    timeout: float,
    samples: int,
    latency_budget_ms: float,
) -> tuple[IndicatorResult, IndicatorResult, bool]:
    """Probe /api/v1/system/health repeatedly. Returns (availability,
    latency, reachable)."""
    url = base_url.rstrip("/") + "/api/v1/system/health"
    samples = max(1, samples)
    latencies: list[float] = []
    last_error: str | None = None
    last_status: int | None = None

    for _ in range(samples):
        resp, err, elapsed_ms = _request("GET", url, token=token, timeout=timeout)
        if err is not None or resp is None:
            last_error = err or "no response"
            continue
        last_status = resp.status_code
        if resp.status_code != 200:
            last_error = f"HTTP {resp.status_code}"
            continue
        latencies.append(elapsed_ms)

    reachable = bool(latencies)

    if not reachable:
        availability = IndicatorResult(
            name="api_health_availability",
            status="error",
            observed=last_status,
            bound="HTTP 200",
            detail=last_error or "no successful samples",
        )
        latency = IndicatorResult(
            name="api_health_p95_latency_ms",
            status="skipped",
            bound=latency_budget_ms,
            detail="no successful samples",
        )
        return availability, latency, False

    success_ratio = len(latencies) / samples
    availability_ok = success_ratio == 1.0
    availability = IndicatorResult(
        name="api_health_availability",
        status="green" if availability_ok else "red",
        observed=f"{len(latencies)}/{samples}",
        bound=f"{samples}/{samples}",
        detail=None if availability_ok else last_error,
    )

    p95 = _percentile(latencies, 0.95)
    latency_ok = p95 <= latency_budget_ms
    latency = IndicatorResult(
        name="api_health_p95_latency_ms",
        status="green" if latency_ok else "red",
        observed=round(p95, 1),
        bound=latency_budget_ms,
    )

    return availability, latency, True


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    # Nearest-rank, fine for small sample counts.
    k = max(0, min(len(ordered) - 1, int(round(pct * (len(ordered) - 1)))))
    return ordered[k]


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run(args: argparse.Namespace) -> ProbeResult:
    backend_url = args.backend_url or os.environ.get("SLO_BACKEND_URL") or ""
    token = args.token or os.environ.get("SLO_TOKEN") or ""
    timeout = float(args.timeout)
    latency_budget = float(args.latency_budget_ms)
    samples = int(args.samples)

    started_at = _now_iso()

    if not _is_configured(backend_url):
        return ProbeResult(
            state="not_configured",
            backend_url=backend_url or None,
            summary=(
                "no production backend URL configured "
                "(SLO_BACKEND_URL unset or pointing at localhost)"
            ),
            started_at=started_at,
            finished_at=_now_iso(),
        )

    if not token:
        return ProbeResult(
            state="not_configured",
            backend_url=backend_url,
            summary="SLO_TOKEN not set - authenticated probes would 401",
            started_at=started_at,
            finished_at=_now_iso(),
        )

    availability, latency, reachable = probe_health(
        backend_url,
        token=token,
        timeout=timeout,
        samples=samples,
        latency_budget_ms=latency_budget,
    )

    indicators = [availability, latency]

    if not reachable:
        return ProbeResult(
            state="unreachable",
            backend_url=backend_url,
            summary=availability.detail or "backend unreachable",
            indicators=indicators,
            started_at=started_at,
            finished_at=_now_iso(),
        )

    red = [i for i in indicators if i.status == "red"]
    if red:
        worst = red[0]
        return ProbeResult(
            state="red",
            backend_url=backend_url,
            summary=(
                f"{worst.name} {worst.observed} exceeded bound {worst.bound}"
            ),
            indicators=indicators,
            started_at=started_at,
            finished_at=_now_iso(),
        )

    return ProbeResult(
        state="green",
        backend_url=backend_url,
        summary=(
            f"all {len(indicators)} indicators within bound "
            f"(p95 {latency.observed}ms <= {latency.bound}ms)"
        ),
        indicators=indicators,
        started_at=started_at,
        finished_at=_now_iso(),
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend-url", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument(
        "--timeout",
        default=os.environ.get("SLO_TIMEOUT", "10"),
    )
    parser.add_argument(
        "--latency-budget-ms",
        default=os.environ.get("SLO_LATENCY_BUDGET_MS", "500"),
    )
    parser.add_argument(
        "--samples",
        default=os.environ.get("SLO_LATENCY_SAMPLES", "5"),
    )
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


STATE_TO_EXIT = {
    "green": GREEN,
    "red": RED,
    "not_configured": NOT_CONFIGURED,
    "unreachable": UNREACHABLE,
}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    result = run(args)

    payload = asdict(result)
    if args.json:
        sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    else:
        sys.stdout.write(
            f"[{result.state}] {result.summary}\n"
            f"  backend_url: {result.backend_url}\n"
        )
        for ind in result.indicators:
            sys.stdout.write(
                f"  - {ind.name}: {ind.status} "
                f"(observed={ind.observed}, bound={ind.bound})"
                + (f" - {ind.detail}" if ind.detail else "")
                + "\n"
            )

    return STATE_TO_EXIT.get(result.state, UNREACHABLE)


if __name__ == "__main__":
    sys.exit(main())
