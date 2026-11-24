# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import asyncio
import ipaddress
import itertools
import json
import os
import time
import urllib
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


def maybe_wrap_ipv6_address(address: str) -> str:
    try:
        ipaddress.IPv6Address(address)
        return f"[{address}]"
    except ValueError:
        return address


def make_http_path(host: str, port: int) -> str:
    return f"http://{host}:{port}"


def prefiller_cycle(prefill_clients: list[Any]):
    while True:
        for prefill_client in prefill_clients:
            for i in range(prefill_client["dp_size"]):
                yield prefill_client, i


async def get_prefiller_info(prefill_clients: list, ready: asyncio.Event):
    for prefill_client in prefill_clients:
        while True:
            try:
                # Wait for prefill service to be ready
                response = await prefill_client["client"].get("/health")
                response.raise_for_status()
            except Exception:
                await asyncio.sleep(1)
                continue

            response = await prefill_client["client"].get(
                prefill_client["bootstrap_addr"] + "/query"
            )
            response.raise_for_status()
            data = response.json()
            break

        for dp_rank, dp_entry in data.items():
            prefill_client["dp_engine_id"][int(dp_rank)] = dp_entry["engine_id"]
        dp_size = len(data)
        prefill_client["dp_size"] = dp_size
        print(f"Inited prefiller {prefill_client['url']} with dp_size={dp_size}")

    ready.set()
    print("All prefiller instances are ready.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    """
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.ready = asyncio.Event()

    # Create prefill clients
    for i, (url, bootstrap_port) in enumerate(global_args.prefill):
        parsed_url = urllib.parse.urlparse(url)
        hostname = maybe_wrap_ipv6_address(parsed_url.hostname)
        app.state.prefill_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=url,
                    limits=httpx.Limits(
                        max_connections=None,
                        max_keepalive_connections=None,
                    ),
                ),
                "url": url,
                "bootstrap_addr": make_http_path(hostname, bootstrap_port or 8998),
                "dp_engine_id": {},
            }
        )

    # Create decode clients
    for i, url in enumerate(global_args.decode):
        parsed_url = urllib.parse.urlparse(url)
        hostname = maybe_wrap_ipv6_address(parsed_url.hostname)
        app.state.decode_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=url,
                    limits=httpx.Limits(
                        max_connections=None,
                        max_keepalive_connections=None,
                    ),
                ),
            }
        )

    asyncio.create_task(get_prefiller_info(app.state.prefill_clients, app.state.ready))

    # Initialize round-robin iterators.
    # A cycle over an EMPTY list makes next() raise StopIteration on every request: the proxy wedges
    # instead of failing cleanly (observed when one engine of the split is down). Require both roles.
    if not app.state.prefill_clients or not app.state.decode_clients:
        raise RuntimeError(
            f"disagg proxy needs at least one prefill and one decode client "
            f"(got prefills={len(app.state.prefill_clients)} decodes={len(app.state.decode_clients)})"
        )
    app.state.prefill_iterator = prefiller_cycle(app.state.prefill_clients)
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))

    print(
        f"Got {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients."
    )

    yield

    # Shutdown: Close all clients
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()

    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


# Update FastAPI app initialization to use lifespan
app = FastAPI(lifespan=lifespan)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8000)
    # Always use 127.0.0.1 as localhost binds to IPv6 which is blocked on CI
    parser.add_argument("--host", type=str, default="127.0.0.1")

    # For prefiller instances
    parser.add_argument(
        "--prefill",
        nargs="+",
        action="append",
        dest="prefill_raw",
        metavar=("URL", "bootstrap_port"),
        help=(
            "Prefill server URL and optional bootstrap port. "
            "Can be specified multiple times. "
            "Format: --prefill URL [BOOTSTRAP_PORT]. "
            "BOOTSTRAP_PORT can be a port number, "
            "'none', or omitted (defaults to none)."
        ),
    )

    # For decoder instances
    parser.add_argument(
        "--decode",
        nargs=1,
        action="append",
        dest="decode_raw",
        metavar=("URL",),
        help="Decode server URL. Can be specified multiple times.",
    )

    args = parser.parse_args()
    args.prefill = _parse_prefill_urls(args.prefill_raw)
    args.decode = _parse_decode_urls(args.decode_raw)

    return args


# From sglang router_args.py
def _parse_prefill_urls(prefill_list):
    """Parse prefill URLs from --prefill arguments.

    Format: --prefill URL [BOOTSTRAP_PORT]
    Example:
        --prefill http://prefill1:8080 9000  # With bootstrap port
        --prefill http://prefill2:8080 none  # Explicitly no bootstrap port
        --prefill http://prefill3:8080       # Defaults to no bootstrap port
    """
    if not prefill_list:
        return []

    prefill_urls = []
    for prefill_args in prefill_list:
        url = prefill_args[0]

        # Handle optional bootstrap port
        if len(prefill_args) >= 2:
            bootstrap_port_str = prefill_args[1]
            # Handle 'none' as None
            if bootstrap_port_str.lower() == "none":
                bootstrap_port = None
            else:
                try:
                    bootstrap_port = int(bootstrap_port_str)
                except ValueError as e:
                    raise ValueError(
                        f"Invalid bootstrap port: {bootstrap_port_str}. Must be a number or 'none'"  # noqa: E501
                    ) from e
        else:
            # No bootstrap port specified, default to None
            bootstrap_port = None

        prefill_urls.append((url, bootstrap_port))

    return prefill_urls


def _parse_decode_urls(decode_list):
    """Parse decode URLs from --decode arguments.

    Format: --decode URL
    Example: --decode http://decode1:8081 --decode http://decode2:8081
    """
    if not decode_list:
        return []

    # decode_list is a list of single-element lists due to nargs=1
    return [url[0] for url in decode_list]


def get_next_client(app, service_type: str):
    """
    Get the next client in round-robin fashion.

    Args:
        app: The FastAPI app instance
        service_type: Either 'prefill' or 'decode'

    Returns:
        The next client to use
    """
    if service_type == "prefill":
        if not app.state.prefill_clients:
            raise HTTPException(status_code=503, detail="no prefill clients available")
        return next(app.state.prefill_iterator)
    elif service_type == "decode":
        if not app.state.decode_clients:
            raise HTTPException(status_code=503, detail="no decode clients available")
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    else:
        raise ValueError(f"Unknown service type: {service_type}")


async def send_request_to_service(
    client_info: dict, dp_rank: int, endpoint: str, req_data: dict, request_id: str
):
    """
    Send a request to a service using a client from the pool.
    """
    req_data = req_data.copy()
    req_data["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": f"xfer-{request_id}",
    }
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        "X-data-parallel-rank": str(dp_rank),
    }

    response = await client_info["client"].post(
        endpoint, json=req_data, headers=headers
    )
    response.raise_for_status()

    # CRITICAL: Release connection back to pool
    await response.aclose()


def _log_prefill_failure(task) -> None:
    """Prefill is fire-and-forget; log instead of letting the task exception disappear."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        print(f"[proxy] prefill request failed: {type(exc).__name__}: {exc}")


async def open_decode_stream(
    prefill_client_info: dict,
    prefill_dp_rank: int,
    decode_client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
):
    """Open the decode stream BEFORE the proxy responds (vllm#62559, upstream's own shape).

    Uses AsyncClient.send(..., stream=True) and does NOT raise on a non-2xx: D's status, body and
    Content-Type are forwarded verbatim, and the upstream response is closed by the caller with
    `finally: await response.aclose()`.

    Returns (request, response). The caller owns the response and must aclose() it.
    """
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }
    payload = req_data.copy()
    payload["kv_transfer_params"] = {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_bootstrap_addr": prefill_client_info["bootstrap_addr"],
        "remote_engine_id": prefill_client_info["dp_engine_id"][prefill_dp_rank],
        "transfer_id": f"xfer-{request_id}",
    }
    request = decode_client_info["client"].build_request(
        "POST", endpoint, json=payload, headers=headers
    )
    response = await decode_client_info["client"].send(request, stream=True)
    return request, response


async def _handle_completions(api: str, request: Request):
    if not app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="Service Unavailable")

    try:
        req_data = await request.json()
        request_id = str(uuid.uuid4())

        # Get the next prefill client in round-robin fashion
        prefill_client_info, prefill_dp_rank = get_next_client(request.app, "prefill")

        # Send the prefill request (fire-and-forget: D blocks on the KV transfer).
        prefill_task = asyncio.create_task(
            send_request_to_service(
                prefill_client_info, prefill_dp_rank, api, req_data, request_id
            )
        )
        prefill_task.add_done_callback(_log_prefill_failure)

        decode_client_info = get_next_client(request.app, "decode")

        # Upstream's shape (vllm#62559): open D's stream before committing the downstream
        # response, then forward its real status, body and Content-Type.
        try:
            _request, upstream = await open_decode_stream(
                prefill_client_info,
                prefill_dp_rank,
                decode_client_info,
                api,
                req_data,
                request_id=request_id,
            )
        except httpx.HTTPError as exc:
            return Response(
                content=json.dumps({
                    "error": {
                        "message": f"decode unreachable: {type(exc).__name__}: {exc}",
                        "type": "upstream_unreachable",
                        "code": 502,
                    }
                }).encode(),
                status_code=502,
                media_type="application/json",
            )

        async def generate_stream():
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(
            generate_stream(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
        )

    except Exception as e:
        import sys
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        raise


_health_cache = {"ts": 0.0, "code": 200, "payload": {"status": "ok"}}
_HEALTH_TTL_S = 1.0
_HEALTH_PROBE_TIMEOUT_S = 2.0


async def _probe_role_health(client_info: dict):
    """One role's own /health, as a short string: '200' or the exception class."""
    try:
        response = await client_info["client"].get(
            "/health", timeout=_HEALTH_PROBE_TIMEOUT_S
        )
        return str(response.status_code)
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__


@app.get("/ping")
async def ping():
    """Liveness only — mirrors vLLM's own `/ping`: 200 while this process is up.

    `/health` is readiness (both roles reachable); `/ping` answers even when they are not,
    so a caller can tell "proxy dead" from "proxy alive, split not ready".
    """
    return {"status": "ok"}


@app.get("/health")
async def health():
    """Aggregate health — 503 unless BOTH roles are reachable and the proxy is ready.

    The upstream example has no health route at all; the fork added one that always said "ok".
    That is what let a dead prefill engine read as healthy for hours (2026-11-07). This probes
    each role's own /health, so a half-dead split reports 503.

    Cached for _HEALTH_TTL_S so a fast poller cannot stampede the engines.
    """
    now = time.monotonic()
    if now - _health_cache["ts"] < _HEALTH_TTL_S:
        return JSONResponse(status_code=_health_cache["code"], content=_health_cache["payload"])

    detail = {}
    ok = True
    roles_ok = {}

    if not app.state.ready.is_set():
        ok = False
        detail["ready"] = False
    else:
        detail["ready"] = True

    for role, clients in (
        ("prefill", app.state.prefill_clients),
        ("decode", app.state.decode_clients),
    ):
        results = await asyncio.gather(*[_probe_role_health(c) for c in clients]) if clients else []
        role_ok = bool(results) and all(r == "200" for r in results)
        detail[role] = {"count": len(clients), "results": results, "ok": role_ok}
        roles_ok[role] = role_ok
        ok = ok and role_ok

    payload = {"status": "ok" if ok else "unavailable", **detail}

    # llama-dev's checkEndpoint contract: a non-200 body carrying {"progress": 0..1,
    # "message": ...} is rendered as loading progress in its UI. Boot here is ~210 s, so this
    # is the difference between a blank model card and a visible one.
    if not ok and not app.state.ready.is_set():
        prefill_ok = roles_ok.get("prefill", False)
        decode_ok = roles_ok.get("decode", False)
        if prefill_ok and decode_ok:
            progress, message = 0.9, "roles healthy, proxy finishing startup"
        elif prefill_ok:
            progress, message = 0.6, "prefill ready, waiting for decode"
        elif decode_ok:
            progress, message = 0.5, "decode ready, waiting for prefill"
        else:
            progress, message = 0.2, "waiting for prefill and decode"
        payload["progress"] = progress
        payload["message"] = message

    code = 200 if ok else 503
    _health_cache.update(ts=now, code=code, payload=payload)
    return JSONResponse(status_code=code, content=payload)


@app.get("/health/deep")
async def health_deep(model: str | None = None):
    """End-to-end check: a real 1-token prefill→transfer→decode completion.

    NOT for pollers — it allocates KV and moves a transfer. Use it in the boot gate
    (`?model=<served model id>`) and when a human wants to know the split actually works.
    """
    if not model:
        raise HTTPException(status_code=400, detail="pass ?model=<served model id>")
    if not app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="not ready")
    if not app.state.prefill_clients or not app.state.decode_clients:
        raise HTTPException(status_code=503, detail="missing prefill or decode client")

    request_id = str(uuid.uuid4())
    prefill_client_info, prefill_dp_rank = get_next_client(app, "prefill")
    decode_client_info = get_next_client(app, "decode")
    req_data = {
        "model": model,
        "prompt": "hi",
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
    }

    try:
        # Prefill must be IN FLIGHT, not awaited, before D is opened: the KV transfer happens
        # while both sides are live. Awaiting P to completion first makes D wait for a transfer
        # that has already been missed (observed as a hang). This mirrors _handle_completions.
        prefill_task = asyncio.create_task(
            send_request_to_service(
                prefill_client_info, prefill_dp_rank, "/v1/completions", req_data, request_id
            )
        )
        prefill_task.add_done_callback(_log_prefill_failure)
        _request, upstream = await open_decode_stream(
            prefill_client_info,
            prefill_dp_rank,
            decode_client_info,
            "/v1/completions",
            req_data,
            request_id=request_id,
        )
    except httpx.HTTPError as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable",
                     "error": f"{type(exc).__name__}: {exc}"},
        )

    try:
        body = await upstream.aread()
    finally:
        await upstream.aclose()

    ok = upstream.status_code == 200 and bool(body)
    return JSONResponse(
        status_code=200 if ok else 503,
        content={
            "status": "ok" if ok else "unavailable",
            "upstream_status": upstream.status_code,
            "bytes": len(body),
        },
    )


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/v1/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/v1/chat/completions", request)


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
