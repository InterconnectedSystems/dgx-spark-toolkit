#!/usr/bin/env python3
"""TLS, listener-isolation, RBAC, and streaming-cancellation verification suite for private LAN Open WebUI + Caddy.

Never stores or prints credentials, cookies, tokens, or chat prompts in output.
Usage:
  python3 diagnostics/verify-lan.py --url https://chat.local --lan-ip 192.168.1.50 --ca ./caddy-root.crt --public-checks
  python3 diagnostics/verify-lan.py --url https://chat.local --lan-ip 192.168.1.50 --ca ./caddy-root.crt --full
"""
import argparse
import concurrent.futures
import getpass
import http.cookiejar
import json
import os
import re
import secrets
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path


def _load_cluster_env() -> None:
    env_path = os.path.expanduser(os.environ.get("SPARK_CLUSTER_ENV", "~/.config/dgx-spark-toolkit/cluster.env"))
    try:
        raw_lines = Path(env_path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    parsed: dict[str, str] = {}
    for line in raw_lines:
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        if s.startswith("export "):
            s = s[7:].strip()
        k, v = s.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            continue
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            q = v[0]
            v = v[1:-1]
            if q == "'":
                parsed[k] = v
                continue
        v = re.sub(
            r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: os.environ.get(m.group(1) or m.group(2), parsed.get(m.group(1) or m.group(2), m.group(0))),
            v,
        )
        parsed[k] = v
    for k, v in parsed.items():
        if k not in os.environ:
            os.environ[k] = v


_load_cluster_env()

BASE_URL = os.environ.get("SPARK_WEBUI_URL", "https://chat.local").rstrip("/")
EXPECTED_LAN_IP = os.environ.get("SPARK_LAN_IP", "")
EXPECTED_DAC_IP = os.environ.get("SPARK_NODE1_DAC_IP", "10.77.0.1")
GATEWAY_PORT = str(os.environ.get("GATEWAY_PORT", "4000")).strip() or "4000"
BACKEND_PORT = str(os.environ.get("VLLM_PORT", "8000")).strip() or "8000"
DEFAULT_CA = Path(os.environ.get("SPARK_CA_CERT", "/var/lib/caddy/.local/share/caddy/pki/authorities/local/root.crt"))
LOG_LINES: list[str] = []


def log(msg: str):
    print(msg)
    LOG_LINES.append(msg)


def make_opener(ca_path: Path):
    ctx = ssl.create_default_context(cafile=str(ca_path))
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ctx),
        urllib.request.HTTPCookieProcessor(jar),
    ), jar


def req_json(opener, method: str, path: str, body=None, token: str | None = None, timeout: int = 60):
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(BASE_URL + path, data=data, headers=headers, method=method)
    try:
        with opener.open(request, timeout=timeout) as resp:
            raw = resp.read()
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
            return resp.status, parsed
    except urllib.error.HTTPError as err:
        raw = err.read()
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            parsed = {"raw": raw[:200].decode("utf-8", errors="replace")}
        return err.code, parsed


def signin(ca_path: Path, email: str, password: str):
    opener, jar = make_opener(ca_path)
    status, data = req_json(
        opener,
        "POST",
        "/api/v1/auths/signin",
        {"email": email, "password": password},
    )
    if status != 200:
        detail = data.get("detail") if isinstance(data, dict) else ""
        raise RuntimeError(f"Sign-in failed with HTTP {status}" + (f": {detail}" if detail else ""))
    token = data.get("token")
    role = data.get("role", "unknown")
    return opener, jar, token, role


def check_listeners():
    out = subprocess.check_output(["ss", "-H", "-ltn"], text=True)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    listeners = {}
    check_ports = ("80", "443", "3000", GATEWAY_PORT, BACKEND_PORT, "29500", "29501")
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 4:
            addr = parts[3]
            for port in check_ports:
                if addr.endswith(":" + port):
                    listeners.setdefault(port, []).append(addr)

    if listeners.get("80"):
        raise AssertionError(f"Unexpected port 80 listener: {listeners['80']}")
    if EXPECTED_LAN_IP and listeners.get("443") != [f"{EXPECTED_LAN_IP}:443"]:
        raise AssertionError(f"Expected only {EXPECTED_LAN_IP}:443, got {listeners.get('443')}")
    if listeners.get("3000") != ["127.0.0.1:3000"]:
        raise AssertionError(f"Expected only 127.0.0.1:3000, got {listeners.get('3000')}")
    if listeners.get(GATEWAY_PORT) and listeners.get(GATEWAY_PORT) != [f"127.0.0.1:{GATEWAY_PORT}"]:
        raise AssertionError(f"Expected only 127.0.0.1:{GATEWAY_PORT}, got {listeners.get(GATEWAY_PORT)}")
    if listeners.get(BACKEND_PORT) and listeners.get(BACKEND_PORT) != [f"127.0.0.1:{BACKEND_PORT}"]:
        raise AssertionError(f"Expected only 127.0.0.1:{BACKEND_PORT}, got {listeners.get(BACKEND_PORT)}")
    if listeners.get("29500") and listeners.get("29500") != [f"{EXPECTED_DAC_IP}:29500"]:
        raise AssertionError(f"Expected only {EXPECTED_DAC_IP}:29500, got {listeners.get('29500')}")
    if listeners.get("29501") and listeners.get("29501") not in ([f"{EXPECTED_DAC_IP}:29501"], ["*:29501"]):
        raise AssertionError(f"Unexpected 29501 listener: {listeners.get('29501')}")
    log(f"PASS network listeners: {listeners}")


def run_public_checks(ca_path: Path):
    if not ca_path.is_file():
        raise SystemExit(f"ERROR: CA certificate not found: {ca_path}")
    check_listeners()

    opener, _ = make_opener(ca_path)
    # 1. Strict HTTPS GET /
    with opener.open(BASE_URL + "/", timeout=15) as r:
        if r.status != 200:
            raise AssertionError(f"GET / returned {r.status}")
    log(f"PASS strict TLS handshake to {BASE_URL}/")

    # 2. Config check: signup disabled
    st, cfg = req_json(opener, "GET", "/api/config")
    if st != 200:
        raise AssertionError(f"GET /api/config returned {st}")
    signup_enabled = cfg.get("features", {}).get("enable_signup")
    if signup_enabled is not False:
        raise AssertionError(f"Expected enable_signup=False, got {signup_enabled!r}")
    log("PASS /api/config reports enable_signup=False")

    # 3. Logged-out signup attempt must fail
    st_up, _ = req_json(
        opener,
        "POST",
        "/api/v1/auths/signup",
        {
            "name": "Unauthorized Test",
            "email": f"unauth-{secrets.token_hex(4)}@example.invalid",
            "password": secrets.token_urlsafe(16),
        },
    )
    if st_up not in (400, 401, 403):
        raise AssertionError(f"Expected signup rejection (400/401/403), got {st_up}")
    log(f"PASS logged-out signup rejected (HTTP {st_up})")

    # 4. Logged-out chat & history must fail
    st_chats, _ = req_json(opener, "GET", "/api/v1/chats/")
    if st_chats not in (401, 403):
        raise AssertionError(f"Expected unauthenticated /api/v1/chats/ rejection, got {st_chats}")
    st_comp, _ = req_json(
        opener,
        "POST",
        "/api/chat/completions",
        {"model": "DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": "hi"}]},
    )
    if st_comp not in (401, 403):
        raise AssertionError(f"Expected unauthenticated chat completion rejection, got {st_comp}")
    log(f"PASS logged-out chats ({st_chats}) and completions ({st_comp}) rejected")


def stream_chat(opener, token: str | None, model: str, prompt: str, cancel_early: bool = False):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0,
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        BASE_URL + "/api/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    first_tok_t = None
    chunks = []
    stream_events = 0
    done = False
    with opener.open(req, timeout=180) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if txt or reasoning:
                    if first_tok_t is None:
                        first_tok_t = time.monotonic() - t0
                    stream_events += 1
                    if txt:
                        chunks.append(txt)
                    if cancel_early and stream_events >= 5:
                        return {
                            "cancelled": True,
                            "first_token_s": round(first_tok_t, 2),
                            "chunks": stream_events,
                        }
    return {
        "cancelled": False,
        "done": done,
        "first_token_s": round(first_tok_t, 2) if first_tok_t is not None else None,
        "total_s": round(time.monotonic() - t0, 2),
        "text": "".join(chunks).strip(),
    }


def create_saved_chat(opener, token: str | None, title: str, phrase: str):
    st, data = req_json(
        opener,
        "POST",
        "/api/v1/chats/new",
        {
            "chat": {
                "title": title,
                "messages": [{"role": "user", "content": phrase}],
            }
        },
        token=token,
    )
    if st != 200 or not data.get("id"):
        raise AssertionError(f"Failed to create chat record (HTTP {st})")
    return data["id"]


def run_full_checks(ca_path: Path):
    run_public_checks(ca_path)

    print("\nEnter credentials for two separate standard user accounts (hidden passwords; never saved).")
    u1_email = input("Standard User A email: ").strip()
    u1_pw = getpass.getpass("Standard User A password: ")
    u2_email = input("Standard User B email: ").strip()
    u2_pw = getpass.getpass("Standard User B password: ")

    op1, _, tok1, role1 = signin(ca_path, u1_email, u1_pw)
    op2, _, tok2, role2 = signin(ca_path, u2_email, u2_pw)
    log(f"PASS User A signed in (role={role1}); User B signed in (role={role2})")

    if role1 == "admin" or role2 == "admin":
        raise AssertionError("Both test accounts must be non-admin standard users!")

    # Restricted RBAC checks
    for label, op, tok in [("User A", op1, tok1), ("User B", op2, tok2)]:
        st_u, _ = req_json(op, "GET", "/api/v1/users/", token=tok)
        if st_u not in (401, 403):
            raise AssertionError(f"{label} unexpectedly accessed /api/v1/users/ (HTTP {st_u})")
        st_c, _ = req_json(op, "GET", "/api/v1/configs/export", token=tok)
        if st_c not in (401, 403):
            raise AssertionError(f"{label} unexpectedly accessed /api/v1/configs/export (HTTP {st_c})")
    log("PASS RBAC restriction: standard users denied admin endpoints")

    # Model visibility check
    st_m, mdata = req_json(op1, "GET", "/api/models", token=tok1)
    if st_m != 200:
        raise AssertionError(f"User A GET /api/models failed (HTTP {st_m})")
    models = [m.get("id") for m in mdata.get("data", []) if m.get("id")]
    if not models:
        raise AssertionError("User A sees no approved models! Grant group read access to the model profile.")
    model_id = models[0]
    log(f"PASS User A sees approved model(s): {models}")

    # Two-user history isolation check
    phrase_a = f"ISOLATION-ALPHA-{secrets.token_hex(6)}"
    phrase_b = f"ISOLATION-BETA-{secrets.token_hex(6)}"
    chat_a = create_saved_chat(op1, tok1, "Isolation Test A", phrase_a)
    chat_b = create_saved_chat(op2, tok2, "Isolation Test B", phrase_b)

    st_la, list_a = req_json(op1, "GET", "/api/v1/chats/", token=tok1)
    st_lb, list_b = req_json(op2, "GET", "/api/v1/chats/", token=tok2)
    if st_la != 200 or st_lb != 200:
        raise AssertionError("Failed listing user chats")
    if phrase_b in json.dumps(list_a) or chat_b in json.dumps(list_a):
        raise AssertionError("PRIVACY FAILURE: User A saw User B's chat in listing!")
    if phrase_a in json.dumps(list_b) or chat_a in json.dumps(list_b):
        raise AssertionError("PRIVACY FAILURE: User B saw User A's chat in listing!")

    # Direct cross-user chat ID fetch must fail
    st_xa, _ = req_json(op1, "GET", f"/api/v1/chats/{chat_b}", token=tok1)
    st_xb, _ = req_json(op2, "GET", f"/api/v1/chats/{chat_a}", token=tok2)
    if st_xa not in (401, 403, 404) or st_xb not in (401, 403, 404):
        raise AssertionError(f"PRIVACY FAILURE: cross-user chat fetch returned {st_xa}, {st_xb}")
    log(f"PASS two-user isolation (cross-user fetches denied: HTTP {st_xa}, {st_xb})")

    # Clean up synthetic isolation chats
    req_json(op1, "DELETE", f"/api/v1/chats/{chat_a}", token=tok1)
    req_json(op2, "DELETE", f"/api/v1/chats/{chat_b}", token=tok2)

    # Streamed chat + early cancel + follow-up check
    r1 = stream_chat(op1, tok1, model_id, "Reply with only the digits of 6 * 7.")
    if not r1.get("done") or "42" not in r1.get("text", ""):
        raise AssertionError(f"User A streamed chat failed: {r1}")
    log(f"PASS User A streamed reply (first_token={r1['first_token_s']}s, total={r1['total_s']}s)")

    rc = stream_chat(op2, tok2, model_id, "List numbers 1 through 300, one per line.", cancel_early=True)
    if not rc.get("cancelled"):
        raise AssertionError(f"Expected early stream cancel, got: {rc}")
    time.sleep(2)
    r2 = stream_chat(op2, tok2, model_id, "Reply with only the digits of 120 + 3.")
    if not r2.get("done") or "123" not in r2.get("text", ""):
        raise AssertionError(f"Follow-up after cancel failed: {r2}")
    log(f"PASS streaming cancel freed slot and follow-up succeeded (first_token={r2['first_token_s']}s)")

    # Overlapping concurrent request test on one-slot backend
    def run_req(op, tok, prompt):
        try:
            return ("ok", stream_chat(op, tok, model_id, prompt))
        except urllib.error.HTTPError as e:
            return (f"http_{e.code}", e.read()[:200].decode("utf-8", errors="replace"))
        except Exception as e:
            return ("err", str(e))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(run_req, op1, tok1, "Count from 1 to 20 separated by spaces.")
        time.sleep(0.5)
        fb = pool.submit(run_req, op2, tok2, "Reply with only the word READY.")
        ra, rb = fa.result(), fb.result()
    log(f"Observed overlapping two-user one-slot test: userA={ra[0]} userB={rb[0]}")
    log("PASS all automated Step 5 privacy, RBAC, streaming, and cancellation checks.")


def main():
    global BASE_URL, EXPECTED_LAN_IP, EXPECTED_DAC_IP
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=BASE_URL, help="HTTPS WebUI URL (e.g. https://chat.local)")
    p.add_argument("--lan-ip", default=EXPECTED_LAN_IP, help="Expected LAN IP bound to :443 (optional)")
    p.add_argument("--dac-ip", default=EXPECTED_DAC_IP, help="Expected private DAC IP for TP master port")
    p.add_argument("--ca", type=Path, default=DEFAULT_CA)
    p.add_argument("--public-checks", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--evidence", type=Path, default=None, help="Write sanitized evidence output to file")
    args = p.parse_args()
    BASE_URL = args.url.rstrip("/")
    EXPECTED_LAN_IP = args.lan_ip.strip()
    EXPECTED_DAC_IP = args.dac_ip.strip()
    if not args.public_checks and not args.full:
        p.error("Specify --public-checks or --full")
    LOG_LINES.append("# LAN Step 5 — Verification Evidence (Sanitized)")
    LOG_LINES.append(f"Timestamp: {datetime.now().astimezone().isoformat(timespec='seconds')}")
    LOG_LINES.append(f"Mode: {'full' if args.full else 'public-checks'}")
    if args.full:
        run_full_checks(args.ca)
    else:
        run_public_checks(args.ca)
    if args.evidence:
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text("\n".join(LOG_LINES) + "\n", encoding="utf-8")
        print(f"Wrote sanitized evidence to {args.evidence}")


if __name__ == "__main__":
    main()
