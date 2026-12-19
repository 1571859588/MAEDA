"""Minimal stdlib LLM client for MAEDA-J.

Talks to an Anthropic-compatible /v1/messages endpoint through the no-auth
experiment relay (127.0.0.1:18865 -> the site glm proxy). Stdlib only
(urllib + ssl) so the task venv needs no extra dependencies.

Environment:
  MAEDA_LLM_BASE_URL  base url, default http://127.0.0.1:18865 (the relay;
                      the relay injects the site credentials, so sandboxed
                      task runtimes need no secrets in their environment)
  ANTHROPIC_AUTH_TOKEN optional direct token (used only for https upstreams)
  MAEDA_MODEL         model id, default glm-5.3-mb
  MAEDA_CACHE_DIR     prompt/response cache dir, default /tmp/maeda_j_cache
  MAEDA_MAX_WORKERS   concurrent request pool, default 16
"""

import concurrent.futures
import hashlib
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("MAEDA_LLM_BASE_URL", "http://127.0.0.1:18865")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
MODEL = os.environ.get("MAEDA_MODEL", "glm-5.3-mb")
CACHE_DIR = os.environ.get("MAEDA_CACHE_DIR", "/tmp/maeda_j_cache")
MAX_WORKERS = int(os.environ.get("MAEDA_MAX_WORKERS", "16"))
TIMEOUT = int(os.environ.get("MAEDA_TIMEOUT", "300"))
# cache format version: bump to invalidate old poisoned entries
CACHE_VERSION = "v2"

_CACHE_LOCK = threading.Lock()
_CACHE_HITS = {"n": 0}
_CALLS = {"n": 0}


def _ssl_context():
    if BASE_URL.startswith("http://"):
        return None
    ctx = ssl.create_default_context()
    for ca in ("/opt/llm-san-ca.pem",
               os.path.expanduser("~/.llm-san/ca.cert.pem")):
        if os.path.exists(ca):
            try:
                ctx.load_verify_locations(ca)
                return ctx
            except ssl.SSLError:
                pass
    return ctx


def _cache_key(payload):
    blob = CACHE_VERSION + "|" + MODEL + "|" + json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _request(payload):
    body = json.dumps(payload).encode("utf-8")
    headers = {"content-type": "application/json"}
    if BASE_URL.startswith("https://"):
        headers.update({"x-api-key": TOKEN, "authorization": "Bearer " + TOKEN})
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                BASE_URL.rstrip("/") + "/v1/messages",
                data=body,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, context=_ssl_context(), timeout=TIMEOUT) as r:
                resp = json.load(r)
            text = "".join(
                blk.get("text", "") for blk in resp.get("content", [])
                if blk.get("type") == "text"
            ).strip()
            return text
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after retries: {last_err}")


def call_llm(messages, system=None, max_tokens=8192, temperature=0.0, seed=20261217):
    """One chat completion; returns the concatenated text blocks (skips thinking).

    Thinking-style models can burn the whole budget on reasoning and return an
    empty text block; in that case retry with a doubled budget before failing.
    """
    def _payload(mt):
        p = {
            "model": MODEL,
            "max_tokens": mt,
            "temperature": temperature,
            "messages": messages,
        }
        if seed is not None:
            p["seed"] = seed
        if system:
            p["system"] = system
        return p

    payload = _payload(max_tokens)

    key = _cache_key(payload)
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, key + ".json")
    with _CACHE_LOCK:
        if os.path.exists(cache_path):
            try:
                cached = json.load(open(cache_path))
                if cached.get("text"):
                    _CACHE_HITS["n"] += 1
                    return cached["text"]
            except Exception:
                pass

    text = _request(payload)
    if not text and max_tokens < 16384:
        # thinking exhausted the budget: retry with more room
        text = _request(_payload(max(16384, max_tokens * 2)))
    if not text:
        raise RuntimeError("model returned no text content (thinking budget exhausted?)")

    with _CACHE_LOCK:
        _CALLS["n"] += 1
        with open(cache_path, "w") as f:
            json.dump({"text": text, "model": MODEL}, f)
    return text


def map_concurrent(fn, items):
    """Run fn over items on a thread pool; returns results in order."""
    if not items:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        return list(ex.map(fn, items))


def stats():
    return {"llm_calls": _CALLS["n"], "llm_cache_hits": _CACHE_HITS["n"]}


def _balanced_candidates(text, opener, closer):
    out = []
    start = 0
    while True:
        start = text.find(opener, start)
        if start == -1:
            return out
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    out.append(text[start:i + 1])
                    start = i + 1
                    break
        else:
            return out
    return out


def extract_json(text):
    """Extract a JSON object from a model reply.

    Prefers the LAST balanced object (models often lead with prose or echo the
    input JSON first); falls back to arrays.
    """
    text = text.strip()
    objs = _balanced_candidates(text, "{", "}")
    for cand in reversed(objs):
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except Exception:
            continue
    for cand in reversed(_balanced_candidates(text, "[", "]")):
        try:
            return json.loads(cand)
        except Exception:
            continue
    raise ValueError("no JSON object found in model reply")
