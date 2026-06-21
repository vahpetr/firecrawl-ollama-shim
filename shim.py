#!/usr/bin/env python3
"""
firecrawl-ollama-shim — a tiny OpenAI-compatible proxy that makes Firecrawl's
self-hosted `json`/`extract` work with Ollama (Cloud or local).

Background
----------
Firecrawl's extract uses the Vercel AI SDK, which talks to OpenAI's *Responses
API* (`/v1/responses`) and to *Chat Completions* with strict `json_schema`
structured output. Ollama does not implement `/v1/responses` and does not
enforce `json_schema` on `/v1/chat/completions`, so self-hosted extract silently
returns `null`. See firecrawl/firecrawl issues #2491 (closed "not planned"),
#1294, #1656, #1256.

Ollama does handle forced tool-calling reliably. This shim sits between Firecrawl
and Ollama (at Firecrawl's `OPENAI_BASE_URL`) and rewrites the requests:

  * /v1/responses with text.format=json_schema -> chat completions with a single
    forced tool call, then a rebuilt Responses-API result.
  * /v1/chat/completions with response_format=json_schema -> forced tool call,
    with the tool arguments surfaced as message.content (what the SDK parses).
  * /v1/chat/completions in "tool mode" (tools + tool_choice auto) -> force
    tool_choice=required so the model actually calls the tool.
  * everything else -> transparent proxy (streaming included).

The client's Authorization header is forwarded unchanged; the shim stores no
credentials. It is an external workaround, not a fix to Firecrawl itself, and it
only helps when the model can do reliable tool calls (verified with gemma4:31b
and qwen3-coder:480b on Ollama Cloud).

Config (env):
  OLLAMA_UPSTREAM   upstream base URL (default https://ollama.com;
                    for local Ollama use e.g. http://host.docker.internal:11434)
  PORT              listen port (default 8080)
  DEBUG_RESPONSES   if set, logs request bodies for debugging (may include
                    prompts/schemas; never logs the Authorization header)
"""
import json, os, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("OLLAMA_UPSTREAM", "https://ollama.com").rstrip("/")
PORT = int(os.environ.get("PORT", "8080"))
DEBUG = bool(os.environ.get("DEBUG_RESPONSES"))
HOPBYHOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer",
            "proxy-authorization", "proxy-authenticate", "upgrade", "host", "content-length"}


def _fwd_headers(headers):
    return {k: v for k, v in headers.items() if k.lower() not in HOPBYHOP}


def _input_to_messages(payload):
    """Responses-API `input` (+ `instructions`) -> chat messages."""
    msgs = []
    if payload.get("instructions"):
        msgs.append({"role": "system", "content": payload["instructions"]})
    inp = payload.get("input")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
        return msgs
    for item in (inp or []):
        if not isinstance(item, dict):
            msgs.append({"role": "user", "content": str(item)})
            continue
        role = item.get("role", "user")
        content = item.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "".join(
                (p.get("text") or p.get("input_text") or "") if isinstance(p, dict) else str(p)
                for p in content)
        else:
            text = ""
        msgs.append({"role": role, "content": text})
    return msgs


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    # ---- helpers ---------------------------------------------------------
    def _read_body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return self.rfile.read(n) if n else b""

    def _send_json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _err(self, code, msg):
        self._send_json({"error": {"message": msg, "type": "shim_error"}}, code)

    def _upstream(self, path, payload):
        hdrs = _fwd_headers(self.headers)
        hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(UPSTREAM + path, data=json.dumps(payload).encode(),
                                     headers=hdrs, method="POST")
        return json.loads(urllib.request.urlopen(req, timeout=300).read())

    def _passthrough(self, body):
        req = urllib.request.Request(UPSTREAM + self.path, data=body or None,
                                     headers=_fwd_headers(self.headers), method=self.command)
        try:
            up = urllib.request.urlopen(req, timeout=300)
        except urllib.error.HTTPError as e:
            data = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        except Exception as e:
            return self._err(502, f"upstream error: {e}")
        self.send_response(up.status)
        ctype = up.headers.get("Content-Type", "application/json")
        self.send_header("Content-Type", ctype)
        if "text/event-stream" in ctype:
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = up.read(1024)
                if not chunk:
                    break
                self.wfile.write(chunk); self.wfile.flush()
        else:
            data = up.read()
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    @staticmethod
    def _args_from_toolcall(resp):
        try:
            tcs = resp["choices"][0]["message"].get("tool_calls") or []
            if tcs:
                a = tcs[0]["function"]["arguments"]
                return a if isinstance(a, str) else json.dumps(a)
            return resp["choices"][0]["message"].get("content") or ""
        except Exception:
            return ""

    # ---- routes ----------------------------------------------------------
    def do_GET(self):
        if self.path.rstrip("/") == "/healthz":
            return self._send_json({"status": "ok", "upstream": UPSTREAM})
        self._passthrough(b"")

    def do_POST(self):
        body = self._read_body()
        try:
            payload = json.loads(body) if body else {}
        except Exception:
            return self._passthrough(body)
        if "/responses" in self.path:
            return self._handle_responses(payload, body)
        if "/chat/completions" in self.path:
            return self._handle_chat(payload, body)
        return self._passthrough(body)

    def _handle_responses(self, payload, body):
        if DEBUG:
            print("=== /responses body ===\n" + body.decode("utf8", "ignore")[:2000] + "\n=== end ===", flush=True)
        fmt = ((payload.get("text") or {}).get("format")) or {}
        schema = fmt.get("schema")
        name = fmt.get("name") or "response"
        is_schema = fmt.get("type") == "json_schema" and schema is not None
        print(f"POST /responses schema={is_schema} -> {'RESP->TOOL' if is_schema else 'passthrough'}", flush=True)
        if not is_schema:
            return self._passthrough(body)

        chat = {
            "model": payload.get("model"),
            "messages": _input_to_messages(payload),
            "tools": [{"type": "function", "function": {
                "name": name, "description": "Return the structured result as arguments.",
                "parameters": schema}}],
            "tool_choice": "required",
            "stream": False,
        }
        for src, dst in (("temperature", "temperature"), ("top_p", "top_p"),
                         ("max_output_tokens", "max_tokens")):
            if payload.get(src) is not None:
                chat[dst] = payload[src]
        try:
            resp = self._upstream("/v1/chat/completions", chat)
        except urllib.error.HTTPError as e:
            return self._err(e.code, e.read().decode("utf8", "ignore")[:500])
        except Exception as e:
            return self._err(502, f"upstream error: {e}")

        text = self._args_from_toolcall(resp)
        usage = resp.get("usage") or {}
        self._send_json({
            "id": resp.get("id", "resp_shim"),
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": resp.get("model", payload.get("model")),
            "output": [{
                "type": "message", "id": "msg_shim", "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }],
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
        })

    def _handle_chat(self, payload, body):
        rf = payload.get("response_format") or {}
        tools = payload.get("tools") or []
        tc = payload.get("tool_choice")
        is_schema = isinstance(rf, dict) and rf.get("type") == "json_schema"
        is_toolmode = bool(tools) and tc in (None, "auto") and not is_schema
        print(f"POST /chat/completions schema={is_schema} tools={len(tools)} tool_choice={tc} "
              f"-> {'SCHEMA->TOOL' if is_schema else ('FORCE-TOOL' if is_toolmode else 'passthrough')}", flush=True)
        if not (is_schema or is_toolmode):
            return self._passthrough(body)

        out = dict(payload)
        out["stream"] = False
        if is_schema:
            js = rf.get("json_schema") or {}
            out.pop("response_format", None)
            out["tools"] = [{"type": "function", "function": {
                "name": js.get("name") or "extract",
                "description": "Return the extracted data as structured arguments.",
                "parameters": js.get("schema") or {"type": "object"}}}]
        out["tool_choice"] = "required"
        try:
            resp = self._upstream("/v1/chat/completions", out)
        except urllib.error.HTTPError as e:
            return self._err(e.code, e.read().decode("utf8", "ignore")[:500])
        except Exception as e:
            return self._err(502, f"upstream error: {e}")

        if is_schema:
            try:
                tcs = resp["choices"][0]["message"].get("tool_calls") or []
                if tcs:
                    a = tcs[0]["function"]["arguments"]
                    resp["choices"][0]["message"] = {"role": "assistant",
                                                     "content": a if isinstance(a, str) else json.dumps(a)}
                    resp["choices"][0]["finish_reason"] = "stop"
            except Exception:
                pass
        self._send_json(resp)


if __name__ == "__main__":
    print(f"firecrawl-ollama-shim listening on :{PORT} -> {UPSTREAM}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
