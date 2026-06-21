# firecrawl-ollama-shim

A tiny OpenAI-compatible proxy that makes **self-hosted [Firecrawl](https://github.com/firecrawl/firecrawl)'s
`json` / `extract` work with [Ollama](https://ollama.com)** (Cloud or local).

It is a single ~250-line standard-library Python script — no dependencies.

## The problem

Firecrawl's structured extraction uses the Vercel AI SDK, which talks to OpenAI's
**Responses API** (`/v1/responses`) and to **Chat Completions with strict
`json_schema`** structured output. Ollama:

- does **not** implement `/v1/responses`, and
- does **not** enforce `json_schema` on `/v1/chat/completions` (it returns prose).

So a self-hosted Firecrawl pointed at Ollama returns `success: true` but
`json: null` for extraction — silently. This is reported in several issues, e.g.
[#2491](https://github.com/firecrawl/firecrawl/issues/2491) (closed as *not planned*),
[#1294](https://github.com/firecrawl/firecrawl/issues/1294),
[#1656](https://github.com/firecrawl/firecrawl/issues/1656),
[#1256](https://github.com/firecrawl/firecrawl/issues/1256).

Ollama *does* handle **forced tool-calling** reliably — which is enough to
reconstruct the structured output Firecrawl expects.

## "But SELF_HOST.md says Ollama is supported?"

It does list Ollama under AI features — but marks it **Experimental**, and the
example targets a **local** Ollama (`http://localhost:11434/api`). For
*extraction* specifically it doesn't hold up, for three independent reasons:

1. **Extract is hardwired to the OpenAI provider.** The extraction code paths call
   `getModel(..., "openai")`, so they go through the OpenAI **Responses API** +
   strict **`json_schema`** regardless of `OLLAMA_BASE_URL`.
2. **Ollama doesn't satisfy that contract** — no `/v1/responses`, and
   `json_schema` isn't enforced on `/v1/chat/completions` → you get
   `success: true` with `json: null`.
3. **The native `OLLAMA_BASE_URL` provider has no auth header** (it's created with
   `baseURL` only), so it can't authenticate to **Ollama Cloud** (Bearer token) —
   that path is local-only.

This matches the reports closed as *not planned* / *won't fix*
([#2491](https://github.com/firecrawl/firecrawl/issues/2491)) and others
([#1294](https://github.com/firecrawl/firecrawl/issues/1294),
[#1656](https://github.com/firecrawl/firecrawl/issues/1656)). The shim works
around all three.

## What the shim does

It sits between Firecrawl and Ollama (at Firecrawl's `OPENAI_BASE_URL`) and
rewrites requests on the fly:

| Incoming from Firecrawl | Rewritten to |
| --- | --- |
| `/v1/responses` with `text.format = json_schema` | chat completions with a single **forced tool call**, then a rebuilt Responses-API result |
| `/v1/chat/completions` with `response_format = json_schema` | a forced tool call; tool arguments surfaced as `message.content` |
| `/v1/chat/completions` in *tool mode* (`tools` + `tool_choice: auto`) | `tool_choice: required`, so the model actually calls the tool |
| anything else | transparent proxy (streaming included) |

The client's `Authorization` header is **forwarded unchanged**; the shim stores
no credentials.

## Scope / honesty

- This is an **external workaround**, not a fix to Firecrawl itself, and it is
  not affiliated with Firecrawl or Ollama.
- It only helps when the model can do **reliable tool calls**. Verified with
  `gemma4:31b` and `qwen3-coder:480b` on Ollama Cloud. Very small/weak local
  models that can't tool-call well won't be rescued by this.
- Embeddings (used by Firecrawl's multi-page `/extract` reranker) are out of
  scope — single-page `/v2/scrape` json extraction doesn't need them.

## Quickstart

```bash
docker compose up -d
curl -s localhost:8088/healthz        # {"status":"ok",...}
```

Point Firecrawl at the shim (in Firecrawl's `.env`):

```dotenv
OPENAI_BASE_URL=http://ollama-shim:8080/v1
OPENAI_API_KEY=<your-ollama-key>     # forwarded as-is; any value works for local Ollama
MODEL_NAME=gemma4:31b                 # any tool-calling-capable model
```

The shim and the Firecrawl `api` container must share a Docker network so
Firecrawl can resolve `ollama-shim`. Either add the shim to Firecrawl's network,
or connect them:

```bash
docker network connect <firecrawl_network> ollama-shim
```

### Local Ollama instead of Cloud

```dotenv
# in compose.yml (environment:) or your shell
OLLAMA_UPSTREAM=http://host.docker.internal:11434
```

## Verify end to end

```bash
curl -s -XPOST localhost:3002/v2/scrape -H 'content-type: application/json' -d '{
  "url":"https://example.com",
  "formats":[{"type":"json",
    "prompt":"Extract the page title and whether it links to more information.",
    "schema":{"type":"object","properties":{
      "title":{"type":"string"},"has_more_info_link":{"type":"boolean"}},
      "required":["title","has_more_info_link"]}}]}' | jq '.data.json'
# -> { "title": "Example Domain", "has_more_info_link": true }
```

## Configuration

| Env | Default | Meaning |
| --- | --- | --- |
| `OLLAMA_UPSTREAM` | `https://ollama.com` | upstream base URL (use your local Ollama URL for a local setup) |
| `PORT` | `8080` | listen port |
| `DEBUG_RESPONSES` | _unset_ | if set, logs request bodies for debugging (may include prompts/schemas; the `Authorization` header is never logged) |

## How it works (a bit more detail)

For `/v1/responses`, the SDK sends the JSON schema under `text.format` and the
content under `input[].content[].text`. The shim turns the schema into a single
function tool, forces `tool_choice: required`, calls
`/v1/chat/completions` upstream, then wraps the tool-call arguments back into the
Responses-API shape (`output[].content[].text`) the SDK reads. For the plain
`json_schema` Chat Completions path it does the same and surfaces the arguments
as `message.content`.

## License

[MIT](./LICENSE)
