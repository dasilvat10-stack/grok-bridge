# grok-bridge

Hybrid LLM router. Easy prompts stay on a local model. Hard ones go to Grok.

A short question does not need a frontier model, and it does not need to leave the machine. A long thread, a real chunk of code, or a request that says "prove this" does. grok-bridge scores that difference, calls the backend it picked, and tells you why. If the chosen backend is down, it tries the other one.

Tiago Da Silva is a sales leader who builds with AI. grok-bridge is the standalone version of a Bridge bot from his personal Grok bot fleet: simple jobs stay local, heavy ones go to the cloud.

The local side is any OpenAI-compatible server: Ollama (the default, `http://localhost:11434/v1`), LM Studio, or llama.cpp server. The cloud side is Grok's OpenAI-compatible API at `https://api.x.ai/v1`. The key is read from `XAI_API_KEY`. It is never written to the config file.

## 60-second quickstart

No model server is required for the first two commands. They only show the decision.

```bash
pip install .
# or: pipx install .
grok-bridge init
grok-bridge route "say hi in five words"
grok-bridge route "Review this architecture, debug the race, and reason about a thread-safe LRU cache. Prove the complexity."
```

You should see these lines (each command also prints a per-rule breakdown under them):

```text
route local: score 0.00 < 0.45 (no rule fired)
route cloud: score 0.50 >= 0.45 (keywords 0.50)
```

To get an answer, start a local server and, if you want Grok for the hard prompts, export a key.

```bash
ollama serve
ollama pull llama3.2
export XAI_API_KEY="your-key"    # omit this and hard prompts fall back to local
grok-bridge ask "say hi in five words"
grok-bridge serve
```

`ask` prints the route line on stderr and the model's text on stdout, so you can pipe the answer. `serve` listens on `http://127.0.0.1:8088` and speaks `/v1/chat/completions`.

`grok-bridge doctor` checks that the config loads, the local server answers `/v1/models`, and whether `XAI_API_KEY` is set. It does not print the key. `grok-bridge stats` prints the usage log.

If `~/.config/grok-bridge/config.yaml` does not exist, the built-in defaults are used and the CLI says so. `init` writes that file. `init` again refuses to overwrite it unless you pass `--force`.

## How routing works

```mermaid
flowchart TD
  req[Incoming prompt] --> priv{Privacy pattern?}
  priv -->|yes| localOnly[Local only, no cloud fallback]
  priv -->|no| forced{Flag or hint token?}
  forced -->|local| chooseL[Choose local]
  forced -->|cloud| chooseC[Choose Grok]
  forced -->|none| rules[Score the rules]
  rules --> clf{Classifier enabled?}
  clf -->|yes| scored[Add or replace with the local model's score]
  clf -->|no| gate{Score >= threshold?}
  scored --> gate
  gate -->|no| chooseL
  gate -->|yes| chooseC
  localOnly --> callL[Call local server]
  chooseL --> callL
  chooseC --> callC[Call Grok]
  callL -->|ok| done[Answer, header, log]
  callL -->|error| stop{Privacy forced?}
  stop -->|yes| halt[Error, cloud not contacted]
  stop -->|no| callC
  callC -->|ok| done
  callC -->|error| callL2[Call local once]
  callL2 -->|ok| done
  callL2 -->|error| fail[Report both failures]
```

Each backend is called at most once. A loop in that picture is two different attempts, not a retry of the same one.

### Score

Each enabled rule produces a number from 0 to 1. Multiply by the rule's weight and add. Cap the total at 1. If the total is greater than or equal to `routing.cloud_threshold` (default `0.45`), the prompt goes to Grok. Weights are not renormalized, so one strong rule is enough on its own.

| Rule | Default weight | What 0 and 1 mean |
| --- | --- | --- |
| `token_length` | 0.50 | 0 at or below 500 estimated tokens, 1 at or above 2500, linear between. About 4 characters per token, plus 4 tokens per message. |
| `keywords` | 0.50 | Distinct hits in the **latest user message** only, divided by `saturate` (default 2), capped at 1. Single words use a word boundary, so "encode" does not count as "code". Phrases match as written. |
| `attachments` | 0.50 | 1 when any message has a non-text part (image, audio, file). |
| `conversation_depth` | 0.45 | 0 at or below 8 messages, 1 at or above 24. |

Default keywords: `code`, `coding`, `debug`, `refactor`, `architecture`, `analysis`, `analyze`, `analyse`, `reasoning`, `reason`, `prove`, `proof`, `algorithm`, `optimize`, `optimise`.

One keyword scores 0.25 and stays local. Two keywords score 0.50 and go to Grok. "the reason is simple" stays local. "the reason is the code" does not.

The system message is not scanned for keywords or hints. It does count toward length and depth. A privacy match scans every message, including older ones and URLs, because the whole conversation would be sent.

### What wins

1. A privacy match forces local. `--cloud` does not override it, and a dead local server does not fall back to Grok.
2. `--local` / `--cloud`, the `x-grok-bridge-force` header, or a model id of `local`, `cloud`, `grok`, `grok-bridge-local`, or `grok-bridge-cloud`.
3. A hint in the latest user message. Defaults: `[local]`, `[[local]]`, `route:local`, `[cloud]`, `[[cloud]]`, `route:cloud`, `[grok]`. If both kinds match, local wins.
4. The score.

`grok-bridge`, `auto`, `router`, and any other model name (for example `gpt-4`) mean "score it". The other name is not forwarded. The upstream model is `local.model` or `cloud.model` from the config. `local:llama3.1` and `cloud:grok-4.6` force that backend and that model name. A fallback uses the other backend's configured model, not the override.

### Optional classifier

Set `classifier.enabled: true` to ask the local model for a difficulty from 0 to 1 before answering. `blend` (the default mode) adds `weight * score` on top of the rules. `replace` uses the classifier score as the score, and falls back to the rules if the local call fails. The classifier is skipped when privacy, a flag, or a hint already decided. Its prompt is truncated and is not written to the usage log.

### Fallback

These failures try the other backend: connection errors, timeouts, HTTP 401, 403, 404, 408, 409, 425, 429, and 5xx, and a missing `XAI_API_KEY`. A 400 or 422 is the request's fault and is not retried. Privacy routes never try Grok. Streaming falls back only if the failure happens before the body starts.

## Proxy

`grok-bridge serve` binds `127.0.0.1:8088` unless you change `server.host` and `server.port` or pass `--host` / `--port`. It refuses to start if `local.base_url` or `cloud.base_url` points at that same socket.

Grok's API also has a newer Responses API. grok-bridge speaks Chat Completions on purpose: that is the contract Ollama, LM Studio, llama.cpp server, and the OpenAI SDK's `chat.completions` helpers share. The default cloud model is `grok-4.7`, which the public model docs currently recommend for code and chat. Change `cloud.model` when you want another id.

Every response includes:

| Header | Value |
| --- | --- |
| `x-grok-bridge-route` | `local`, `cloud`, or `none` if nothing answered |
| `x-grok-bridge-fallback` | `true` or `false` |
| `x-grok-bridge-score` | the score, three decimals |
| `x-grok-bridge-reason` | a short form of the decision |
| `x-grok-bridge-privacy` | `local-only` when a privacy pattern matched |
| `x-grok-bridge-model` | the upstream model that answered |

### OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8088/v1",
    api_key="grok-bridge",  # the SDK requires a value; the proxy ignores it
)

response = client.chat.completions.create(
    model="grok-bridge",
    messages=[{"role": "user", "content": "say hi in five words"}],
)
print(response.choices[0].message.content)

raw = client.chat.completions.with_raw_response.create(
    model="grok-bridge",
    messages=[{"role": "user", "content": "say hi in five words"}],
)
print(raw.headers["x-grok-bridge-route"])
print(raw.parse().choices[0].message.content)
```

Force a side with the model id. This needs no extra headers:

```python
client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "say hi in five words"}],
)
client.chat.completions.create(
    model="cloud:grok-4.7",
    messages=[{"role": "user", "content": "say hi in five words"}],
)
```

Streaming is the normal SDK flag. The proxy forwards the server-sent events.

```python
stream = client.chat.completions.create(
    model="grok-bridge",
    messages=[{"role": "user", "content": "say hi in five words"}],
    stream=True,
)
for event in stream:
    print(event.choices[0].delta.content or "", end="")
```

### curl

```bash
curl -sS -D - http://127.0.0.1:8088/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"grok-bridge","messages":[{"role":"user","content":"say hi in five words"}]}'
```

`-D -` prints the response headers, including `x-grok-bridge-route`.

Set `server.api_key` if the proxy is reachable beyond localhost. Clients then send `Authorization: Bearer <that value>`. Leave it empty on the default bind.

`GET /v1/models` lists the routing ids (`grok-bridge`, `local`, `cloud`, and the aliases). `GET /health` returns `{"status": "ok"}`.

## Privacy

When `privacy.enabled` is true (the default), a match forces the local model. The cloud is not called for that request. The matched text is not logged, not put on a header, and not included in the error. Only the pattern name is.

| Name | Matches |
| --- | --- |
| `email` | an email address |
| `us_ssn` | `###-##-####` |
| `credit_card` | 13 to 19 digits, kept only if they pass the Luhn check |
| `phone` | a NANP number that already has separators |
| `api_key` | common token shapes such as `sk-...` |
| `private_key` | a `BEGIN ... PRIVATE KEY` block |

These are heuristics. A phone number written as ten digits with no separators is not matched. Edit or delete patterns in the config. Set `privacy.enabled: false` to turn the rule off.

## Stats and estimates

Each call appends one row to `~/.local/share/grok-bridge/usage.sqlite` (or a `.jsonl` file if you set `logging.format: jsonl`). The row has the backend, the score, token counts, latency, and the cost estimate. It does not have the prompt or the answer. Set `logging.enabled: false` to stop writing.

```bash
grok-bridge stats
grok-bridge stats --since 7d
grok-bridge stats --json
```

`Estimates only. Figures use the price table in your config (defaults are the published grok-4.7 rates) and do not come from an invoice.`

Default prices, from the public model table for `grok-4.7`:

| | Input / 1M | Output / 1M |
| --- | --- | --- |
| Short context, under 200k prompt tokens | $2.00 | $6.00 |
| Long context, at or above 200k prompt tokens | $4.00 | $12.00 |

Local prices default to zero, so a local call is reported as cloud spend you did not incur. Cached-input discounts and extra reasoning-token charges are not modeled. If the backend omits `usage`, token counts are the character estimate and the row is marked `estimated`. Update `pricing` when you pin a different `cloud.model` or when the published rates change. The source table is <https://docs.x.ai/developers/models>.

## Config reference

`grok-bridge init` writes `~/.config/grok-bridge/config.yaml` with comments. A missing key keeps the default. Override the path with `--config` or `GROK_BRIDGE_CONFIG`.

| Key | Default | Role |
| --- | --- | --- |
| `local.base_url` | `http://localhost:11434/v1` | Ollama. LM Studio is often `http://localhost:1234/v1`. llama.cpp server is often `http://127.0.0.1:8080/v1`. |
| `local.model` | `llama3.2` | Model name sent to the local server. |
| `local.api_key` | `ollama` | Bearer token. Ollama ignores it. Do not put the cloud key here. |
| `local.timeout_seconds` | `60` | |
| `cloud.base_url` | `https://api.x.ai/v1` | |
| `cloud.model` | `grok-4.7` | Change this to use another Grok model id. |
| `cloud.api_key_env` | `XAI_API_KEY` | Environment variable read at call time. |
| `cloud.timeout_seconds` | `120` | |
| `routing.cloud_threshold` | `0.45` | Score at or above this goes to Grok. |
| `classifier.enabled` | `false` | Ask the local model to score difficulty. |
| `classifier.mode` | `blend` | `blend` or `replace`. |
| `privacy.enabled` | `true` | |
| `logging.format` | `sqlite` | `sqlite` or `jsonl`. |
| `logging.path` | empty | Empty means `~/.local/share/grok-bridge/usage.sqlite`. |
| `pricing.*` | see above | Estimates only. |
| `server.host` | `127.0.0.1` | |
| `server.port` | `8088` | |
| `server.api_key` | empty | If set, the proxy requires this bearer token. |

## CLI

| Command | What it does |
| --- | --- |
| `grok-bridge init [--force]` | Write the config file. |
| `grok-bridge route "prompt" [--explain]` | Print the decision. Does not call a model unless the classifier is on. Always prints the breakdown. |
| `grok-bridge ask "prompt" [--local] [--cloud] [--explain] [--system TEXT] [--model HINT]` | Answer. `--local` and `--cloud` cannot be combined. `ask -` reads the prompt from stdin. |
| `grok-bridge serve [--host] [--port]` | OpenAI-compatible proxy. |
| `grok-bridge stats [--since 24h\|7d\|YYYY-MM-DD] [--json]` | Summarize the log. |
| `grok-bridge doctor` | Config, local `/v1/models`, and whether the cloud key is set. Exit 1 if neither backend is usable. |
| `grok-bridge --help` / `--version` | |

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
grok-bridge --help
```

Python 3.10 or newer. Tests use fake backends and do not call a live model. CI runs the same checks on 3.10, 3.12, and 3.13.

## Roadmap

- MCP server, so other agents can ask grok-bridge to route a job.
- Home Assistant integration, so automations can call the local proxy.
- Learned router: fit the weights from corrections you record, instead of the hand-set defaults.

## License

MIT. Copyright (c) 2026 Tiago Da Silva. See [LICENSE](LICENSE).
