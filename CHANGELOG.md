# Changelog

## 0.1.0 - 2026-12-06

First release.

- `grok-bridge ask` routes a prompt, prints the backend and why, and prints the answer.
- `grok-bridge route` prints the decision without calling the answering model.
- `grok-bridge serve` is an OpenAI-compatible proxy (`/v1/chat/completions`, `/v1/models`) with streaming and an `x-grok-bridge-route` header.
- Rule score for token length, keywords, attachments, conversation depth, and explicit hints.
- Optional local-model classifier (`blend` or `replace`).
- Privacy patterns that force the local model and never fall back to Grok.
- Fallback when the chosen backend is down, missing a key, or returns a retryable error.
- SQLite or JSONL usage log and `grok-bridge stats` with estimated tokens and estimated cost.
- `grok-bridge init` writes `~/.config/grok-bridge/config.yaml`.
- Default cloud model `grok-4.7`.
