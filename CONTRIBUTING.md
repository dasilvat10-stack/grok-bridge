# Contributing

Thanks for looking at grok-bridge. The useful change is usually a routing rule,
a backend quirk, or a doc that drifted from the code.

## Setup

Python 3.10 or newer.

```bash
python -m pip install -e ".[dev]"
```

## Checks

```bash
ruff check .
ruff format --check .
pytest
grok-bridge --help
```

CI runs those on Python 3.10, 3.12, and 3.13.

## What to keep true

- Tests use fake backends. A test that opens a real socket is a bug.
- The default cloud model and the price table are estimates copied from the
  public docs. If you update them, update the comment in the config template
  and the README in the same change.
- The quickstart prompts in the README are asserted by `tests/test_readme.py`.
  If you change a default weight, update the quoted route lines.
- Do not commit API keys, usage logs, or prompt text from a real session.
- Privacy matches log the pattern name only. Do not add the matched text to
  a header, a log row, or an error message.

## Pull requests

Describe the behavior change and how you checked it. A new routing input
needs a test that locks the backend it selects.
