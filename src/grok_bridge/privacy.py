"""Patterns that keep a prompt on the local machine.

A match forces the local backend. The cloud is not called, and a dead local
server is not allowed to fall back to Grok. Matched text is never returned,
logged, or put on a header — only the pattern name.
"""

from __future__ import annotations

import re

from grok_bridge.errors import ConfigError


class CompiledPattern:
    def __init__(self, name: str, regex: re.Pattern[str], *, luhn: bool) -> None:
        self.name = name
        self.regex = regex
        self.luhn = luhn


def compile_patterns(items: list[dict]) -> tuple[CompiledPattern, ...]:
    compiled: list[CompiledPattern] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        path = f"privacy.patterns[{index}]"
        if not isinstance(item, dict):
            raise ConfigError(f"{path} must be a mapping with name and regex")
        name = item.get("name")
        pattern = item.get("regex")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"{path}.name must be a non-empty string")
        if name in seen:
            raise ConfigError(f"privacy pattern name {name!r} is duplicated")
        seen.add(name)
        if not isinstance(pattern, str) or not pattern:
            raise ConfigError(f"{path}.regex must be a non-empty string")
        flags = 0
        if item.get("ignore_case"):
            if not isinstance(item["ignore_case"], bool):
                raise ConfigError(f"{path}.ignore_case must be true or false")
            flags |= re.IGNORECASE
        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            raise ConfigError(f"{path}.regex is not a valid regular expression: {exc}") from exc
        luhn = bool(item.get("luhn", False))
        if "luhn" in item and not isinstance(item["luhn"], bool):
            raise ConfigError(f"{path}.luhn must be true or false")
        compiled.append(CompiledPattern(name, regex, luhn=luhn))
    return tuple(compiled)


def luhn_ok(candidate: str) -> bool:
    digits = [int(char) for char in candidate if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for offset, digit in enumerate(reversed(digits)):
        if offset % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def matching_patterns(text: str, patterns: tuple[CompiledPattern, ...]) -> tuple[str, ...]:
    """Pattern names that hit `text`, in config order. The match text is dropped."""
    if not text or not patterns:
        return ()
    names: list[str] = []
    for pattern in patterns:
        for match in pattern.regex.finditer(text):
            if pattern.luhn and not luhn_ok(match.group(0)):
                continue
            names.append(pattern.name)
            break
    return tuple(names)


def scan_messages(messages: list[dict], patterns: tuple[CompiledPattern, ...]) -> tuple[str, ...]:
    from grok_bridge.messages import harvest_strings

    blob = "\n".join(harvest_strings(messages))
    return matching_patterns(blob, patterns)
