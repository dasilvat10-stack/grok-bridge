"""Pull text and attachments out of OpenAI-style chat messages."""

from __future__ import annotations

_TEXT_TYPES = {"text", "input_text"}


def harvest_strings(value: object) -> list[str]:
    """Every string nested in a message, including URLs and file names.

    Privacy scanning uses this so a secret hiding in an image URL still counts.
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        found: list[str] = []
        for item in value.values():
            found.extend(harvest_strings(item))
        return found
    if isinstance(value, list):
        found = []
        for item in value:
            found.extend(harvest_strings(item))
        return found
    return []


def message_text(message: dict) -> str:
    """Visible text of one message. Attachment URLs are left out."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in _TEXT_TYPES or (part_type is None and "text" in part):
                text = part.get("text", "")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def conversation_text(messages: list[dict]) -> str:
    chunks = [message_text(message) for message in messages]
    return "\n".join(chunk for chunk in chunks if chunk)


def latest_user_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return message_text(message)
    return ""


def has_attachment(messages: list[dict]) -> bool:
    """True when any message carries a non-text part (image, audio, file)."""
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type not in _TEXT_TYPES and part_type is not None:
                return True
            if "image_url" in part or "input_audio" in part or "file" in part:
                return True
    return False
