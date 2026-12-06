"""Privacy patterns force local and never reveal the match."""

from __future__ import annotations

import pytest

from grok_bridge.config import config_from_dict
from grok_bridge.errors import ConfigError
from grok_bridge.privacy import luhn_ok, matching_patterns
from grok_bridge.router import decide


def names(text: str) -> tuple[str, ...]:
    config = config_from_dict({})
    return matching_patterns(text, config.privacy.patterns)


def test_builtin_patterns_match_examples_and_ignore_plain_text():
    assert names("hello there") == ()
    assert names("write me at user@example.com please") == ("email",)
    assert names("ssn 123-45-6789") == ("us_ssn",)
    assert names("card 4242424242424242") == ("credit_card",)
    assert names("not a card 1234567890123456") == ()
    assert names("call 555-123-4567") == ("phone",)
    assert names("call 5551234567") == ()
    assert names("token sk-testkeytestkeytest") == ("api_key",)
    assert names("token sk-short") == ()
    assert names("-----BEGIN RSA PRIVATE KEY-----") == ("private_key",)
    assert names("-----BEGIN OPENSSH PRIVATE KEY-----") == ("private_key",)


def test_luhn_accepts_the_common_test_card():
    assert luhn_ok("4242-4242-4242-4242")
    assert not luhn_ok("1234-5678-9012-3456")


def test_invalid_regex_is_a_config_error():
    with pytest.raises(ConfigError, match="regular expression"):
        config_from_dict({"privacy": {"patterns": [{"name": "bad", "regex": "["}]}})


def test_disabled_privacy_does_not_force_local():
    config = config_from_dict({"privacy": {"enabled": False}})
    decision = decide([{"role": "user", "content": "user@example.com"}], config)
    assert decision.privacy_forced is False
