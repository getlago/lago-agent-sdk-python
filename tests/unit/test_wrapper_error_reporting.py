"""An adapter that throws must reach `on_error`, not just the log.

The adapter call sits OUTSIDE `sdk.emit()`, on the wrapper's side of the boundary, so
emit's own reporting never fires for a failure raised there — and that is the common
failure: provider drift changes a response shape and every subsequent call for that
provider goes unbilled.
"""

from __future__ import annotations

from io import BytesIO
from json import JSONDecodeError
from types import SimpleNamespace
from typing import Any

import pytest

from lago_agent_sdk import LagoSDK
from lago_agent_sdk.canonical import CanonicalUsage
from lago_agent_sdk.config import LagoConfig
from lago_agent_sdk.wrappers.boto3_bedrock import wrap_boto3_bedrock_client


class _FakeResponse:
    """Message-like enough that the wrapper hands it to the adapter — which is where
    provider drift actually blows up."""

    def __init__(self) -> None:
        self.usage = {"input_tokens": 10, "output_tokens": 5}
        self.content: list[Any] = []


class _FakeMessages:
    def create(self, **kwargs: Any) -> Any:
        return _FakeResponse()


class _FakeAnthropic:
    # `detect_client_kind` keys on the class's module name.
    __module__ = "anthropic"

    def __init__(self) -> None:
        self.messages = _FakeMessages()


def test_adapter_failure_reaches_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provider drift raises inside the ADAPTER, which runs on the wrapper's side of
    `sdk.emit()` — so emit's own error reporting never fires. The call still returns
    normally to the customer; only the billing gap is reported."""
    seen: list[tuple[str, str]] = []

    sdk = LagoSDK(
        api_key="k",
        config=LagoConfig(
            default_subscription_id="sub",
            on_error=lambda exc, where: seen.append((type(exc).__name__, where)),
        ),
    )
    deliveries = []
    sdk._queue._sender = deliveries.extend

    import lago_agent_sdk.wrappers.anthropic as wrapper

    def boom(*args: Any, **kwargs: Any) -> CanonicalUsage:
        raise ValueError("unknown usage shape")

    monkeypatch.setattr(wrapper, "extract_anthropic_native", boom)

    try:
        client = sdk.wrap(_FakeAnthropic())
        result = client.messages.create(model="claude-haiku-4-5", messages=[])
    finally:
        sdk.shutdown(timeout=1.0)

    assert isinstance(result, _FakeResponse)
    assert seen == [("ValueError", "adapter.anthropic")]
    assert deliveries == []


def test_bedrock_invoke_distinguishes_adapter_and_wrapper_failures() -> None:
    class UnreadableBody:
        def read(self) -> bytes:
            raise OSError("body could not be read for metering")

    errors: list[tuple[type[Exception], str]] = []
    sdk = LagoSDK("k", config=LagoConfig(on_error=lambda exc, where: errors.append((type(exc), where))))
    malformed = b"invalid json"
    unreadable = UnreadableBody()
    deliveries = []
    sdk._queue._sender = deliveries.extend
    client = SimpleNamespace(converse=lambda: {}, invoke_model=lambda *, body: {"body": body})
    try:
        wrap_boto3_bedrock_client(sdk, client)
        assert client.invoke_model(body=BytesIO(malformed))["body"].read() == malformed
        assert client.invoke_model(body=unreadable)["body"] is unreadable
    finally:
        sdk.shutdown(timeout=1.0)

    assert errors == [
        (JSONDecodeError, "adapter.bedrock_invoke"),
        (OSError, "wrapper.bedrock_invoke"),
    ]
    assert deliveries == []


# ----------------------------------------------------------------------
# connection reuse
# ----------------------------------------------------------------------


def _openai_client() -> Any:
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(usage=None)))
    )


def _gemini_client() -> Any:
    return SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace()))


def _mistral_client() -> Any:
    return SimpleNamespace(chat=SimpleNamespace(complete=lambda **kwargs: {}))


@pytest.mark.parametrize(
    ("wrapper_module", "wrap_name", "adapter_name", "make_client", "call", "label"),
    [
        (
            "openai",
            "wrap_openai_client",
            "extract_openai_native",
            _openai_client,
            lambda c: c.chat.completions.create(model="gpt-x", messages=[]),
            "adapter.openai",
        ),
        (
            "gemini",
            "wrap_gemini_client",
            "extract_gemini_native",
            _gemini_client,
            lambda c: c.models.generate_content(model="gemini-x", contents="hi"),
            "adapter.gemini",
        ),
        (
            "mistral",
            "wrap_mistral_client",
            "extract_mistral_native",
            _mistral_client,
            lambda c: c.chat.complete(model="mistral-x", messages=[]),
            "adapter.mistral",
        ),
    ],
)
def test_adapter_failure_label_per_provider(
    monkeypatch: pytest.MonkeyPatch,
    wrapper_module: str,
    wrap_name: str,
    adapter_name: str,
    make_client: Any,
    call: Any,
    label: str,
) -> None:
    """Each provider reports adapter failures under its own `adapter.<provider>` label."""
    import importlib

    module = importlib.import_module(f"lago_agent_sdk.wrappers.{wrapper_module}")

    def boom(*args: Any, **kwargs: Any) -> CanonicalUsage:
        raise ValueError("unknown usage shape")

    monkeypatch.setattr(module, adapter_name, boom)

    seen: list[tuple[str, str]] = []
    sdk = LagoSDK(
        "k", config=LagoConfig(on_error=lambda exc, where: seen.append((type(exc).__name__, where)))
    )
    deliveries: list[Any] = []
    sdk._queue._sender = deliveries.extend
    client = make_client()
    try:
        getattr(module, wrap_name)(sdk, client)
        call(client)
    finally:
        sdk.shutdown(timeout=1.0)

    assert seen == [("ValueError", label)]
    assert deliveries == []
