from __future__ import annotations

from graphrag_compare.core.ports.llm import LLMMessage, LLMResponse


def _count_tokens(text: str) -> int:
    # Cheap deterministic proxy: whitespace-ish word count, min 1.
    return max(1, len(text.split()))


class FakeLLM:
    """Deterministic, offline LLM for tests and POC default.

    If `responses` is provided, returns them in order (then repeats the last).
    Otherwise echoes a deterministic transformation of the last user message.
    """

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses) if responses is not None else None
        self._idx = 0

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        if self._responses is not None:
            i = min(self._idx, len(self._responses) - 1)
            text = self._responses[i]
            self._idx += 1
        else:
            text = f"FAKE_ANSWER: {last_user}"
        prompt_tokens = sum(_count_tokens(m.content) for m in messages)
        return LLMResponse(
            text=text,
            input_tokens=prompt_tokens,
            output_tokens=_count_tokens(text),
            model="fake",
        )
