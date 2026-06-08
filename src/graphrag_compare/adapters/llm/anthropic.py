from __future__ import annotations

from anthropic import Anthropic

from graphrag_compare.core.ports.llm import LLMMessage, LLMResponse


class AnthropicLLM:
    """Real LLM adapter using the Anthropic Claude API.

    Why keep this in adapters/ not core/?
    - Core has zero vendor knowledge.
    - This adapter is the ONLY place the anthropic SDK is imported.
    - Swapping providers = new file here + one line in container.py.
    """

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6") -> None:
        self._client = Anthropic(api_key=api_key)
        self._model = model

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        system_msgs = [m.content for m in messages if m.role == "system"]
        user_msgs = [{"role": m.role, "content": m.content}
                     for m in messages if m.role != "system"]
        system = system_msgs[0] if system_msgs else None

        kwargs: dict = dict(
            model=self._model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=user_msgs,
        )
        if system:
            kwargs["system"] = system

        response = self._client.messages.create(**kwargs)
        return LLMResponse(
            text=response.content[0].text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=response.model,
        )
