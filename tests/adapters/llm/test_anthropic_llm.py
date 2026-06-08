from unittest.mock import MagicMock, patch

from graphrag_compare.core.ports.llm import LLMProvider, LLMMessage


def test_anthropic_llm_satisfies_port():
    with patch("graphrag_compare.adapters.llm.anthropic.Anthropic") as MockAnthropic:
        mock_client = MagicMock()
        MockAnthropic.return_value = mock_client
        mock_message = MagicMock()
        mock_message.content = [MagicMock(text="Test response")]
        mock_message.usage.input_tokens = 10
        mock_message.usage.output_tokens = 5
        mock_message.model = "claude-sonnet-4-6"
        mock_client.messages.create.return_value = mock_message

        from graphrag_compare.adapters.llm.anthropic import AnthropicLLM
        llm: LLMProvider = AnthropicLLM(api_key="fake-key", model="claude-sonnet-4-6")
        resp = llm.complete([LLMMessage(role="user", content="hello")])
        assert resp.text == "Test response"
        assert resp.input_tokens == 10
        assert resp.output_tokens == 5
        assert resp.model == "claude-sonnet-4-6"
