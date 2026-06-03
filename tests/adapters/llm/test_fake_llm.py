from graphrag_compare.core.ports.llm import LLMMessage, LLMProvider
from graphrag_compare.adapters.llm.fake import FakeLLM


def test_fake_llm_satisfies_port():
    llm: LLMProvider = FakeLLM()
    resp = llm.complete([LLMMessage(role="user", content="hello")])
    assert isinstance(resp.text, str)
    assert resp.input_tokens > 0
    assert resp.output_tokens > 0
    assert resp.model == "fake"


def test_fake_llm_is_deterministic():
    llm = FakeLLM()
    msgs = [LLMMessage(role="user", content="same input")]
    assert llm.complete(msgs).text == llm.complete(msgs).text


def test_fake_llm_can_be_scripted():
    llm = FakeLLM(responses=["first", "second"])
    msgs = [LLMMessage(role="user", content="x")]
    assert llm.complete(msgs).text == "first"
    assert llm.complete(msgs).text == "second"
