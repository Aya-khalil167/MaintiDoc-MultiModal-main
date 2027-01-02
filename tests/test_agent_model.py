import agent


def test_agent_uses_dedicated_tool_capable_model(monkeypatch):
    calls = {}

    class FakeChat:
        def __init__(self, **kwargs):
            calls["chat"] = kwargs

    def fake_create_agent(model, tools, system_prompt):
        calls["create"] = (model, tools, system_prompt)
        return "agent"

    monkeypatch.setattr(agent, "ChatOllama", FakeChat)
    monkeypatch.setattr(agent, "create_agent", fake_create_agent)
    assert agent.build_agent() == "agent"
    assert calls["chat"]["model"] == agent.C.AGENT_MODEL == "qwen2.5:7b"
    assert calls["create"][0].__class__ is FakeChat

