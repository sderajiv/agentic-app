"""Offline tests for agent_free.py using a scripted fake LLM."""
import json
from types import SimpleNamespace as NS

from agent_free import run_agent

def reply(content=None, calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls))])

def call(id_, name, **args):
    return NS(id=id_, function=NS(name=name, arguments=json.dumps(args)))

class FakeClient:
    def __init__(self, scripted):
        self.scripted, self.n = list(scripted), 0
        self.chat = NS(completions=self)
    def create(self, **kw):
        self.n += 1
        return self.scripted.pop(0)

def test_tool_then_answer():
    c = FakeClient([reply(calls=[call("1", "calculator", expression="2+2")]),
                    reply(content="It is 4.")])
    assert run_agent("2+2?", client=c, model="x", verbose=False) == "It is 4."
    assert c.n == 2

def test_max_steps():
    c = FakeClient([reply(calls=[call(str(i), "calculator", expression="1+1")])
                    for i in range(10)])
    out = run_agent("loop", client=c, model="x", max_steps=3, verbose=False)
    assert "max steps" in out and c.n == 3