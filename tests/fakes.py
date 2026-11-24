"""Small stand-ins for the OpenAI client objects, so tests run without an LLM."""


class FakeMessage:
    """Stands in for the message object the OpenAI client returns."""

    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class FakeToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.function = type("Function", (), {"name": name, "arguments": arguments})()

    def model_dump(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


def fake_completion(message: FakeMessage):
    choice = type("Choice", (), {"message": message})()
    return type("Completion", (), {"choices": [choice]})()
