"""Tests that AIGenerator calls CourseSearchTool correctly through Groq tool calling."""
from unittest.mock import MagicMock, patch

import pytest

from ai_generator import AIGenerator
from search_tools import CourseSearchTool, ToolManager
from conftest import make_results, text_response, tool_call_response, tool_use_failed_error

SEARCH = "search_course_content"


@pytest.fixture
def groq_create():
    """Patch the Groq client; tests set .side_effect / .return_value on this mock."""
    with patch("ai_generator.Groq") as groq_cls:
        create = MagicMock()
        groq_cls.return_value.chat.completions.create = create
        yield create


@pytest.fixture
def generator(groq_create):
    return AIGenerator(api_key="test-key", model="test-model")


@pytest.fixture
def tool_manager():
    tm = MagicMock()
    tm.execute_tool.return_value = "[1] Intro to MCP - Lesson 1\nMCP is a protocol."
    return tm


TOOLS = [CourseSearchTool(MagicMock()).get_tool_definition()]


def call_kwargs(create, n):
    return create.call_args_list[n].kwargs


# --------------------------------------------------------------------------- #
# Request shape and the no-tool path
# --------------------------------------------------------------------------- #
def test_direct_answer_without_tool_call(generator, groq_create, tool_manager):
    groq_create.return_value = text_response("Python is a language.")
    answer = generator.generate_response("What is Python?", tools=TOOLS, tool_manager=tool_manager)
    assert answer == "Python is a language."
    tool_manager.execute_tool.assert_not_called()
    assert groq_create.call_count == 1


def test_first_request_shape(generator, groq_create, tool_manager):
    groq_create.return_value = text_response("ok")
    generator.generate_response("Q?", conversation_history="User: hi\nAssistant: hello",
                                tools=TOOLS, tool_manager=tool_manager)
    kw = call_kwargs(groq_create, 0)
    assert kw["model"] == "test-model"
    assert kw["messages"][0]["role"] == "system"
    assert "Previous conversation:\nUser: hi" in kw["messages"][0]["content"]
    assert kw["messages"][1] == {"role": "user", "content": "Q?"}
    assert kw["tools"] == TOOLS
    assert kw["tool_choice"] == "auto"


def test_no_tools_means_no_tool_params(generator, groq_create):
    groq_create.return_value = text_response("ok")
    generator.generate_response("Q?")
    assert "tools" not in call_kwargs(groq_create, 0)


# --------------------------------------------------------------------------- #
# Tool-call path
# --------------------------------------------------------------------------- #
def test_tool_call_executes_search_with_parsed_arguments(generator, groq_create, tool_manager):
    groq_create.side_effect = [
        tool_call_response([("call_1", SEARCH, {"query": "what is MCP", "course_name": "MCP", "lesson_number": 1})]),
        text_response("MCP is a protocol [1]."),
    ]
    answer = generator.generate_response("Q", tools=TOOLS, tool_manager=tool_manager)
    assert answer == "MCP is a protocol [1]."
    tool_manager.execute_tool.assert_called_once_with(
        SEARCH, query="what is MCP", course_name="MCP", lesson_number=1
    )


def test_follow_up_request_carries_tool_call_and_result(generator, groq_create, tool_manager):
    groq_create.side_effect = [
        tool_call_response([("call_1", SEARCH, {"query": "MCP"})]),
        text_response("done"),
    ]
    generator.generate_response("Q", tools=TOOLS, tool_manager=tool_manager)

    kw = call_kwargs(groq_create, 1)
    assert [m["role"] for m in kw["messages"]] == ["system", "user", "assistant", "tool"]
    assistant, tool_msg = kw["messages"][2], kw["messages"][3]
    assert assistant["tool_calls"] == [{
        "id": "call_1", "type": "function",
        "function": {"name": SEARCH, "arguments": '{"query": "MCP"}'},
    }]
    assert tool_msg == {
        "role": "tool", "tool_call_id": "call_1",
        "content": tool_manager.execute_tool.return_value,
    }
    # Groq rejects follow-ups where the model calls a tool that is not offered.
    assert kw["tools"] == TOOLS


def test_multiple_tool_calls_in_one_message(generator, groq_create, tool_manager):
    groq_create.side_effect = [
        tool_call_response([("a", SEARCH, {"query": "one"}), ("b", SEARCH, {"query": "two"})]),
        text_response("done"),
    ]
    generator.generate_response("Q", tools=TOOLS, tool_manager=tool_manager)
    assert tool_manager.execute_tool.call_count == 2
    tool_msgs = [m for m in call_kwargs(groq_create, 1)["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b"]


def test_max_rounds_then_final_call_without_tools(generator, groq_create, tool_manager):
    rounds = AIGenerator.MAX_TOOL_ROUNDS
    groq_create.side_effect = (
        [tool_call_response([(f"c{i}", SEARCH, {"query": f"q{i}"})]) for i in range(rounds + 1)]
        + [text_response("final answer")]
    )
    answer = generator.generate_response("Q", tools=TOOLS, tool_manager=tool_manager)
    assert answer == "final answer"
    assert tool_manager.execute_tool.call_count == rounds + 1
    final = call_kwargs(groq_create, rounds + 1)
    assert "tools" not in final and "tool_choice" not in final
    assert final["messages"][-1]["role"] == "user"
    assert "Do not call any tools" in final["messages"][-1]["content"]


def test_end_to_end_tool_output_reaches_model(generator, groq_create, mock_store):
    """Real ToolManager + CourseSearchTool: search text must land in the tool message."""
    mock_store.search.return_value = make_results(
        ["Servers expose tools and resources."], [{"course_title": "Intro to MCP", "lesson_number": 2}]
    )
    manager = ToolManager()
    manager.register_tool(CourseSearchTool(mock_store))
    groq_create.side_effect = [
        tool_call_response([("call_1", SEARCH, {"query": "what do servers expose"})]),
        text_response("Tools and resources [1]."),
    ]
    answer = generator.generate_response("Q", tools=manager.get_tool_definitions(), tool_manager=manager)
    assert answer == "Tools and resources [1]."
    tool_msg = call_kwargs(groq_create, 1)["messages"][3]
    assert tool_msg["content"] == "[1] Intro to MCP - Lesson 2\nServers expose tools and resources."
    assert manager.get_last_sources()[0]["label"] == "Intro to MCP - Lesson 2"


# --------------------------------------------------------------------------- #
# Failure handling: none of these may escape as an exception (-> HTTP 500)
# --------------------------------------------------------------------------- #
def test_tool_use_failed_on_first_call_is_handled(generator, groq_create, tool_manager):
    groq_create.side_effect = tool_use_failed_error()
    answer = generator.generate_response("Q", tools=TOOLS, tool_manager=tool_manager)
    assert isinstance(answer, str) and answer


def test_tool_use_failed_on_follow_up_call_is_handled(generator, groq_create, tool_manager):
    groq_create.side_effect = [
        tool_call_response([("call_1", SEARCH, {"query": "MCP"})]),
        tool_use_failed_error(),
        text_response("recovered"),  # available if the generator retries
    ]
    answer = generator.generate_response("Q", tools=TOOLS, tool_manager=tool_manager)
    assert isinstance(answer, str) and answer


def test_malformed_arguments_with_real_tool_do_not_raise(generator, groq_create, mock_store):
    manager = ToolManager()
    manager.register_tool(CourseSearchTool(mock_store))
    groq_create.side_effect = [
        tool_call_response([("call_1", SEARCH, '{"query": "MCP"')]),  # truncated JSON
        text_response("answer"),
    ]
    assert generator.generate_response("Q", tools=TOOLS, tool_manager=manager) == "answer"


def test_tool_exception_does_not_raise(generator, groq_create, mock_store):
    mock_store.search.side_effect = RuntimeError("chroma exploded")
    manager = ToolManager()
    manager.register_tool(CourseSearchTool(mock_store))
    groq_create.side_effect = [
        tool_call_response([("call_1", SEARCH, {"query": "MCP"})]),
        text_response("answer"),
    ]
    assert generator.generate_response("Q", tools=TOOLS, tool_manager=manager) == "answer"
