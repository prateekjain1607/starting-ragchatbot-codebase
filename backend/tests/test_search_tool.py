"""Tests for CourseSearchTool.execute outputs and ToolManager dispatch."""
import pytest

from search_tools import CourseSearchTool, ToolManager
from conftest import make_results, SAMPLE_COURSE_TITLE, SAMPLE_COURSE_LINK

COURSE = "Intro to MCP"


@pytest.fixture
def tool(mock_store):
    return CourseSearchTool(mock_store)


@pytest.fixture
def manager(tool):
    m = ToolManager()
    m.register_tool(tool)
    return m


# --------------------------------------------------------------------------- #
# execute(): formatting and sources (mocked store)
# --------------------------------------------------------------------------- #
class TestExecuteFormatting:
    def test_formats_results_with_citation_numbers(self, tool, mock_store):
        mock_store.search.return_value = make_results(
            ["MCP uses a client-server model.", "Servers expose tools."],
            [{"course_title": COURSE, "lesson_number": 1}, {"course_title": COURSE, "lesson_number": 2}],
        )
        out = tool.execute(query="what is MCP")
        assert out == (
            f"[1] {COURSE} - Lesson 1\nMCP uses a client-server model.\n\n"
            f"[2] {COURSE} - Lesson 2\nServers expose tools."
        )

    def test_same_lesson_reuses_citation_number(self, tool, mock_store):
        mock_store.search.return_value = make_results(
            ["chunk a", "chunk b"],
            [{"course_title": COURSE, "lesson_number": 1}] * 2,
        )
        out = tool.execute(query="q")
        assert out.count(f"[1] {COURSE} - Lesson 1") == 2
        assert len(tool.last_sources) == 1

    def test_result_without_lesson_number(self, tool, mock_store):
        mock_store.search.return_value = make_results(["doc"], [{"course_title": COURSE}])
        assert tool.execute(query="q") == f"[1] {COURSE}\ndoc"
        assert tool.last_sources[0]["lesson"] is None

    def test_sources_use_lesson_link_and_title(self, tool, mock_store):
        mock_store.search.return_value = make_results(["doc"], [{"course_title": COURSE, "lesson_number": 1}])
        mock_store.get_lesson_metadata.return_value = {
            "lesson_number": 1, "lesson_title": "Why MCP", "lesson_link": "https://l/1"
        }
        tool.execute(query="q")
        assert tool.last_sources == [{
            "label": f"{COURSE} - Lesson 1", "course": COURSE, "lesson": 1,
            "lesson_title": "Why MCP", "url": "https://l/1",
        }]
        mock_store.get_course_link.assert_not_called()

    def test_sources_fall_back_to_course_link(self, tool, mock_store):
        mock_store.search.return_value = make_results(["doc"], [{"course_title": COURSE, "lesson_number": 3}])
        mock_store.get_course_link.return_value = "https://c"
        tool.execute(query="q")
        assert tool.last_sources[0]["url"] == "https://c"
        assert tool.last_sources[0]["lesson_title"] is None

    def test_numbering_continues_across_searches_until_reset(self, tool, manager, mock_store):
        mock_store.search.return_value = make_results(["a"], [{"course_title": COURSE, "lesson_number": 1}])
        tool.execute(query="first")
        mock_store.search.return_value = make_results(["b"], [{"course_title": COURSE, "lesson_number": 2}])
        assert tool.execute(query="second").startswith("[2] ")
        assert [s["lesson"] for s in manager.get_last_sources()] == [1, 2]

        manager.reset_sources()
        assert manager.get_last_sources() == []
        assert tool.execute(query="third").startswith("[1] ")


class TestExecuteArgumentsAndErrors:
    def test_passes_filters_to_store(self, tool, mock_store):
        tool.execute(query="tools", course_name="MCP", lesson_number=2)
        mock_store.search.assert_called_once_with(query="tools", course_name="MCP", lesson_number=2)

    def test_returns_store_error_verbatim(self, tool, mock_store):
        mock_store.search.return_value = make_results([], [], error="No course found matching 'xyz'")
        assert tool.execute(query="q", course_name="xyz") == "No course found matching 'xyz'"
        assert tool.last_sources == []

    @pytest.mark.parametrize("kwargs, expected", [
        ({}, "No relevant content found."),
        ({"course_name": "MCP"}, "No relevant content found in course 'MCP'."),
        ({"lesson_number": 2}, "No relevant content found in lesson 2."),
        ({"course_name": "MCP", "lesson_number": 2}, "No relevant content found in course 'MCP' in lesson 2."),
        ({"lesson_number": 0}, "No relevant content found in lesson 0."),
    ])
    def test_empty_results_message(self, tool, kwargs, expected):
        assert tool.execute(query="q", **kwargs) == expected


# --------------------------------------------------------------------------- #
# ToolManager
# --------------------------------------------------------------------------- #
class TestToolManager:
    def test_registers_tool_by_function_name(self, manager, tool):
        assert manager.tools == {"search_course_content": tool}

    def test_definition_is_openai_function_format(self, manager):
        [definition] = manager.get_tool_definitions()
        assert definition["type"] == "function"
        fn = definition["function"]
        assert fn["name"] == "search_course_content"
        assert fn["parameters"]["required"] == ["query"]
        assert set(fn["parameters"]["properties"]) == {"query", "course_name", "lesson_number"}

    def test_unknown_tool(self, manager):
        assert manager.execute_tool("browser.search", query="x") == "Tool 'browser.search' not found"

    def test_dispatches_to_tool(self, manager, mock_store):
        mock_store.search.return_value = make_results(["doc"], [{"course_title": COURSE}])
        assert manager.execute_tool("search_course_content", query="q") == f"[1] {COURSE}\ndoc"

    # The model controls these arguments. A bad call must come back as text the
    # model can read, not as an exception that turns the request into a 500.
    def test_unexpected_argument_does_not_raise(self, manager):
        result = manager.execute_tool("search_course_content", query="q", course="MCP")
        assert isinstance(result, str)

    def test_missing_query_does_not_raise(self, manager):
        result = manager.execute_tool("search_course_content", course_name="MCP")
        assert isinstance(result, str)

    def test_tool_exception_does_not_raise(self, manager, mock_store):
        mock_store.search.side_effect = RuntimeError("chroma exploded")
        result = manager.execute_tool("search_course_content", query="q")
        assert isinstance(result, str) and "chroma exploded" in result


# --------------------------------------------------------------------------- #
# execute() against a real ChromaDB with a sample course
# --------------------------------------------------------------------------- #
class TestExecuteWithRealStore:
    @pytest.fixture
    def real_tool(self, real_store):
        return CourseSearchTool(real_store)

    def test_content_query_returns_course_text(self, real_tool):
        out = real_tool.execute(query="What is a vector database?")
        assert "[1] " in out
        assert "vector database" in out.lower()
        assert real_tool.last_sources and real_tool.last_sources[0]["course"] == SAMPLE_COURSE_TITLE

    def test_fuzzy_course_name_resolves(self, real_tool):
        out = real_tool.execute(query="fixtures", course_name="retrieval testing")
        assert SAMPLE_COURSE_TITLE in out

    def test_lesson_filter_limits_results(self, real_tool):
        real_tool.execute(query="fixtures", course_name="retrieval", lesson_number=2)
        assert {s["lesson"] for s in real_tool.last_sources} == {2}
        assert real_tool.last_sources[0]["url"] == "https://example.com/courses/testing-retrieval/lesson/2"
        assert real_tool.last_sources[0]["lesson_title"] == "Writing Pytest Fixtures"

    def test_lesson_number_as_string_still_matches(self, real_tool):
        # Models sometimes send "2" instead of 2; Chroma compares types strictly.
        real_tool.execute(query="fixtures", lesson_number="2")
        assert {s["lesson"] for s in real_tool.last_sources} == {2}

    def test_course_link_on_catalog(self, real_store):
        assert real_store.get_course_link(SAMPLE_COURSE_TITLE) == SAMPLE_COURSE_LINK
