from typing import Dict, Any, Optional, Protocol
from abc import ABC, abstractmethod
from vector_store import VectorStore, SearchResults


class Tool(ABC):
    """Abstract base class for all tools"""
    
    @abstractmethod
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        pass
    
    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Execute the tool with given parameters"""
        pass


class CourseSearchTool(Tool):
    """Tool for searching course content with semantic course name matching"""
    
    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        self.last_sources = []  # Track sources from last search
    
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Groq (OpenAI-compatible) tool definition for this tool"""
        return {
            "type": "function",
            "function": {
                "name": "search_course_content",
                "description": "Search course materials with smart course name matching and lesson filtering",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to search for in the course content"
                        },
                        "course_name": {
                            "type": "string",
                            "description": "Course title (partial matches work, e.g. 'MCP', 'Introduction')"
                        },
                        "lesson_number": {
                            "type": "integer",
                            "description": "Specific lesson number to search within (e.g. 1, 2, 3)"
                        }
                    },
                    "required": ["query"]
                }
            }
        }
    
    def execute(self, query: str, course_name: Optional[str] = None, lesson_number: Optional[int] = None) -> str:
        """
        Execute the search tool with given parameters.
        
        Args:
            query: What to search for
            course_name: Optional course filter
            lesson_number: Optional lesson filter
            
        Returns:
            Formatted search results or error message
        """
        
        # Models sometimes send the lesson number as a string ("2"); Chroma
        # compares metadata types strictly, so "2" would silently match nothing.
        if lesson_number is not None:
            try:
                lesson_number = int(lesson_number)
            except (TypeError, ValueError):
                return f"Invalid lesson_number '{lesson_number}': it must be a whole number."

        # Use the vector store's unified search interface
        results = self.store.search(
            query=query,
            course_name=course_name,
            lesson_number=lesson_number
        )
        
        # Handle errors
        if results.error:
            return results.error
        
        # Handle empty results
        if results.is_empty():
            filter_info = ""
            if course_name:
                filter_info += f" in course '{course_name}'"
            if lesson_number is not None:
                filter_info += f" in lesson {lesson_number}"
            return f"No relevant content found{filter_info}."
        
        # Format and return results
        return self._format_results(results)
    
    def _format_results(self, results: SearchResults) -> str:
        """Format search results with numbered citation markers.

        Each unique course/lesson gets one citation number. Numbers keep counting
        across several searches in the same query (last_sources is only cleared by
        ToolManager.reset_sources()), so [n] in the answer always maps to sources[n-1].
        """
        formatted = []

        for doc, meta in zip(results.documents, results.metadata):
            course_title = meta.get('course_title', 'unknown')
            lesson_num = meta.get('lesson_number')

            label = course_title
            if lesson_num is not None:
                label += f" - Lesson {lesson_num}"

            number = self._citation_number(label, course_title, lesson_num)
            formatted.append(f"[{number}] {label}\n{doc}")

        return "\n\n".join(formatted)

    def _citation_number(self, label: str, course_title: str, lesson_num: Optional[int]) -> int:
        """Return the citation number for a source, registering it if new."""
        for index, source in enumerate(self.last_sources):
            if source["label"] == label:
                return index + 1

        url = None
        lesson_title = None
        if lesson_num is not None:
            lesson = self.store.get_lesson_metadata(course_title, lesson_num)
            if lesson:
                url = lesson.get("lesson_link")
                lesson_title = lesson.get("lesson_title")
        if not url:
            url = self.store.get_course_link(course_title)

        self.last_sources.append({
            "label": label,
            "course": course_title,
            "lesson": lesson_num,
            "lesson_title": lesson_title,
            "url": url
        })
        return len(self.last_sources)

class ToolManager:
    """Manages available tools for the AI"""
    
    def __init__(self):
        self.tools = {}
    
    def register_tool(self, tool: Tool):
        """Register any tool that implements the Tool interface"""
        tool_def = tool.get_tool_definition()
        tool_name = tool_def.get("function", {}).get("name")
        if not tool_name:
            raise ValueError("Tool must have a 'name' in its definition")
        self.tools[tool_name] = tool

    
    def get_tool_definitions(self) -> list:
        """Get all tool definitions for Anthropic tool calling"""
        return [tool.get_tool_definition() for tool in self.tools.values()]
    
    def execute_tool(self, tool_name: str, **kwargs) -> str:
        """Execute a tool by name with the arguments the model sent.

        The arguments come from the model, so they are checked against the tool's
        schema, and any failure is returned as text the model can read rather
        than raised (an exception here would turn the whole request into a 500).
        """
        if tool_name not in self.tools:
            return f"Tool '{tool_name}' not found"

        tool = self.tools[tool_name]
        schema = tool.get_tool_definition().get("function", {}).get("parameters", {})
        allowed = schema.get("properties", {})
        arguments = {k: v for k, v in kwargs.items() if k in allowed and v is not None}

        missing = [name for name in schema.get("required", []) if name not in arguments]
        if missing:
            return f"Tool error: missing required argument(s): {', '.join(missing)}"

        try:
            return tool.execute(**arguments)
        except Exception as e:
            return f"Tool error: {e}"
    
    def get_last_sources(self) -> list:
        """Get sources from the last search operation"""
        # Check all tools for last_sources attribute
        for tool in self.tools.values():
            if hasattr(tool, 'last_sources') and tool.last_sources:
                return tool.last_sources
        return []

    def reset_sources(self):
        """Reset sources from all tools that track sources"""
        for tool in self.tools.values():
            if hasattr(tool, 'last_sources'):
                tool.last_sources = []