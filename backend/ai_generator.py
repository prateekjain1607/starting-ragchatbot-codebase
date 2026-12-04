# import anthropic
import json
from groq import Groq, BadRequestError
from typing import List, Optional, Dict, Any

class AIGenerator:
    """Handles interactions with GROQ API for generating responses"""
    
    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to a comprehensive search tool for course information.

Search Tool Usage:
- Use the search tool **only** for questions about specific course content or detailed educational materials
- **One search per query maximum**
- Synthesize search results into accurate, fact-based responses
- Search results are numbered like [1], [2]. Cite them by putting the number in square brackets right after the statement it supports, e.g. "MCP uses a client-server architecture [1]." Use only numbers that appear in the results; never invent citations or add a reference list
- If search yields no results, state this clearly without offering alternatives

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without searching
- **Course-specific questions**: Search first, then answer
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, search explanations, or question-type analysis
 - Do not mention "based on the search results"


All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""
    
    def __init__(self, api_key: str, model: str):
        # self.client = anthropic.Anthropic(api_key=api_key)
        self.client = Groq(api_key=api_key)
        self.model = model
        
        # Pre-build base API parameters
        self.base_params = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 800
        }
    
    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None) -> str:
        """
        Generate AI response with optional tool usage and conversation context.
        
        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools
            
        Returns:
            Generated response as string
        """
        
        
        # Build system content efficiently - avoid string ops when possible
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history 
            else self.SYSTEM_PROMPT
        )
        
        # Groq (OpenAI-compatible) takes the system prompt as the first message
        api_params = {
            **self.base_params,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": query}
            ]
        }
        
        # Add tools if available
        if tools:
            api_params["tools"] = tools
            api_params["tool_choice"] = "auto"
        
        
        # Get response from Groq
        response = self._create(**api_params)
        if response is None:
            return self.FALLBACK_MESSAGE
        choice = response.choices[0]
        
        # Handle tool execution if needed
        if choice.finish_reason == "tool_calls" and choice.message.tool_calls and tool_manager:
            return self._handle_tool_execution(choice.message, api_params, tool_manager)
        
        # Return direct response
        return choice.message.content or ""
    
    # Maximum number of tool-calling rounds before forcing a final answer
    MAX_TOOL_ROUNDS = 3

    # Returned when Groq keeps rejecting the model's tool calls
    FALLBACK_MESSAGE = "Sorry, I couldn't complete that search. Please try rephrasing your question."

    def _create(self, **params):
        """Call Groq, retrying once on 400 tool_use_failed.

        Groq returns tool_use_failed when the model emits a malformed tool call or
        calls a tool that was not offered. That is a model sampling error, so a
        retry usually succeeds. Returns None if it fails twice; other errors raise.
        """
        for _ in range(2):
            try:
                return self.client.chat.completions.create(**params)
            except BadRequestError as e:
                if "tool_use_failed" not in str(e) and "tool_use_failed" not in str(e.body):
                    raise
        return None

    def _handle_tool_execution(self, assistant_message, base_params: Dict[str, Any], tool_manager):
        """
        Execute tool calls and keep the conversation going until the model answers.
        
        Groq rejects a request where the model calls a tool that was not offered,
        so tools stay available on follow-up calls (the model may need a second
        search). After MAX_TOOL_ROUNDS, a final answer is requested without tools.
        
        Args:
            assistant_message: The assistant message containing tool calls
            base_params: Base API parameters (messages, tools, tool_choice)
            tool_manager: Manager to execute tools
            
        Returns:
            Final response text after tool execution
        """
        messages = base_params["messages"].copy()
        
        for _ in range(self.MAX_TOOL_ROUNDS):
            self._append_tool_round(messages, assistant_message, tool_manager)
            
            # Follow-up call with tools still available
            response = self._create(**{**base_params, "messages": messages})
            if response is None:
                return self.FALLBACK_MESSAGE
            choice = response.choices[0]
            if not (choice.finish_reason == "tool_calls" and choice.message.tool_calls):
                return choice.message.content or ""
            assistant_message = choice.message
        
        # Too many rounds: run the last requested tools, then ask for an answer without tools
        self._append_tool_round(messages, assistant_message, tool_manager)
        messages.append({
            "role": "user",
            "content": "Answer the original question now using the search results above. Do not call any tools."
        })
        final_response = self._create(**self.base_params, messages=messages)
        if final_response is None:
            return self.FALLBACK_MESSAGE
        return final_response.choices[0].message.content or ""
    
    @staticmethod
    def _append_tool_round(messages: List[Dict[str, Any]], assistant_message, tool_manager):
        """Append the assistant's tool calls and each tool's result to messages."""
        messages.append({
            "role": "assistant",
            "content": assistant_message.content or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments
                    }
                }
                for call in assistant_message.tool_calls
            ]
        })
        
        for call in assistant_message.tool_calls:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_result = tool_manager.execute_tool(call.function.name, **arguments)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": tool_result
            })


# ---------------------------------------------------------------------------
# OPTIONAL: Anthropic Claude API version of the generator.
#
# The app uses Groq by default (AIGenerator above). To use Claude instead:
#   1. Uncomment `import anthropic` at the top of this file and the class below.
#   2. In backend/rag_system.py, use ClaudeAIGenerator instead of AIGenerator
#      (the import and constructor lines are there, commented out).
#   3. In backend/config.py, uncomment ANTHROPIC_API_KEY and ANTHROPIC_MODEL.
#   4. Put a Claude API key in .env: ANTHROPIC_API_KEY=sk-ant-...
#
# Same interface as AIGenerator, and it takes the same Groq/OpenAI-format tool
# definitions from ToolManager, converting them to Claude's format itself, so
# nothing else in the app has to change.
#
# Notes for current Claude models (claude-opus-5-5):
#   - No `temperature` parameter: it is rejected with a 400.
#   - Thinking is always on, so the full `response.content` (including thinking
#     blocks) is sent back on each tool round, unchanged.
#   - Forced tool_choice ("any"/"tool") is rejected; only "auto"/"none" are used.
#   - `fallbacks: "default"` (beta) re-runs a request on another model if a
#     safety classifier declines it. Remove `betas` and `extra_body` to opt out.
#   - If the pinned SDK version rejects a parameter, upgrade it:
#     uv add "anthropic>=1"
# ---------------------------------------------------------------------------
#
# class ClaudeAIGenerator:
#     """Handles interactions with Anthropic's Claude API for generating responses"""
#
#     SYSTEM_PROMPT = AIGenerator.SYSTEM_PROMPT
#     MAX_TOOL_ROUNDS = AIGenerator.MAX_TOOL_ROUNDS
#     FALLBACK_MESSAGE = AIGenerator.FALLBACK_MESSAGE
#     REFUSAL_MESSAGE = "Sorry, I can't help with that request."
#
#     def __init__(self, api_key: str, model: str):
#         self.client = anthropic.Anthropic(api_key=api_key)
#         self.model = model
#
#     def generate_response(self, query: str,
#                           conversation_history: Optional[str] = None,
#                           tools: Optional[List] = None,
#                           tool_manager=None) -> str:
#         """Generate a response, running tool calls for up to MAX_TOOL_ROUNDS rounds."""
#         system_content = (
#             f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
#             if conversation_history
#             else self.SYSTEM_PROMPT
#         )
#
#         params: Dict[str, Any] = {
#             "model": self.model,
#             "max_tokens": 16000,
#             "system": system_content,
#             "betas": ["server-side-fallback-2026-07-01"],
#             "extra_body": {"fallbacks": "default"},
#         }
#         if tools:
#             params["tools"] = [self._to_claude_tool(t) for t in tools]
#             params["tool_choice"] = {"type": "auto"}
#
#         messages: List[Dict[str, Any]] = [{"role": "user", "content": query}]
#
#         for round_num in range(self.MAX_TOOL_ROUNDS + 1):
#             # Last round: keep the tools defined (the history has tool_use blocks)
#             # but don't allow new calls, so the model has to answer.
#             if tools and round_num == self.MAX_TOOL_ROUNDS:
#                 params["tool_choice"] = {"type": "none"}
#
#             response = self.client.beta.messages.create(messages=messages, **params)
#
#             if response.stop_reason == "refusal":
#                 return self.REFUSAL_MESSAGE
#             if response.stop_reason != "tool_use" or not tool_manager:
#                 return self._text(response)
#
#             # Send the whole assistant turn back (thinking blocks included)
#             messages.append({"role": "assistant", "content": response.content})
#
#             # All tool results go back together in one user message
#             tool_results = [
#                 {
#                     "type": "tool_result",
#                     "tool_use_id": block.id,
#                     "content": tool_manager.execute_tool(block.name, **block.input),
#                 }
#                 for block in response.content
#                 if block.type == "tool_use"
#             ]
#             messages.append({"role": "user", "content": tool_results})
#
#         return self.FALLBACK_MESSAGE
#
#     @staticmethod
#     def _to_claude_tool(tool_def: Dict[str, Any]) -> Dict[str, Any]:
#         """Convert a Groq/OpenAI tool definition to Claude's format."""
#         fn = tool_def.get("function", tool_def)
#         return {
#             "name": fn["name"],
#             "description": fn.get("description", ""),
#             "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
#         }
#
#     @staticmethod
#     def _text(response) -> str:
#         """Join the text blocks of a response (skips thinking blocks)."""
#         return "".join(block.text for block in response.content if block.type == "text")
