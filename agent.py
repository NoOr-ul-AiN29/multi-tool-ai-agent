"""
agent.py
--------
The AI agent core — powered by Groq (free tier).
Uses llama-3.3-70b-versatile which is the current recommended model for tool use.
"""

import json
import os
import time

from dotenv import load_dotenv
from groq import Groq, BadRequestError

from tools import search_web, save_note, send_email

# Load environment variables
load_dotenv()

# Validate API key on startup
api_key = os.getenv("GROQ_API_KEY")
if not api_key or api_key == "your_groq_api_key_here":
    raise RuntimeError(
        "\n❌  GROQ_API_KEY is missing or still set to the placeholder value.\n"
        "   Get a free key at: https://console.groq.com\n"
        "   Then add it to your .env file: GROQ_API_KEY=gsk_...\n"
    )

# Initialise the Groq client
client = Groq(api_key=api_key)

# llama-3.3-70b-versatile is the current recommended model for tool use on Groq
# (llama3-groq-70b-8192-tool-use-preview was deprecated on Jan 6, 2025)
MODEL = "llama-3.3-70b-versatile"

# ---------------------------------------------------------------------------
# Tool definitions (OpenAI-compatible JSON schema format)
# Note: tool is named "web_search" (not "search_web") to reduce the chance of
# the known malformed-output bug in llama-3.3-70b-versatile.
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the internet using DuckDuckGo and return top results. "
                "Use when the user asks about current events or needs up-to-date information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up on the web.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": (
                "Save a note to local storage (notes.json). "
                "Use when the user wants to save or remember some information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "A short descriptive title for the note.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The full content or body of the note.",
                    },
                },
                "required": ["title", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": (
                "Send an email to a recipient using Gmail. "
                "Use when the user wants to send an email."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "The recipient's email address.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "The subject line of the email.",
                    },
                    "body": {
                        "type": "string",
                        "description": "The plain-text body content of the email.",
                    },
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
]

# Map tool names → actual Python functions
# "web_search" key maps to the search_web function in tools.py
AVAILABLE_TOOLS = {
    "web_search": search_web,
    "save_note": save_note,
    "send_email": send_email,
}

SYSTEM_PROMPT = (
    "You are a helpful AI assistant with three tools: "
    "web_search (to search the internet), "
    "save_note (to save notes locally), and "
    "send_email (to send emails via Gmail). "
    "Use these tools when appropriate to fulfil the user's request. "
    "Always be concise and friendly."
)


# ---------------------------------------------------------------------------
# Helper: call the Groq API with retry on malformed tool output
# ---------------------------------------------------------------------------

def _call_with_retry(messages: list, max_retries: int = 3) -> object:
    """
    Call the Groq chat completions API and retry up to max_retries times.
    Handles two failure modes of llama-3.3-70b-versatile:
      1. Groq rejects the call server-side with a 400 tool_use_failed error.
      2. The model returns unparseable JSON in tool call arguments.
    """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
                parallel_tool_calls=False,  # prevents malformed multi-tool output
            )
        except BadRequestError as e:
            # Groq rejected the malformed function call server-side (400 error)
            if "tool_use_failed" in str(e) and attempt < max_retries - 1:
                time.sleep(0.5)
                continue
            raise  # re-raise on last attempt or for unrelated errors

        msg = response.choices[0].message

        # No tool call → it's a final text reply, return immediately
        if not msg.tool_calls:
            return response

        # Validate that all tool call arguments are proper JSON
        all_valid = True
        for tc in msg.tool_calls:
            try:
                json.loads(tc.function.arguments)
            except (json.JSONDecodeError, Exception):
                all_valid = False
                break

        if all_valid:
            return response

        # Malformed JSON in arguments — retry after short pause
        if attempt < max_retries - 1:
            time.sleep(0.5)

    # Return whatever we have on the final attempt
    return response


# ---------------------------------------------------------------------------
# Main agent function
# ---------------------------------------------------------------------------

def run_agent(user_message: str, conversation_history: list) -> tuple[str, list]:
    """
    Run the AI agent for one user turn.

    Args:
        user_message:         The latest message from the user.
        conversation_history: List of previous messages (role/content dicts).
                              Pass [] for the first message.

    Returns:
        (reply string, updated conversation history list)
    """

    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + conversation_history
        + [{"role": "user", "content": user_message}]
    )

    # Agentic loop — keep going while the model requests tool calls
    while True:
        response = _call_with_retry(messages)
        response_message = response.choices[0].message

        # Case 1: model wants to call one or more tools
        if response_message.tool_calls:
            messages.append(response_message)

            for tool_call in response_message.tool_calls:
                tool_name = tool_call.function.name

                try:
                    tool_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    tool_args = {}

                if tool_name in AVAILABLE_TOOLS:
                    try:
                        result = AVAILABLE_TOOLS[tool_name](**tool_args)
                    except Exception as e:
                        result = f"Tool error: {str(e)}"
                else:
                    result = f"Unknown tool: {tool_name}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result),
                })

        # Case 2: model has a final text answer
        else:
            final_reply = response_message.content or "Task completed."

            updated_history = (
                conversation_history
                + [{"role": "user", "content": user_message}]
                + [{"role": "assistant", "content": final_reply}]
            )

            return final_reply, updated_history