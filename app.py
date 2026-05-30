"""
app.py
------
The FastAPI web server. Exposes three endpoints:

  GET  /        → Serves the chat UI (templates/index.html)
  POST /chat    → Receives a user message, runs the agent, returns the reply
  GET  /notes   → Returns all saved notes from notes.json

Run with:
    uvicorn app:app --reload
"""

import json
import os

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from agent import run_agent

# Load environment variables from .env
load_dotenv()

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Multi-Tool AI Agent",
    description="An AI agent that can search the web, save notes, and send emails.",
    version="1.0.0",
)

# Absolute path to index.html — no Jinja2 needed since the HTML has no
# template variables; we just serve the file directly.
HTML_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "index.html")

# Path to the notes storage file
NOTES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes.json")

# ---------------------------------------------------------------------------
# In-memory conversation history
# Each browser session shares this history for simplicity.
# (For production you'd use sessions or a database.)
# ---------------------------------------------------------------------------
conversation_history: list = []


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    """Incoming chat message from the user."""
    message: str


class ChatResponse(BaseModel):
    """Response sent back to the browser."""
    reply: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def index():
    """Serve the main chat UI directly as a static file — no Jinja2 required."""
    return FileResponse(HTML_FILE, media_type="text/html")


@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest):
    """
    Receive a user message, pass it to the agent, return the reply.

    The conversation history is kept in memory so the agent remembers
    the context of earlier messages in the same session.
    """
    global conversation_history

    user_message = body.message.strip()
    if not user_message:
        return ChatResponse(reply="Please enter a message.")

    try:
        reply, conversation_history = run_agent(user_message, conversation_history)
        return ChatResponse(reply=reply)

    except Exception as e:
        error_msg = f"Agent error: {str(e)}"
        return JSONResponse(status_code=500, content={"detail": error_msg})


@app.get("/notes")
async def get_notes():
    """
    Return all saved notes from notes.json.
    Returns an empty list if the file is missing or empty.
    """
    try:
        if not os.path.exists(NOTES_FILE):
            return JSONResponse(content=[])

        with open(NOTES_FILE, "r", encoding="utf-8") as f:
            try:
                notes = json.load(f)
            except json.JSONDecodeError:
                notes = []

        return JSONResponse(content=notes)

    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": f"Error reading notes: {str(e)}"})


@app.delete("/notes")
async def clear_notes():
    """Clear all saved notes (useful for testing)."""
    try:
        with open(NOTES_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)
        return JSONResponse(content={"message": "All notes cleared."})
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": str(e)})


@app.delete("/history")
async def clear_history():
    """Reset the conversation history (start a fresh chat session)."""
    global conversation_history
    conversation_history = []
    return JSONResponse(content={"message": "Conversation history cleared."})