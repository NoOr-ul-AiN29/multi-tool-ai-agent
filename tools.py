"""
tools.py
--------
Contains the three tools the AI agent can use:
  1. search_web   — searches DuckDuckGo and returns top results
  2. save_note    — saves a note to notes.json with a timestamp
  3. send_email   — sends an email via Gmail SMTP
"""

import json
import os
import smtplib
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from ddgs import DDGS          # renamed from duckduckgo_search
from dotenv import load_dotenv

load_dotenv()

NOTES_FILE = os.path.join(os.path.dirname(__file__), "notes.json")


# ---------------------------------------------------------------------------
# Tool 1: Web Search
# ---------------------------------------------------------------------------

def search_web(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo and return the top results.
    """
    try:
        # Ensure max_results is always an int (model may pass it as a string)
        max_results = int(max_results)
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(r)

        if not results:
            return "No results found for that query."

        formatted = []
        for i, r in enumerate(results, start=1):
            title   = r.get("title", "No title")
            url     = r.get("href",  "No URL")
            snippet = r.get("body",  "No description")
            formatted.append(f"{i}. {title}\n   URL: {url}\n   {snippet}")

        return "\n\n".join(formatted)

    except Exception as e:
        return f"Error during web search: {str(e)}"


# ---------------------------------------------------------------------------
# Tool 2: Save Note
# ---------------------------------------------------------------------------

def save_note(title: str, content: str) -> str:
    """
    Save a note to notes.json with a timestamp.
    """
    try:
        if os.path.exists(NOTES_FILE):
            with open(NOTES_FILE, "r", encoding="utf-8") as f:
                try:
                    notes = json.load(f)
                except json.JSONDecodeError:
                    notes = []
        else:
            notes = []

        new_note = {
            "id":       len(notes) + 1,
            "title":    title,
            "content":  content,
            "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        notes.append(new_note)

        with open(NOTES_FILE, "w", encoding="utf-8") as f:
            json.dump(notes, f, indent=2, ensure_ascii=False)

        return f"Note saved successfully! (ID: {new_note['id']}, Title: \"{title}\")"

    except Exception as e:
        return f"Error saving note: {str(e)}"


# ---------------------------------------------------------------------------
# Tool 3: Send Email
# ---------------------------------------------------------------------------

def send_email(to: str, subject: str, body: str) -> str:
    """
    Send an email via Gmail SMTP.
    Requires GMAIL_ADDRESS and GMAIL_APP_PASSWORD in .env.
    """
    gmail_address  = os.getenv("GMAIL_ADDRESS")
    gmail_password = os.getenv("GMAIL_APP_PASSWORD")

    if not gmail_address or not gmail_password:
        return (
            "Email not sent: GMAIL_ADDRESS or GMAIL_APP_PASSWORD is missing from .env. "
            "Please configure your credentials."
        )

    try:
        message = MIMEMultipart()
        message["From"]    = gmail_address
        message["To"]      = to
        message["Subject"] = subject
        message.attach(MIMEText(body, "plain"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(gmail_address, gmail_password)
            server.sendmail(gmail_address, to, message.as_string())

        return f"Email sent successfully to {to} with subject \"{subject}\"."

    except smtplib.SMTPAuthenticationError:
        return (
            "Email not sent: Gmail authentication failed. "
            "Make sure you're using an App Password, not your regular password. "
            "Generate one at https://myaccount.google.com/apppasswords"
        )
    except smtplib.SMTPException as e:
        return f"Email not sent: SMTP error — {str(e)}"
    except Exception as e:
        return f"Email not sent: Unexpected error — {str(e)}"