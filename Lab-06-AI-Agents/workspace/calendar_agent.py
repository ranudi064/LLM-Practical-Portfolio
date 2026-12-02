import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_core.tools import tool

from memory_agent import calculate, chat_loop, search_student_memory
from rag_agent import search_university_knowledge

SCOPES = ["https://www.googleapis.com/auth/calendar"]
TZ = "Asia/Colombo"


def get_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as f:
            f.write(creds.to_json())
    return build("calendar", "v3", credentials=creds)


@tool
def get_todays_schedule() -> str:
    
    now = datetime.now(ZoneInfo(TZ))
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)
    events = (get_service().events()
              .list(calendarId="primary", timeMin=start.isoformat(),
                    timeMax=end.isoformat(), singleEvents=True, orderBy="startTime")
              .execute().get("items", []))
    if not events:
        return "No events scheduled today."
    return "\n".join(
        f"{e['start'].get('dateTime', e['start'].get('date'))} - {e.get('summary', '(no title)')}"
        for e in events)


@tool
def create_calendar_event(summary: str, start: str, end: str) -> str:
 
    try:
        datetime.fromisoformat(start)
        datetime.fromisoformat(end)
    except ValueError:
        return "Invalid date format. Use YYYY-MM-DDTHH:MM:SS (e.g. 2026-11-15T14:00:00)."
    print(f"\n[APPROVAL NEEDED] Create '{summary}' from {start} to {end}?")
    if input("Approve? (y/n): ").strip().lower() != "y":
        return "The user declined. The event was NOT created."
    body = {"summary": summary,
            "start": {"dateTime": start, "timeZone": TZ},
            "end": {"dateTime": end, "timeZone": TZ}}
    ev = get_service().events().insert(calendarId="primary", body=body).execute()
    return f"Event created: {ev.get('summary')} ({ev.get('htmlLink')})"


def build_prompt() -> str:
    now = datetime.now(ZoneInfo(TZ)).strftime("%A %Y-%m-%d %H:%M")
    return (
        f"You are an intelligent university assistant. Current date/time in Sri Lanka: {now}.\n"
        "- get_todays_schedule: when asked about today's calendar.\n"
        "- create_calendar_event: when asked to schedule something. Convert words like "
        "'tomorrow 2pm' into ISO datetimes using the current date above. If the end time "
        "is missing, assume 1 hour.\n"
        "- search_university_knowledge: university/programme questions.\n"
        "- search_student_memory: personal details told earlier.\n"
        "- calculate: arithmetic.\n"
        "For greetings and general chat, answer directly without tools."
    )


if __name__ == "__main__":
    chat_loop([calculate, search_student_memory, search_university_knowledge,
               get_todays_schedule, create_calendar_event],
              build_prompt(), "UNIVERSITY AI AGENT + GOOGLE CALENDAR")