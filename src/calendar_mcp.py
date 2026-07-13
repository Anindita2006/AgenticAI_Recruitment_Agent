"""
Real calendar integration via the Model Context Protocol (spec.md stretch
goal 14.2), replacing the mock `check_availability` tool with a live query
against a Google Calendar / Outlook / CalDAV MCP server.

Entirely optional and gated by env vars - mirrors how src/llm.py degrades
without OPENAI_API_KEY. If neither MCP_CALENDAR_SERVER_COMMAND (stdio, e.g.
a locally installed `google-calendar-mcp` server) nor MCP_CALENDAR_SERVER_URL
(streamable-HTTP/SSE) is set, or the round trip fails for any reason, this
module returns None and src/tools.py falls back to the deterministic mock -
the recruitment agent's behaviour is never blocked on calendar connectivity.

Contract with the MCP server: we call a "list events" style tool (name and
calendar id configurable) for the given week, expecting each returned event
to look like a Google Calendar API event - {"start": {"dateTime": ...} or
{"date": ...}, "end": {...}}. We treat those as "busy" and compute open
60-minute interview slots during business hours (09:00-17:00, Mon-Fri) in
the gaps. This matches the shape produced by the most common Google
Calendar MCP servers (e.g. list-events / search-events tools).
"""
import asyncio
import json
import os
import shlex
from datetime import datetime, timedelta, time as dt_time
from typing import Optional

from src.models import TimeSlot

BUSINESS_HOURS = (dt_time(9, 0), dt_time(17, 0))
SLOT_MINUTES = 60


def mcp_calendar_configured() -> bool:
    return bool(os.getenv("MCP_CALENDAR_SERVER_COMMAND") or os.getenv("MCP_CALENDAR_SERVER_URL"))


def _week_bounds(week: str) -> tuple[datetime, datetime]:
    start = datetime.strptime(week, "%Y-%m-%d")
    end = start + timedelta(days=5)  # Mon-Fri window
    return start, end


def _parse_event_datetime(endpoint: dict) -> Optional[datetime]:
    """Parse a Google-Calendar-style {"dateTime": ...} or {"date": ...} endpoint."""
    if not isinstance(endpoint, dict):
        return None
    if endpoint.get("dateTime"):
        raw = endpoint["dateTime"].replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(raw).replace(tzinfo=None)
        except ValueError:
            return None
    if endpoint.get("date"):
        try:
            return datetime.strptime(endpoint["date"], "%Y-%m-%d")
        except ValueError:
            return None
    return None


def _busy_periods_from_events(events: list) -> list[tuple[datetime, datetime]]:
    busy = []
    for event in events:
        if not isinstance(event, dict):
            continue
        start = _parse_event_datetime(event.get("start", {}))
        end = _parse_event_datetime(event.get("end", {}))
        if start and end:
            busy.append((start, end))
    return busy


def _compute_free_slots(week_start: datetime, busy: list[tuple[datetime, datetime]]) -> list[TimeSlot]:
    """Walk each business day and pick up to one free 60-minute slot per day."""
    slots = []
    for day_offset in range(5):  # Mon-Fri
        day = week_start + timedelta(days=day_offset)
        day_start = datetime.combine(day.date(), BUSINESS_HOURS[0])
        day_end = datetime.combine(day.date(), BUSINESS_HOURS[1])

        cursor = day_start
        while cursor + timedelta(minutes=SLOT_MINUTES) <= day_end:
            candidate_end = cursor + timedelta(minutes=SLOT_MINUTES)
            overlaps = any(cursor < b_end and candidate_end > b_start for b_start, b_end in busy)
            if not overlaps:
                slots.append(TimeSlot(
                    date=cursor.strftime("%Y-%m-%d"),
                    time=cursor.strftime("%H:%M"),
                    duration_minutes=SLOT_MINUTES,
                ))
                break  # one slot per day is enough to mirror the mock's granularity
            cursor += timedelta(minutes=30)

        if len(slots) >= 3:
            break

    return slots


def _extract_events_from_tool_result(result) -> list:
    """MCP tool results may carry structured JSON (structuredContent) or a
    text block containing JSON - handle either."""
    structured = getattr(result, "structuredContent", None)
    if structured:
        if isinstance(structured, list):
            return structured
        if isinstance(structured, dict):
            for key in ("events", "items", "results"):
                if key in structured and isinstance(structured[key], list):
                    return structured[key]

    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            for key in ("events", "items", "results"):
                if key in parsed and isinstance(parsed[key], list):
                    return parsed[key]
    return []


async def _fetch_availability_async(candidate_id: str, week: str) -> Optional[list[TimeSlot]]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    tool_name = os.getenv("MCP_CALENDAR_LIST_EVENTS_TOOL", "list-events")
    calendar_id = os.getenv("MCP_CALENDAR_ID", "primary")
    week_start, week_end = _week_bounds(week)

    arguments = {
        "calendarId": calendar_id,
        "timeMin": week_start.isoformat() + "Z",
        "timeMax": week_end.isoformat() + "Z",
    }

    server_url = os.getenv("MCP_CALENDAR_SERVER_URL")
    server_command = os.getenv("MCP_CALENDAR_SERVER_COMMAND")

    if server_url:
        from mcp.client.streamable_http import streamablehttp_client
        async with streamablehttp_client(server_url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
    elif server_command:
        parts = shlex.split(server_command)
        params = StdioServerParameters(command=parts[0], args=parts[1:])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
    else:
        return None

    events = _extract_events_from_tool_result(result)
    busy = _busy_periods_from_events(events)
    return _compute_free_slots(week_start, busy)


def fetch_availability(candidate_id: str, week: str) -> Optional[list[TimeSlot]]:
    """
    Sync entry point used by src/tools.py. Returns None (never raises) if
    the MCP calendar isn't configured or the round trip fails for any
    reason - the caller falls back to the deterministic mock slots.
    """
    if not mcp_calendar_configured():
        return None
    try:
        return asyncio.run(_fetch_availability_async(candidate_id, week))
    except Exception:
        return None
