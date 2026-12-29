from datetime import datetime, timezone
from zoneinfo import ZoneInfo

UTC = ZoneInfo("UTC")
KARACHI = ZoneInfo("Asia/Karachi")


def utc_now_hour() -> datetime:
    now = datetime.now(timezone.utc)
    return now.replace(minute=0, second=0, microsecond=0)


def to_karachi_str(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(KARACHI).strftime("%Y-%m-%d %H:%M %Z")