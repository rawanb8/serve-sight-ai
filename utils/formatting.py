def playback_time(seconds):
    milliseconds = max(0, round(seconds * 1000))
    minutes, remaining = divmod(milliseconds, 60_000)
    whole, fraction = divmod(remaining, 1000)
    suffix = f".{fraction:03d}".rstrip("0") if fraction else ""
    return f"{minutes:02d}:{whole:02d}{suffix}"
