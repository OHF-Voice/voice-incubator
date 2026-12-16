import datetime as dt

import pytest

from voice_incubator.skills import clock


@pytest.fixture(autouse=True)
def clock_now(monkeypatch):
    """The clock skill's now, the same in every test: 4:20 PM, so 45 minutes
    from now is 5:05 PM and 5 PM is 40 minutes away."""
    monkeypatch.setattr(clock, "now", lambda: dt.datetime(2026, 10, 28, 16, 20))


def pytest_terminal_summary(terminalreporter) -> None:
    """Every wake word clip's verdict in one table (``test_wake_audio.py``),
    so that a run says which reports the verifier now gets right, and not
    only which it does not."""
    rows = sorted(
        (
            value
            for reports in terminalreporter.stats.values()
            for report in reports
            if getattr(report, "when", None) == "call"
            for name, value in getattr(report, "user_properties", ())
            if name == "wake_audio"
        ),
        key=lambda row: row["clip"],
    )
    if not rows:
        return
    columns = ("result", "clip", "now", "scores", "was")
    widths = {column: max(len(column), *(len(str(row[column])) for row in rows)) for column in columns}
    terminalreporter.section("wake word audio")
    for row in ({column: column for column in columns}, *rows):
        terminalreporter.write_line("  ".join(f"{row[column]!s:<{widths[column]}}" for column in columns).rstrip())
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (row["clip"].split("/")[0], row["result"])
        counts[key] = counts.get(key, 0) + 1
    terminalreporter.write_line(", ".join(f"{word} {result}: {count}" for (word, result), count in sorted(counts.items())))
