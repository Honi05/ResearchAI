import time

import pytest

from radar.tracing.mcp_timing import ToolTimer, ToolTimingInterceptor


def test_measure_accumulates_per_tool() -> None:
    timer = ToolTimer()
    with timer.measure("search_papers"):
        time.sleep(0.01)
    with timer.measure("search_papers"):
        pass
    with timer.measure("kb_stats"):
        pass
    assert timer.calls == 3
    assert timer.total_ms >= 10.0
    assert set(timer.by_tool) == {"search_papers", "kb_stats"}
    assert timer.by_tool["search_papers"] >= 10.0
    assert timer.total_ms == pytest.approx(sum(timer.by_tool.values()))


def test_measure_records_time_when_call_raises() -> None:
    timer = ToolTimer()
    with pytest.raises(RuntimeError), timer.measure("get_paper"):
        raise RuntimeError("boom")
    assert timer.calls == 1
    assert "get_paper" in timer.by_tool


def test_plain_context_manager_and_reset() -> None:
    timer = ToolTimer()
    with timer as t:
        assert t is timer
    assert timer.calls == 1
    assert "tool" in timer.by_tool
    timer.reset()
    assert (timer.total_ms, timer.calls, timer.by_tool) == (0.0, 0, {})


async def test_interceptor_times_handler() -> None:
    timer = ToolTimer()
    interceptor = ToolTimingInterceptor(timer)

    class Request:
        name = "search_papers"

    async def handler(request: object) -> str:
        return "ok"

    result = await interceptor(Request(), handler)  # type: ignore[arg-type]
    assert result == "ok"
    assert timer.calls == 1
    assert "search_papers" in timer.by_tool
