# ovat/agent/own_loop.py
"""Ending the event loop an async framework engine owns."""
import asyncio

CLOSE_SECONDS = 3.0


def close_loop(loop: asyncio.AbstractEventLoop | None, *clients) -> None:
    """Close `clients` (async HTTP clients) inside their loop, then the loop.

    Closing only the loop left the connections to the garbage collector,
    which then had no loop to close them in: "Event loop is closed" and its
    traceback were printed over the TUI some time after an engine switch.
    Never raises, and does nothing to a loop that is still running."""
    if loop is None or loop.is_closed() or loop.is_running():
        return

    async def end() -> None:
        for client in clients:
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    done = close()
                    if asyncio.iscoroutine(done):
                        await asyncio.wait_for(done, CLOSE_SECONDS)
                except Exception:
                    pass
        left = [t for t in asyncio.all_tasks()
                if t is not asyncio.current_task()]
        for task in left:
            task.cancel()
        if left:
            await asyncio.wait(left, timeout=CLOSE_SECONDS)
    try:
        loop.run_until_complete(end())
        loop.run_until_complete(loop.shutdown_asyncgens())
    except Exception:
        pass
    finally:
        try:
            loop.close()
        except Exception:
            pass
