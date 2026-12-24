# Changed by OVAT from Mistral Vibe (commit 4ae5c59). See NOTICE.
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse
from uuid import uuid4

from textual.widget import Widget

from ovat.tui.vibe.app_server import AppServerConnectionClosed
from ovat.tui.vibe.app_server.models import (
    FileImageSource,
    ImageAttachment,
    InlineImageSource,
    MentionStats,
    PreparedPrompt,
    PublicMessageEntry,
    PublicQueuedTurn,
    PublicSessionState,
    PublicTurnQueue,
    SessionImageContentBlock,
    SessionTextContentBlock,
    TurnUserInputEntry,
)
from ovat.tui.vibe.app_server.protocol import AppServerResponseError
from ovat.tui.vibe.cli.textual_ui.widgets.messages import QueueHeaderMessage, UserMessage
from ovat.tui.vibe.observability.logging import logger
from ovat.tui.vibe.utils.paths import file_uri_to_path

if TYPE_CHECKING:
    from ovat.tui.vibe.cli.commands import Command


def _queued_turn_user_entry(queued_turn: PublicQueuedTurn) -> TurnUserInputEntry | None:
    return next(
        (
            entry
            for entry in reversed(queued_turn.entries)
            if isinstance(entry, TurnUserInputEntry)
        ),
        None,
    )


def _queued_image_attachment(block: SessionImageContentBlock) -> ImageAttachment:
    if block.uri.startswith("data:"):
        header, separator, data = block.uri.partition(",")
        if not separator or not header.endswith(";base64"):
            raise ValueError("Queued image URI is not base64 data")
        media_type = block.media_type or header[5:-7]
        if not media_type:
            raise ValueError("Queued image URI has no media type")
        return ImageAttachment(
            source=InlineImageSource(data=data),
            alias=block.alt_text or "image",
            mime_type=media_type,
        )

    parsed = urlparse(block.uri)
    if parsed.scheme not in {"", "file"}:
        raise ValueError(f"Queued image URI is not local: {block.uri!r}")
    path = file_uri_to_path(block.uri) if parsed.scheme == "file" else block.uri
    if block.media_type is None:
        raise ValueError("Queued image URI has no media type")
    return ImageAttachment(
        source=FileImageSource(path=path),
        alias=block.alt_text or Path(path).name or "image",
        mime_type=block.media_type,
    )


@dataclass(frozen=True, slots=True)
class _QueuedPrompt:
    content: str
    skill_name: str | None = None
    prepared_prompt: PreparedPrompt | None = None
    message_entry_id: str | None = None


@dataclass(frozen=True)
class QueuePorts:
    mount_and_scroll: Callable[..., Awaitable[None]]
    current_turn_queue: Callable[[], PublicTurnQueue]
    enqueue_turn: Callable[..., Awaitable[PublicQueuedTurn]]
    replace_queued_turn: Callable[..., Awaitable[PublicQueuedTurn | None]]
    remove_queued_turn: Callable[[str], Awaitable[bool]]
    resume_turn_queue: Callable[[], Awaitable[PublicTurnQueue]]
    steer_queued_turn: Callable[[str, str], Awaitable[None]]
    refresh_session_state: Callable[[], Awaitable[PublicSessionState]]
    turn_has_started: Callable[[str], bool]
    set_loading_queue_count: Callable[[int], None]
    send_mention_telemetry: Callable[[MentionStats, str | None], None]
    send_skill_telemetry: Callable[[str | None], None]


@dataclass(slots=True)
class _Pending:
    prompt: _QueuedPrompt
    widget: UserMessage


@dataclass(slots=True)
class _Block:
    """One waiting prompt: its widget and its own item in the server queue.
    ``item_id`` is ``None`` only until the enqueue returns."""

    prompt: _QueuedPrompt
    widget: UserMessage
    item_id: str | None = None

    @property
    def message_entry_id(self) -> str:
        return self.prompt.message_entry_id or ""


@dataclass(frozen=True, slots=True)
class _AtomicSteer:
    queue_item_id: str
    message_entry_id: str


class QueueController:
    """The prompts typed while the agent works, one server queue item each.

    Changed by OVAT: the copied client folded every waiting prompt into a
    single item, so two questions came back as one answer, and a waiting
    ``@name task`` behind another prompt lost its place at the start of the
    text and went to the main model instead of the subagent. Each prompt is
    its own turn now, in the order typed. Steering takes the oldest one.
    """

    def __init__(self, ports: QueuePorts) -> None:
        self._ports = ports
        self._server_queue = PublicTurnQueue()
        self._blocks: list[_Block] = []
        # Optimistic prompts sent while idle: rendered as normal messages and
        # promoted immediately.
        self._optimistic: dict[str, _Pending] = {}
        self._header: QueueHeaderMessage | None = None
        self._atomic_steer: _AtomicSteer | None = None
        self._atomic_steer_settled = asyncio.Event()
        self._atomic_steer_settled.set()
        # Serialize mutations so app-server events (sync / turn_started) cannot
        # interleave with an in-flight enqueue or replace.
        self._lock = asyncio.Lock()

    @property
    def header(self) -> QueueHeaderMessage | None:
        return self._header

    @property
    def paused(self) -> bool:
        return self._server_queue.paused

    @property
    def has_server_work(self) -> bool:
        return bool(self)

    @property
    def has_removable(self) -> bool:
        return self._atomic_steer is None and any(
            block.item_id is not None for block in self._blocks
        )

    @property
    def atomic_steer_in_flight(self) -> bool:
        return self._atomic_steer is not None

    def __bool__(self) -> bool:
        return bool(self._blocks) or bool(self._optimistic)

    def __len__(self) -> int:
        return len(self._blocks) + len(self._optimistic)

    def pin_target(self, messages_area: Widget) -> Widget | None:
        target: Widget | None = self._header
        if target is None:
            target = self._first_pending_widget()
        if target is not None and target.parent is messages_area:
            return target
        return None

    def quit_warning_extra(self) -> str:
        if not self:
            return ""
        count = len(self)
        plural = "s" if count != 1 else ""
        return f"{count} queued message{plural} will be discarded"

    def notify_busy_changed(self) -> None:
        self._push_loading_queue_count()

    async def enqueue_prompt(
        self,
        content: str,
        *,
        skill_name: str | None = None,
        prepared_prompt: PreparedPrompt | None = None,
        optimistic_start: bool = False,
    ) -> None:
        prompt = _QueuedPrompt(
            content=content,
            skill_name=skill_name,
            prepared_prompt=prepared_prompt,
            message_entry_id=str(uuid4()),
        )
        while True:
            await self._atomic_steer_settled.wait()
            async with self._lock:
                # Another steer can clear the event before this waiter acquires
                # the lock, so the state must be checked again while serialized.
                if self._atomic_steer is not None:
                    continue
                if optimistic_start and not self:
                    await self._enqueue_optimistic(prompt)
                else:
                    await self._enqueue_waiting(prompt)
                return

    async def sync_server_queue(self, queue: PublicTurnQueue) -> None:
        async with self._lock:
            await self._sync_server_queue_locked(queue)

    async def reconcile_snapshot(self, state: PublicSessionState) -> None:
        """Resolve an uncertain atomic steer from authoritative session state."""
        async with self._lock:
            steering = self._atomic_steer
            block = self._block_of(steering.queue_item_id) if steering else None
            if steering is not None and block is not None:
                steered = any(
                    isinstance(entry, PublicMessageEntry)
                    and entry.role == "user"
                    and entry.source == "turn_steer"
                    and entry.id == steering.message_entry_id
                    for entry in state.history or []
                )
                still_queued = any(
                    item.id == steering.queue_item_id for item in state.turn_queue.items
                )
                started = any(
                    turn.queue_item_id == steering.queue_item_id
                    for turn in state.turns or []
                )
                if steered:
                    await self._finish_atomic_steer_locked(block)
                elif still_queued:
                    self._clear_atomic_steer()
                elif started:
                    await self._turn_started_locked(steering.queue_item_id)
                else:
                    await self._discard(block)
            elif steering is not None:
                self._clear_atomic_steer()

            await self._sync_server_queue_locked(state.turn_queue)

    async def clear_server_queue(self) -> None:
        """Forget queued prompts after a server-side session reset."""
        async with self._lock:
            widgets = [block.widget for block in self._blocks]
            widgets.extend(pending.widget for pending in self._optimistic.values())
            self._server_queue = PublicTurnQueue()
            self._blocks = []
            self._optimistic.clear()
            self._clear_atomic_steer()
            for widget in widgets:
                await widget.remove()
            await self._remove_header_if_empty()
            self._push_loading_queue_count()

    async def turn_started(self, queue_item_id: str | None) -> None:
        async with self._lock:
            await self._turn_started_locked(queue_item_id)

    async def pop_last(self) -> bool:
        return await self.pop_at(len(self._blocks) - 1)

    async def steer_pending(self, *, expected_turn_id: str | None = None) -> bool:
        """Hand the oldest waiting prompt to the running turn; the others keep
        waiting. True when a steer request was sent, False when there was
        nothing to steer."""
        if expected_turn_id is None:
            return False
        async with self._lock:
            block = self._blocks[0] if self._blocks else None
            if self._atomic_steer is not None or block is None or block.item_id is None:
                return False
            if self._ports.turn_has_started(block.item_id):
                await self._turn_started_locked(block.item_id)
                return False
            steering = _AtomicSteer(block.item_id, block.message_entry_id)
            self._atomic_steer = steering
            self._atomic_steer_settled.clear()

        # Do not hold the queue lock here. The RPC waits for its history event,
        # and the event handler needs the same lock to finalize these widgets.
        async def submit() -> None:
            await self._ports.steer_queued_turn(
                steering.queue_item_id, expected_turn_id
            )

        # Cancellation does not prove whether the server accepted the steer.
        # Let the request settle so only a confirmed rejection unlocks locally.
        request = asyncio.create_task(submit())
        cancellation: asyncio.CancelledError | None = None
        while not request.done():
            try:
                await asyncio.shield(request)
            except asyncio.CancelledError as error:
                cancellation = error
            except Exception:
                break

        try:
            request.result()
        except AppServerResponseError:
            await self._reject_atomic_steer()
            if cancellation is not None:
                raise cancellation
            raise
        except AppServerConnectionClosed:
            if cancellation is not None:
                raise cancellation
            raise
        except asyncio.CancelledError:
            await self._reconcile_uncertain_atomic_steer()
            if cancellation is not None:
                raise cancellation
            raise
        except Exception:
            await self._reconcile_uncertain_atomic_steer()
            if cancellation is not None:
                raise cancellation
            raise

        if cancellation is not None:
            raise cancellation
        return True

    async def _reject_atomic_steer(self) -> None:
        async with self._lock:
            self._clear_atomic_steer()

    async def _reconcile_uncertain_atomic_steer(self) -> None:
        state = await self._ports.refresh_session_state()
        await self.reconcile_snapshot(state)

    async def steering_history_added(self, message_entry_id: str) -> bool:
        """Finalize the widget when its accepted steer enters public history."""
        async with self._lock:
            block = next(
                (b for b in self._blocks if b.message_entry_id == message_entry_id),
                None,
            )
            if block is None:
                return False
            await self._finish_atomic_steer_locked(block)
            return True

    def queue_item_texts(self) -> list[tuple[int, str]]:
        return [(i, block.prompt.content) for i, block in enumerate(self._blocks)]

    @property
    def widgets(self) -> list[UserMessage]:
        return [block.widget for block in self._blocks]

    async def pop_at(self, index: int) -> bool:
        async with self._lock:
            block = self._editable(index)
            if block is None or self._ports.turn_has_started(block.item_id or ""):
                return False
            removed = await self._ports.remove_queued_turn(block.item_id or "")
            self._server_queue = self._ports.current_turn_queue().model_copy(deep=True)
            if not removed or self._ports.turn_has_started(block.item_id or ""):
                return False
            await self._discard(block)
            self._push_loading_queue_count()
            return True

    async def update_prompt(
        self,
        queue_index: int,
        content: str,
        *,
        prepared_prompt: PreparedPrompt | None = None,
    ) -> bool:
        async with self._lock:
            block = self._editable(queue_index)
            if block is None or block.item_id is None:
                return False
            if self._ports.turn_has_started(block.item_id):
                await self._turn_started_locked(block.item_id)
                return False
            edited = replace(
                block.prompt, content=content, prepared_prompt=prepared_prompt
            )
            queued_turn = await self._ports.replace_queued_turn(
                block.item_id,
                self._server_text_of(edited),
                message_entry_id=block.message_entry_id,
                images=self._server_images_of(edited) or None,
            )
            self._server_queue = self._ports.current_turn_queue().model_copy(deep=True)
            if queued_turn is None:
                # not_found: it started or was removed while being edited.
                if self._ports.turn_has_started(block.item_id):
                    await self._turn_started_locked(block.item_id)
                else:
                    await self._discard(block)
                self._push_loading_queue_count()
                return False
            block.prompt = edited
            block.widget.update_content(content)
            self._push_loading_queue_count()
            return True

    async def resume(self) -> None:
        async with self._lock:
            if self._server_queue.paused:
                self._server_queue = await self._ports.resume_turn_queue()
            if self._header is not None:
                self._header.set_paused(self.paused)

    # -- internal helpers (all run under ``self._lock``) -------------------

    def _block_of(self, item_id: str) -> _Block | None:
        return next((b for b in self._blocks if b.item_id == item_id), None)

    def _editable(self, index: int) -> _Block | None:
        if self._atomic_steer is not None or not 0 <= index < len(self._blocks):
            return None
        block = self._blocks[index]
        return block if block.item_id is not None else None

    async def _sync_server_queue_locked(self, queue: PublicTurnQueue) -> None:
        self._server_queue = queue.model_copy(deep=True)
        # A missing item does not mean the prompt was discarded: promotion pops
        # it immediately before ``TurnStarted``. ``turn_started`` clears a
        # promoted block and ``clear_server_queue`` clears a reset one.
        known = set(self._optimistic) | {b.item_id for b in self._blocks}
        for item in queue.items:
            if item.id in known or self._ports.turn_has_started(item.id):
                continue
            # Not tracked yet: a queue restored with its conversation.
            await self._restore_server_item(item)

        if self._header is not None:
            self._header.set_paused(self.paused)
        await self._remove_header_if_empty()
        self._push_loading_queue_count()

    async def _finish_atomic_steer_locked(self, block: _Block) -> None:
        self._blocks.remove(block)
        await block.widget.set_pending(False)
        self._report_prompt(block.prompt)
        self._clear_atomic_steer()
        await self._reset_header_position()
        self._push_loading_queue_count()

    async def _enqueue_optimistic(self, prompt: _QueuedPrompt) -> None:
        images = (
            prompt.prepared_prompt.images if prompt.prepared_prompt is not None else []
        )
        widget = UserMessage(
            prompt.content,
            pending=False,
            history_entry_id=prompt.message_entry_id,
            images=images or None,
        )
        await self._ports.mount_and_scroll(widget)
        pending = _Pending(prompt, widget)
        try:
            queued_turn = await self._ports.enqueue_turn(
                self._server_text_of(prompt),
                message_entry_id=prompt.message_entry_id,
                images=self._server_images_of(prompt) or None,
            )
        except Exception:
            await widget.remove()
            raise
        self._optimistic[queued_turn.id] = pending
        self._server_queue = self._ports.current_turn_queue().model_copy(deep=True)
        if self._ports.turn_has_started(queued_turn.id):
            await self._turn_started_locked(queued_turn.id)
        self._push_loading_queue_count()

    async def _enqueue_waiting(self, prompt: _QueuedPrompt) -> None:
        await self._ensure_header()
        widget = UserMessage(
            prompt.content,
            pending=True,
            history_entry_id=prompt.message_entry_id,
            images=self._server_images_of(prompt) or None,
        )
        after = self._blocks[-1].widget if self._blocks else self._header
        await self._ports.mount_and_scroll(widget, after=after)
        block = _Block(prompt, widget)
        self._blocks.append(block)
        try:
            queued_turn = await self._ports.enqueue_turn(
                self._server_text_of(prompt),
                message_entry_id=block.message_entry_id,
                images=self._server_images_of(prompt) or None,
            )
        except Exception:
            # Refused (the queue is full, say): no ghost widget stays behind.
            self._blocks.remove(block)
            await widget.remove()
            await self._remove_header_if_empty()
            raise
        block.item_id = queued_turn.id
        self._server_queue = self._ports.current_turn_queue().model_copy(deep=True)
        if self._ports.turn_has_started(queued_turn.id):
            await self._turn_started_locked(queued_turn.id)
        self._push_loading_queue_count()

    async def _discard(self, block: _Block) -> None:
        if block in self._blocks:
            self._blocks.remove(block)
        self._clear_atomic_steer()
        await block.widget.remove()
        await self._remove_header_if_empty()

    async def _turn_started_locked(self, queue_item_id: str | None) -> None:
        if queue_item_id is None:
            return
        pending = self._optimistic.pop(queue_item_id, None)
        if pending is None:
            block = self._block_of(queue_item_id)
            if block is None:
                return
            self._blocks.remove(block)
            pending = _Pending(block.prompt, block.widget)
            steering = self._atomic_steer
            if steering is not None and steering.queue_item_id == queue_item_id:
                self._clear_atomic_steer()
        await pending.widget.set_pending(False)
        self._report_prompt(pending.prompt)
        await self._reset_header_position()
        self._push_loading_queue_count()

    async def _restore_server_item(self, queued_turn: PublicQueuedTurn) -> None:
        user_entry = _queued_turn_user_entry(queued_turn)
        if user_entry is None:
            return
        content = "\n\n".join(
            block.text
            for block in user_entry.content
            if isinstance(block, SessionTextContentBlock)
        )
        images = [
            _queued_image_attachment(block)
            for block in user_entry.content
            if isinstance(block, SessionImageContentBlock)
        ]
        entry_id = user_entry.entry_id or str(uuid4())
        widget = UserMessage(
            content, pending=True, history_entry_id=entry_id, images=images or None
        )
        await self._ensure_header()
        after = self._blocks[-1].widget if self._blocks else self._header
        await self._ports.mount_and_scroll(widget, after=after)
        self._blocks.append(
            _Block(
                _QueuedPrompt(content, message_entry_id=entry_id),
                widget,
                item_id=queued_turn.id,
            )
        )

    def _report_prompt(self, prompt: _QueuedPrompt) -> None:
        prepared = prompt.prepared_prompt
        if prepared is not None:
            self._ports.send_mention_telemetry(
                prepared.mentions, prompt.message_entry_id
            )
        self._ports.send_skill_telemetry(prompt.skill_name)

    @staticmethod
    def _server_text_of(prompt: _QueuedPrompt) -> str:
        prepared = prompt.prepared_prompt
        return prepared.prompt_text if prepared is not None else prompt.content

    @staticmethod
    def _server_images_of(prompt: _QueuedPrompt) -> list[ImageAttachment]:
        prepared = prompt.prepared_prompt
        return list(prepared.images) if prepared is not None else []

    def _first_pending_widget(self) -> UserMessage | None:
        if self._blocks:
            return self._blocks[0].widget
        if self._optimistic:
            return next(iter(self._optimistic.values())).widget
        return None

    async def _ensure_header(self) -> None:
        if self._header is not None:
            return
        header = QueueHeaderMessage(paused=self.paused)
        self._header = header
        await self._ports.mount_and_scroll(header)

    async def _reset_header_position(self) -> None:
        await self._remove_header()
        if not self._blocks:
            return
        header = QueueHeaderMessage(paused=self.paused)
        self._header = header
        await self._ports.mount_and_scroll(header, before=self._blocks[0].widget)

    async def _remove_header_if_empty(self) -> None:
        if self or self._header is None:
            return
        await self._remove_header()

    async def _remove_header(self) -> None:
        if self._header is None:
            return
        header = self._header
        self._header = None
        if header.parent is not None:
            await header.remove()

    def _push_loading_queue_count(self) -> None:
        self._ports.set_loading_queue_count(len(self))

    def _clear_atomic_steer(self) -> None:
        self._atomic_steer = None
        self._atomic_steer_settled.set()


@dataclass(frozen=True)
class SideChannelPorts:
    """Callbacks for side-channel slash command execution."""

    invoke_command: Callable[[str, Command, str, str], Awaitable[bool]]


@dataclass(slots=True)
class SideChannelItem:
    cmd_name: str
    command: Command
    cmd_args: str
    display_text: str


class SideChannelController:
    """Run one allowlisted slash command alongside the active job."""

    def __init__(self, ports: SideChannelPorts) -> None:
        self._ports = ports
        self._task: asyncio.Task | None = None
        self._enabled = True

    def __bool__(self) -> bool:
        return self.draining

    def __len__(self) -> int:
        return 1 if self.draining else 0

    @property
    def draining(self) -> bool:
        return self._task is not None and not self._task.done()

    def enqueue(
        self, cmd_name: str, command: Command, cmd_args: str, display_text: str
    ) -> bool:
        if not self._enabled or self.draining:
            return False
        item = SideChannelItem(cmd_name, command, cmd_args, display_text)
        self._task = asyncio.create_task(self._run(item))
        return True

    async def _run(self, item: SideChannelItem) -> None:
        try:
            await self._ports.invoke_command(
                item.cmd_name, item.command, item.cmd_args, item.display_text
            )
        except Exception:
            logger.exception("Side-channel command failed")
        finally:
            self._task = None

    async def shutdown(self) -> None:
        self._enabled = False
        task = self._task
        if task is None or task.done():
            return
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task
