# ovat/tui/server/methods/host.py
"""Workspace, trust, prompt preparation, and stubbed cloud-host handlers.

OVAT runs locally without a cloud account or outbound telemetry: account reads
report unsigned state, telemetry/feedback requests are no-ops, workspace trust
persists in ``~/.ovat/trusted.json``, and ``@file`` mentions attach safe text,
PDFs and pasted or dropped files locally.
"""
import asyncio
import os
import re
from pathlib import Path

from ovat import pdf
from ovat.agent.pictures import MAX_BYTES, MAX_PICTURES, is_picture
from ovat.agentic import trust
from ovat.tools import project
from ovat.tui import dropped
from ovat.tui.server.attachments import Document, fit
from ovat.tui.server.rpc import Routes
from ovat.tui.vibe.app_server.models import (AccountStatus, AccountView,
                                             FileImageSource, ImageAttachment,
                                             MentionStats, PreparedPrompt,
                                             WorkspaceTrustDetails)
from ovat.tui.vibe.app_server.protocol import (AccountReadParams,
                                               AccountReadResponse,
                                               EmptyResponse,
                                               FeedbackRecordParams,
                                               FeedbackShouldShowParams,
                                               FeedbackShouldShowResponse,
                                               IdentityReadParams,
                                               IdentityReadResponse,
                                               ProviderAuthReadParams,
                                               ProviderAuthReadResponse,
                                               TelemetryRecordParams,
                                               WorkspacePromptPrepareParams,
                                               WorkspacePromptPrepareResponse,
                                               WorkspaceTrustDecisionParams,
                                               WorkspaceTrustStatusParams,
                                               WorkspaceTrustStatusResponse,
                                               WorkspaceUntrustedConfigParams,
                                               WorkspaceUntrustedConfigResponse)
from ovat.tui.vibe.app_server.provider_auth import ProviderAuthView

routes = Routes()

_MAX_MENTION_BYTES = 128 * 1024
_IMAGE_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_MENTION_RE = re.compile(
    r"""(?:^|(?<=\s))@(?:'([^']+)'|"([^"]+)"|([^\s,;()\[\]{}<>"']+))"""
)


# One file never fills more than this, however many pages it has.
_MAX_PDF_CHARS = 400_000
_MAX_SCANNED_PAGES = 4


def _read_pdf(path: Path) -> tuple[Document | None, list[Path], str]:
    """(its pages, pictures of them, what to tell the person). A scan has no
    text, so its first pages go to the model as pictures."""
    try:
        pages, total = pdf.pages(path, _MAX_PDF_CHARS)
        if any(pages):
            return Document(path.name, pages, total), [], ""
        shown = range(1, min(total, _MAX_SCANNED_PAGES) + 1)
        drawn = [dropped.store(f"{path.stem[:40]}-p{number}.png", picture)
                 for number, picture in zip(shown, pdf.draw(path, shown))]
        return None, drawn, (
            f"{path.name} is a scan without text: the model looks at "
            f"{'its' if total == len(drawn) else 'the first'} "
            f"{len(drawn)} of {total} pages as pictures.")
    except (pdf.PDFError, OSError) as exc:
        return None, [], str(exc)


def _mentioned(raw: str, quoted: bool, root: Path) -> tuple[Path | None, bool]:
    """(the file `raw` names, whether it was dropped). Only a dropped file may
    lie outside the project."""
    names = [raw]
    if not quoted and raw.rstrip(".,;:!?") not in ("", raw):
        names.append(raw.rstrip(".,;:!?"))
    for name in names:
        pasted = _is_dropped(name)
        if pasted is not None:
            return pasted, True
        path, _ = project.resolve_inside(name, root)
        if path is not None and dropped.exists(path) and path.is_file():
            return path, False
    return None, False


def _why_not(path: Path) -> str:
    """The person put this file there: say that it was not read, and why."""
    if path.is_dir():
        return (f"{path.name} is a folder, so it was not read. Drop the files "
                f"in it, or index it with `ovat index`.")
    most = dropped.limit(path.suffix)
    if not most:
        return (f"{path.name} was not read: OVAT takes pictures (png, jpg, gif, "
                f"webp), PDFs, notebooks and text files.")
    try:
        if path.stat().st_size > most:
            size = (f"{most // 1024 // 1024} MB" if most >= 1024 * 1024
                    else f"{most // 1024} KB")
            return f"{path.name} was not read: it is larger than {size}."
    except OSError:
        pass
    return f"{path.name} was not read: it is not readable text, or not in this project."


def _target_cwd(ctx, cwd: str | None) -> str:
    return cwd or ctx.cwd or os.getcwd()


def _is_dropped(raw: str) -> Path | None:
    """`raw` when it is a pasted screenshot or a dropped file (dropped.py)."""
    temp_dir = dropped.folder().resolve()
    try:
        candidate = Path(raw).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if candidate != temp_dir and candidate.is_relative_to(temp_dir):
        if candidate.is_file() and dropped.limit(candidate.suffix):
            return candidate
    return None


@routes.method("account/read", AccountReadParams)
async def account_read(ctx, params: AccountReadParams):
    ctx.require_session(params.session_id)
    return AccountReadResponse(account=AccountView(
        status=AccountStatus.MISSING_KEY))


@routes.method("identity/read", IdentityReadParams)
async def identity_read(ctx, params: IdentityReadParams):
    ctx.require_session(params.session_id)
    return IdentityReadResponse(identity=None)


@routes.method("providerAuth/read", ProviderAuthReadParams)
async def provider_auth_read(ctx, params: ProviderAuthReadParams):
    ctx.require_session(params.session_id)
    provider = str(ctx.info.get("provider") or "ovms")
    return ProviderAuthReadResponse(auth=ProviderAuthView(
        model_display_name=str(ctx.info.get("model") or ""),
        provider_name=provider, api_base=None))


@routes.method("feedback/shouldShow", FeedbackShouldShowParams)
async def feedback_should_show(ctx, params: FeedbackShouldShowParams):
    return FeedbackShouldShowResponse(show=False)


@routes.method("feedback/record", FeedbackRecordParams)
async def feedback_record(ctx, params: FeedbackRecordParams):
    return EmptyResponse()


@routes.method("telemetry/record", TelemetryRecordParams)
async def telemetry_record(ctx, params: TelemetryRecordParams):
    return EmptyResponse()


@routes.method("workspace/trust/status", WorkspaceTrustStatusParams)
async def trust_status(ctx, params: WorkspaceTrustStatusParams):
    cwd = _target_cwd(ctx, params.cwd)
    return WorkspaceTrustStatusResponse(
        status=trust.status(cwd),
        details=WorkspaceTrustDetails(**trust.details(cwd)),
    )


@routes.method("workspace/trust/decision", WorkspaceTrustDecisionParams)
async def trust_decision(ctx, params: WorkspaceTrustDecisionParams):
    if params.session_id is not None:
        ctx.require_session(params.session_id)
    cwd = _target_cwd(ctx, params.cwd)
    new_status = trust.decide(cwd, params.decision)
    return WorkspaceTrustStatusResponse(
        status=new_status,
        details=WorkspaceTrustDetails(**trust.details(cwd)),
    )


@routes.method("workspace/trust/untrustedConfig",
               WorkspaceUntrustedConfigParams)
async def untrusted_config(ctx, params: WorkspaceUntrustedConfigParams):
    cwd = _target_cwd(ctx, params.cwd)
    dirs, settings_path = trust.untrusted_config_dirs(cwd)
    # A workflow the person named on the command line IS loaded, trusted
    # folder or not. Saying its folder "is being ignored" under a banner that
    # lists its tools was wrong, and it was the first thing they read.
    loaded = getattr(ctx.agent, "workflow", None)
    if loaded:
        running = (Path(cwd) / loaded).resolve()
        dirs = [d for d in dirs if Path(d) / "workflow.yml" != running]
    return WorkspaceUntrustedConfigResponse(dirs=dirs, settings_path=settings_path)


@routes.method("workspace/prompt/prepare", WorkspacePromptPrepareParams)
async def prompt_prepare(ctx, params: WorkspacePromptPrepareParams):
    ctx.require_session(params.session_id)
    root = Path(ctx.cwd or os.getcwd()).resolve()
    subagents = {
        str(entry.get("name") or "")
        for entry in (ctx.info.get("subagents") or [])
        if entry.get("name")
    }
    stats = MentionStats()
    documents: list[Document] = []
    images: list[ImageAttachment] = []
    notes: list[str] = []           # what the person has to know
    seen: set[Path] = set()

    def count(kind: str, path: Path) -> None:
        stats.count += 1
        stats.context_types[kind] = stats.context_types.get(kind, 0) + 1
        suffix = path.suffix.lower() or "none"
        stats.file_extensions[suffix] = stats.file_extensions.get(suffix, 0) + 1

    named = [(m.group(1) is not None or m.group(2) is not None,
              m.group(1) or m.group(2) or m.group(3))
             for m in _MENTION_RE.finditer(params.message)]
    # A dropped file whose quotes or @ got lost on the way: "my logo.png" ends
    # at the space then, and the model said that it cannot open files.
    named += [(True, path) for path in dropped.named_in(params.message)]
    for quoted, raw in named:
        if not raw or (not quoted and raw in subagents):
            continue
        path, pasted = _mentioned(raw, quoted, root)
        if path is None:
            outside = dropped.absolute(raw)
            if outside is not None and outside not in seen:
                seen.add(outside)
                notes.append(_why_not(outside))
            continue
        if path in seen:
            continue
        seen.add(path)
        rel = path.name if pasted else path.relative_to(root).as_posix()
        if not pasted and (project.is_sensitive_path(raw, for_read=True)
                           or project._names_sensitive(rel, True)):
            continue
        suffix = path.suffix.lower()
        try:
            if suffix in _IMAGE_MIMES:
                with open(path, "rb") as file:
                    real = is_picture(file.read(12))
                if not real:
                    notes.append(f"{path.name} was not read: it is not really a "
                                 f"picture, whatever its name says.")
                    continue
                if path.stat().st_size > MAX_BYTES:
                    notes.append(_why_not(path))
                    continue
                images.append(ImageAttachment(
                    source=FileImageSource(path=str(path)), alias=rel,
                    mime_type=_IMAGE_MIMES[suffix]))
                count("image", path)
            elif suffix == pdf.SUFFIX:
                document, drawn, note = await asyncio.to_thread(_read_pdf, path)
                if note:
                    notes.append(note)
                if document is not None:
                    document.name = rel
                    documents.append(document)
                images += [ImageAttachment(
                    source=FileImageSource(path=str(p)), alias=p.name,
                    mime_type="image/png") for p in drawn]
                count("file", path)
            elif suffix == dropped.NOTEBOOK:
                if path.stat().st_size > dropped.MAX_NOTEBOOK_BYTES:
                    notes.append(_why_not(path))
                    continue
                documents.append(Document.of_text(
                    rel, dropped.notebook_text(path.read_bytes())))
                count("file", path)
            else:
                if path.stat().st_size > _MAX_MENTION_BYTES:
                    notes.append(_why_not(path))
                    continue
                data = path.read_bytes()
                if b"\x00" in data:
                    notes.append(_why_not(path))
                    continue
                documents.append(Document.of_text(rel, data.decode("utf-8")))
                count("file", path)
        except (OSError, ValueError, AttributeError, TypeError):
            notes.append(_why_not(path))

    if len(images) > MAX_PICTURES:
        notes.append(
            f"The model looks at {MAX_PICTURES} pictures at a time: the first "
            f"{len(images) - MAX_PICTURES} of these {len(images)} are left out.")
    if documents:
        left_out = fit(documents, _MENTION_RE.sub(" ", params.message))
        if left_out:
            notes.append(left_out)
    for note in notes[:5]:
        ctx.projector.warning(note)
    if len(notes) > 5:
        ctx.projector.warning(f"{len(notes) - 5} more files were not read.")
    contexts = [d.context() for d in documents]
    message = dropped.by_name(params.message)
    prompt_text = "\n\n".join([message, *contexts])
    return WorkspacePromptPrepareResponse(prompt=PreparedPrompt(
        display_text=params.message,
        prompt_text=prompt_text,
        images=images,
        mentions=stats,
    ))
