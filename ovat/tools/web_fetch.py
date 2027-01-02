# ovat/tools/web_fetch.py
"""The web_fetch tool: GET one web page and read it as plain text.

Supports http and https URLs only, with a 30 s default timeout (max 120 s), a
120,000-byte response cap, HTML-to-markdown text conversion using the Python
standard library (`urllib` and `html.parser`), and cross-origin redirect guards
that surface the target URL so callers can explicitly authorize a second fetch.

Permission defaults to ``ask`` (`permissions.py`) because requests leave the
local machine.
"""
import errno
import http.client
import ipaddress
import re
import socket
import sys
import urllib.error
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

from ovat.tools.project import Shown, fail

DEFAULT_TIMEOUT = 30
MAX_TIMEOUT = 120
MAX_CONTENT_BYTES = 120_000
MAX_REDIRECTS = 20
_VOID_SKIP = {"embed"}
_AWS_V6_METADATA = ipaddress.ip_network("fd00:ec2::/32")
_LITERAL_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
# Older Python (<3.10.15 / <3.11.10 / <3.12.4, pre-gh-113171) omitted parts of
# 192.0.0.0/24 (such as 192.0.0.8) and several special-use IPv6 ranges from
# ipaddress.is_private / is_global, and lacks RFC 9637 3fff::/20.
_NON_GLOBAL_V4 = (
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.88.99.0/24"),
)
_GLOBAL_V4_EXCEPTIONS = frozenset((
    ipaddress.ip_address("192.0.0.9"),
    ipaddress.ip_address("192.0.0.10"),
))
_NON_GLOBAL_V6 = (
    ipaddress.ip_network("64:ff9b:1::/48"),
    ipaddress.ip_network("2002::/16"),
    ipaddress.ip_network("3fff::/20"),
    ipaddress.ip_network("5f00::/16"),
)
# Download slightly more than the kept text budget because HTML markup shrinks
# substantially when converted to plain text.
MAX_DOWNLOAD_BYTES = 4_000_000
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

_SKIP = {"script", "style", "noscript", "iframe", "object", "embed", "svg",
         "template"}
_BLOCK = {"p", "div", "section", "article", "main", "header", "footer", "nav",
          "ul", "ol", "table", "tr", "blockquote", "pre", "form", "figure",
          "h1", "h2", "h3", "h4", "h5", "h6", "li", "br", "hr"}


class _ToText(HTMLParser):
    """HTML to light markdown. Never raises on bad HTML."""

    def __init__(self, base: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base = base
        self.out: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._pre = 0
        self._links: list[str | None] = []

    def _break(self, n: int = 2) -> None:
        text = "".join(self.out)
        if not text or text.endswith("\n" * n):
            return
        self.out.append("\n" * (n - (len(text) - len(text.rstrip("\n")))))

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "title":
            self._in_title = True
        if tag in _SKIP:
            if tag not in _VOID_SKIP:
                self._skip += 1
            return
        if self._skip:
            return
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._break()
            self.out.append("#" * int(tag[1]) + " ")
        elif tag == "li":
            self._break(1)
            self.out.append("- ")
        elif tag == "pre":
            self._break()
            self.out.append("```\n")
            self._pre += 1
        elif tag == "code" and not self._pre:
            self.out.append("`")
        elif tag == "a":
            href = (a.get("href") or "").strip()
            ok = href and not href.startswith(("#", "javascript:", "mailto:"))
            self._links.append(urljoin(self.base, href) if ok else None)
            if ok:
                self.out.append("[")
        elif tag in _BLOCK:
            self._break(1 if tag in ("br", "tr") else 2)

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in _SKIP:
            if tag not in _VOID_SKIP:
                self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "pre":
            self._pre = max(0, self._pre - 1)
            self._break(1)
            self.out.append("```")
            self._break()
        elif tag == "code" and not self._pre:
            self.out.append("`")
        elif tag == "a" and self._links:
            href = self._links.pop()
            if href:
                self.out.append(f"]({href})")
        elif tag in _BLOCK:
            self._break(2 if tag.startswith("h") or tag in (
                "p", "ul", "ol", "table", "blockquote") else 1)

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        if self._pre:
            self.out.append(data)
            return
        text = re.sub(r"\s+", " ", data)
        if not text.strip() and (not self.out or self.out[-1].endswith(
                ("\n", " "))):
            return
        if self.out and self.out[-1].endswith(("\n", " ")):
            text = text.lstrip()
        self.out.append(text)


def html_to_text(html: str, base: str = "") -> str:
    parser = _ToText(base)
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        # A page the parser chokes on still gives what it read so far.
        pass
    text = "".join(parser.out)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if parser.title.strip() and not text.startswith("#"):
        text = f"# {' '.join(parser.title.split())}\n\n{text}".strip()
    return text


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Stop automatic redirects so each hop is validated explicitly."""

    def redirect_request(self, *args, **kwargs):
        return None


def _connect_pinned_tcp(conn: http.client.HTTPConnection,
                        pinned_ip: str) -> None:
    sys.audit("http.client.connect", conn, pinned_ip, conn.port)
    conn.sock = socket.create_connection(
        (pinned_ip, conn.port), conn.timeout, conn.source_address)
    try:
        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError as exc:
        if exc.errno != errno.ENOPROTOOPT:
            raise
    if conn._tunnel_host:
        conn._tunnel()


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection that dials a pinned IP while preserving the Host header."""

    def __init__(self, *args, pinned_ip: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._pinned_ip = pinned_ip

    def connect(self):
        _connect_pinned_tcp(self, self._pinned_ip)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection that dials a pinned IP while preserving TLS SNI."""

    def __init__(self, *args, pinned_ip: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._pinned_ip = pinned_ip

    def connect(self):
        _connect_pinned_tcp(self, self._pinned_ip)
        server_hostname = self._tunnel_host or self.host
        self.sock = self._context.wrap_socket(
            self.sock, server_hostname=server_hostname)


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, pinned_ip: str):
        super().__init__()
        self._pinned_ip = pinned_ip

    def http_open(self, req):
        return self.do_open(
            lambda *args, **kwargs: _PinnedHTTPConnection(
                *args, pinned_ip=self._pinned_ip, **kwargs),
            req)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, pinned_ip: str):
        super().__init__()
        self._pinned_ip = pinned_ip

    def https_open(self, req):
        return self.do_open(
            lambda *args, **kwargs: _PinnedHTTPSConnection(
                *args, pinned_ip=self._pinned_ip, **kwargs),
            req, context=self._context)


def _origin(url: str) -> tuple:
    p = urlparse(url)
    return (p.scheme, (p.hostname or "").lower(),
            p.port or (443 if p.scheme == "https" else 80))


def _normalize(url: str) -> str:
    """Prepend https:// when a URL omits an explicit scheme."""
    url = url.strip()
    raw = url.lstrip("/") if url.startswith("//") else url
    return raw if raw.startswith(("http://", "https://")) else "https://" + raw


def targets_this_machine(url: str) -> bool:
    """True when a fetch of `url` would go to a service on this machine, or
    when that cannot be told.

    The permission gate asks this about the string the model wrote, so it has
    to read it the way the fetch does: the same strip and the same scheme
    default (`localhost:8000`, `//localhost` and a leading no-break space all
    reach localhost). A URL it cannot read counts as local, which asks."""
    try:
        host = (urlparse(_normalize(url or "")).hostname or "")
    except ValueError:
        return True
    host = host.strip().rstrip(".").lower()
    if not host:
        return True
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_loopback or ip.is_unspecified


def _decode(data: bytes, content_type: str) -> str:
    match = re.search(r"charset=([\w-]+)", content_type, re.I)
    for enc in ([match.group(1)] if match else []) + ["utf-8"]:
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _is_non_global(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True when `ip` is not globally reachable across Python >=3.10."""
    if ip.is_private or not ip.is_global:
        return True
    if isinstance(ip, ipaddress.IPv4Address):
        if ip in _GLOBAL_V4_EXCEPTIONS:
            return False
        return any(ip in net for net in _NON_GLOBAL_V4)
    return ip.is_site_local or any(ip in net for net in _NON_GLOBAL_V6)


def _check_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
              host: str, allow_private_lan: bool) -> str | None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        if host not in _LITERAL_LOOPBACK:
            return "refusing to fetch a loopback address reached through DNS."
        return None
    if ip.is_link_local or (isinstance(ip, ipaddress.IPv6Address)
                            and ip in _AWS_V6_METADATA):
        return "refusing to fetch a link-local or cloud metadata address."
    if ip.is_unspecified or ip.is_multicast:
        return "refusing to fetch a reserved or unspecified address."
    # is_global and _is_non_global cover shared address space (100.64.0.0/10)
    # and special-use blocks (e.g. 192.0.0.0/24) missed by older ipaddress.
    if _is_non_global(ip) and not allow_private_lan:
        return "refusing to fetch a private network address."
    if ip.is_reserved and not ip.is_private:
        return "refusing to fetch a reserved or unspecified address."
    return None


def _resolve_safe_url(
    url: str, *, allow_private_lan: bool = False
) -> tuple[str | None, str | None]:
    """Validate `url` and return `(pinned_ip, refusal_reason)`."""
    host = (urlparse(url).hostname or "").strip().lower()
    if not host:
        return None, "the URL is invalid; use an http or https address."
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        reason = _check_ip(ip, host, allow_private_lan)
        if reason:
            return None, reason
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return str(ip), None
    # A lookup that fails is a refusal. Returning "no objection" here let the
    # request go on unpinned, where urllib looked the name up a second time
    # with no address check at all.
    unresolved = f"could not resolve the host '{host}'."
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return None, unresolved
    pinned_ip: str | None = None
    for _, _, _, _, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%")[0]
        try:
            ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        reason = _check_ip(ip, host, allow_private_lan)
        if reason:
            return None, reason
        if pinned_ip is None:
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
                ip = ip.ipv4_mapped
            pinned_ip = str(ip)
    if pinned_ip is None:
        return None, unresolved
    return pinned_ip, None


def check_safe_url(url: str, *, allow_private_lan: bool = False) -> str | None:
    """Return a refusal sentence if `url` resolves to a forbidden address."""
    return _resolve_safe_url(url, allow_private_lan=allow_private_lan)[1]


def web_fetch_impl(url: str, timeout: int | None = None) -> str:
    raw = (url or "").strip()
    if not raw:
        return fail("web_fetch", "the URL is empty.")
    try:
        scheme = urlparse(raw).scheme
    except ValueError:
        return fail("web_fetch", "the URL is invalid; use an http or https address.")
    if scheme and scheme not in ("http", "https") and "://" in raw:
        return fail("web_fetch", f"the URL scheme '{scheme}' is not allowed. "
                                 f"Use http or https.")
    try:
        seconds = int(timeout) if timeout else DEFAULT_TIMEOUT
    except (TypeError, ValueError):
        seconds = DEFAULT_TIMEOUT
    if seconds <= 0:
        return fail("web_fetch", "the timeout must be a positive number.")
    seconds = min(seconds, MAX_TIMEOUT)

    try:
        current = _normalize(raw)
        approved = _origin(current)
        if not urlparse(current).hostname:
            raise ValueError("missing host")
    except ValueError:
        return fail("web_fetch", "the URL is invalid; use an http or https address.")
    for _ in range(MAX_REDIRECTS + 1):
        pinned_ip, blocked = _resolve_safe_url(current)
        if blocked:
            return fail("web_fetch", blocked)
        # The empty ProxyHandler makes web_fetch connect directly and ignore
        # HTTP_PROXY / HTTPS_PROXY. A proxy does its own lookup, so the address
        # checked above would not be the one fetched; and urllib's default
        # proxy handling made the pinned connection dial the target's IP on
        # the PROXY's port, which never answered.
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect,
            _PinnedHTTPHandler(pinned_ip), _PinnedHTTPSHandler(pinned_ip))
        request = urllib.request.Request(current, headers={
            "User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9",
            "Accept": "text/html,application/xhtml+xml,application/xml;"
                      "q=0.9,*/*;q=0.8"})
        try:
            with opener.open(request, timeout=seconds) as response:
                body = response.read(MAX_DOWNLOAD_BYTES + 1)
                content_type = response.headers.get("Content-Type",
                                                    "text/plain")
                final = response.geturl()
            break
        except urllib.error.HTTPError as exc:
            location = exc.headers.get("Location") if exc.headers else None
            exc.close()
            if exc.code in (301, 302, 303, 307, 308) and location:
                try:
                    target = urljoin(current, location)
                    scheme = urlparse(target).scheme
                except ValueError:
                    return fail("web_fetch", "the page redirects to an invalid URL.")
                if scheme not in ("http", "https"):
                    return fail("web_fetch", f"the page redirects to {target}"
                                             f", which is not http or https.")
                try:
                    target_origin = _origin(target)
                except ValueError:
                    return fail("web_fetch", "the page redirects to an invalid URL.")
                if target_origin != approved:
                    return fail("web_fetch", (
                        f"the page redirects to another site: {target}. "
                        f"Call web_fetch again with that address if you "
                        f"want it."))
                current = target
                continue
            return fail("web_fetch", f"HTTP error {exc.code}: {exc.reason}")
        except TimeoutError:
            return fail("web_fetch", f"the request timed out after "
                                     f"{seconds} seconds.")
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                return fail("web_fetch", f"the request timed out after "
                                         f"{seconds} seconds.")
            return fail("web_fetch", f"could not fetch the URL: {exc.reason}")
        except (OSError, ValueError) as exc:
            return fail("web_fetch", f"could not fetch the URL: {exc}")
    else:
        return fail("web_fetch", f"too many redirects (more than "
                                 f"{MAX_REDIRECTS}).")

    # A NUL byte early on is the usual tell for "not text" (as in
    # read_file): checked on the bytes, since servers mislabel files.
    if b"\0" in body[:8192]:
        kind = content_type.split(";")[0].strip() or "unknown type"
        return fail("web_fetch", f"{final} is a binary file ({kind}), not a "
                                 f"page. web_fetch reads text only.")
    text = _decode(body[:MAX_DOWNLOAD_BYTES], content_type)
    if "html" in content_type.lower():
        text = html_to_text(text, final)
    encoded = text.encode("utf-8")
    cut = len(encoded) > MAX_CONTENT_BYTES or len(body) > MAX_DOWNLOAD_BYTES
    if cut:
        text = encoded[:MAX_CONTENT_BYTES].decode("utf-8", errors="ignore")
        text += "\n\n[Content truncated due to size limit]"
    return Shown(text, {"kind": "web_fetch", "url": final, "content": text,
                        "content_type": content_type, "was_truncated": cut})


SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_fetch",
        "description": "Fetch a web page (http or https) and return its "
                       "readable text. Use it to read documentation or a "
                       "page the user pointed you to.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string",
                        "description": "the address of the page"},
                "timeout": {"type": "integer",
                            "description": "seconds to wait (at most 120)"},
            },
            "required": ["url"],
        },
    },
}
