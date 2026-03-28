"""
mcp/protocol.py
---------------
MCP wire-protocol primitives.

The Model Context Protocol (MCP) is a thin JSON-RPC 2.0 framing layer
transported over stdio (or SSE).  This module implements:

  - Message serialisation / deserialisation
  - Request / response / notification constructors
  - Error codes from the MCP spec
  - A blocking stdio reader that handles content-length framing

Wire format (stdio transport)
------------------------------
Each message is a UTF-8 JSON object terminated by two CRLF sequences,
prefixed with a Content-Length header — identical to the Language Server
Protocol (LSP) framing that MCP inherits:

    Content-Length: <bytes>\r\n
    \r\n
    {"jsonrpc":"2.0","id":1,"method":"...","params":{...}}

References
----------
https://modelcontextprotocol.io/specification
https://www.jsonrpc.org/specification
"""

from __future__ import annotations

import json
import sys
from typing import Any, Optional

# ---------------------------------------------------------------------------
# JSON-RPC 2.0 error codes
# ---------------------------------------------------------------------------

class ErrorCode:
    PARSE_ERROR      = -32700
    INVALID_REQUEST  = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS   = -32602
    INTERNAL_ERROR   = -32603

    # MCP-specific
    TOOL_NOT_FOUND   = -32001
    TOOL_EXEC_ERROR  = -32002


# ---------------------------------------------------------------------------
# Message constructors
# ---------------------------------------------------------------------------

def make_request(
    method: str,
    params: Optional[dict] = None,
    id:     Any            = None,
) -> dict:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        msg["params"] = params
    if id is not None:
        msg["id"] = id
    return msg


def make_response(id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": id, "result": result}


def make_error_response(id: Any, code: int, message: str, data: Any = None) -> dict:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": id, "error": err}


def make_notification(method: str, params: Optional[dict] = None) -> dict:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        msg["params"] = params
    return msg


# ---------------------------------------------------------------------------
# Stdio transport
# ---------------------------------------------------------------------------

class StdioTransport:
    """
    Blocking stdio transport for MCP.

    Reads Content-Length–framed JSON-RPC messages from stdin,
    writes responses to stdout.  stderr is used for server-side logging
    so it never pollutes the JSON stream.
    """

    def __init__(
        self,
        in_stream=None,
        out_stream=None,
    ):
        self._in  = in_stream  or sys.stdin.buffer
        self._out = out_stream or sys.stdout.buffer

    # ── reading ──────────────────────────────────────────────────────────

    def read_message(self) -> Optional[dict]:
        """
        Block until a complete JSON-RPC message arrives, then return it.
        Returns None on EOF / closed stream.
        """
        headers = self._read_headers()
        if headers is None:
            return None

        length = headers.get("content-length")
        if length is None:
            self._log("Missing Content-Length header — skipping")
            return None

        try:
            length = int(length)
        except ValueError:
            self._log(f"Invalid Content-Length: {length!r}")
            return None

        body = self._in.read(length)
        if len(body) < length:
            return None     # truncated read → EOF

        try:
            return json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            self._log(f"JSON decode error: {exc}")
            return None

    def _read_headers(self) -> Optional[dict[str, str]]:
        """
        Read lines until the blank line that separates headers from body.
        Returns a dict of lowercase-key → value, or None on EOF.
        """
        headers: dict[str, str] = {}
        while True:
            line = self._in.readline()
            if not line:
                return None     # EOF
            line = line.rstrip(b"\r\n")
            if not line:
                return headers  # blank separator line
            if b":" in line:
                key, _, val = line.partition(b":")
                headers[key.strip().lower().decode()] = val.strip().decode()

    # ── writing ──────────────────────────────────────────────────────────

    def send_message(self, message: dict) -> None:
        """Serialise and write a JSON-RPC message with Content-Length framing."""
        body  = json.dumps(message, ensure_ascii=False).encode("utf-8")
        frame = (
            f"Content-Length: {len(body)}\r\n"
            f"\r\n"
        ).encode("ascii") + body
        self._out.write(frame)
        self._out.flush()

    # ── logging ──────────────────────────────────────────────────────────

    @staticmethod
    def _log(msg: str) -> None:
        print(f"[MCP transport] {msg}", file=sys.stderr, flush=True)
