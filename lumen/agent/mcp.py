"""Lumen as a Model Context Protocol server: plug any tool-using agent into the simulator.

``lumen agent mcp`` speaks MCP over stdio (JSON-RPC 2.0, one message per line), so an MCP
client (Claude Code, Claude Desktop, Cursor, an agent framework) can list Lumen's tasks, start
one and drive the wire with the same tools a benchmarked model gets (``lumen.agent.session``).
Every tool result carries the readout as text and the fluoroscopy frame as a PNG image. With
``out_dir`` each finished attempt is saved as an episode that ``lumen agent verify`` can replay.

Example client entry::

    {"mcpServers": {"lumen": {"command": "lumen", "args": ["agent", "mcp", "--out", "runs"]}}}
"""

from __future__ import annotations

import base64
import json
import os
import sys

from lumen.agent.session import TOOLS, Session
from lumen.agent.suite import SUITE, task

PROTOCOL_VERSION = "2025-06-18"

_CONTROL = [
    {"name": "list_tasks", "description": "List the benchmark tasks: name, case, target, tier.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "start_task",
     "description": "Start an attempt at a task (ending any attempt in progress). Returns the "
                    "briefing, the readout and the first fluoroscopy frame.",
     "inputSchema": {"type": "object", "properties": {
         "task": {"type": "string", "enum": [t.name for t in SUITE]}}, "required": ["task"]}},
]


class Server:
    """The MCP request handler; ``session_factory`` lets tests supply a fake environment."""

    def __init__(self, agent: str = "mcp client", out_dir: str | None = None,
                 session_factory=None):
        self.agent = agent
        self.out_dir = out_dir
        self.session: Session | None = None
        self._factory = session_factory or (lambda t: Session(t, agent=self.agent))

    def tools(self) -> list[dict]:
        return _CONTROL + [{"name": t["name"], "description": t["description"],
                            "inputSchema": t["parameters"]} for t in TOOLS]

    def _content(self, text: str, png: bytes | None) -> list[dict]:
        out = [{"type": "text", "text": text}]
        if png:
            out.append({"type": "image", "data": base64.b64encode(png).decode(),
                        "mimeType": "image/png"})
        return out

    def _save(self):
        if self.out_dir and self.session is not None:
            ep = self.session.episode
            os.makedirs(self.out_dir, exist_ok=True)
            name = f"{ep.agent.replace('/', '__').replace(' ', '_')}--{ep.task}.json"
            with open(os.path.join(self.out_dir, name), "w") as fh:
                json.dump(ep.to_dict(), fh)

    def call_tool(self, name: str, args: dict) -> dict:
        if name == "list_tasks":
            text = "\n".join(f"{t.name}: {t.target} in {t.case} ({t.tier})" for t in SUITE)
            return {"content": self._content(text, None), "isError": False}
        if name == "start_task":
            try:
                t = task(str(args.get("task", "")))
            except ValueError as exc:
                return {"content": self._content(str(exc), None), "isError": True}
            if self.session is not None and not self.session.done:
                self.session.close("replaced by a new attempt")
                self._save()
            self.session = self._factory(t)
            first = self.session.start()
            return {"content": self._content(first["text"], first["image_png"]),
                    "isError": False}
        if self.session is None:
            return {"content": self._content("Start a task first (start_task).", None),
                    "isError": True}
        was_done = self.session.done
        result = self.session.call(name, args)
        if self.session.done and not was_done:
            o = self.session.episode.outcome
            result["text"] += (f"\nJudged by the simulator: {'reached' if o['reached'] else 'not reached'}"
                               f", progress {o['progress']:.2f}.")
            self._save()
        error = bool(self.session.episode.calls and "error" in self.session.episode.calls[-1])
        return {"content": self._content(result["text"], result["image_png"]), "isError": error}

    def handle(self, msg: dict) -> dict | None:
        """One JSON-RPC message in, the response out (None for notifications)."""
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:
            return None
        params = msg.get("params") or {}
        try:
            if method == "initialize":
                result = {"protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                          "capabilities": {"tools": {}},
                          "serverInfo": {"name": "lumen", "version": _version()}}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tools()}
            elif method == "tools/call":
                result = self.call_tool(str(params.get("name", "")), params.get("arguments") or {})
            else:
                return {"jsonrpc": "2.0", "id": mid,
                        "error": {"code": -32601, "message": f"unknown method {method!r}"}}
        except Exception as exc:                      # report, never kill the server
            return {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("lumen")
    except Exception:
        return "dev"


def serve(server: Server, stdin=None, stdout=None):
    """Read JSON-RPC lines from stdin and answer on stdout. Anything else the simulator prints
    goes to stderr, so the protocol stream stays clean."""
    stdin = stdin or sys.stdin
    out = stdout or sys.stdout
    real, sys.stdout = sys.stdout, sys.stderr
    try:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                reply = {"jsonrpc": "2.0", "id": None,
                         "error": {"code": -32700, "message": "parse error"}}
            else:
                reply = server.handle(msg) if isinstance(msg, dict) else None
            if reply is not None:
                out.write(json.dumps(reply) + "\n")
                out.flush()
    finally:
        sys.stdout = real
