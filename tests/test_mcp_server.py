"""Tests for zero-dependency AHS MCP stdio server (`ahs-mcp` / `ahs mcp`)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import ahs
from ahs import AHSMCPServer, LivingMemory, SwarmSnapshotStore
from ahs.mcp_server import (
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE,
    SUPPORTED_PROTOCOL_VERSIONS,
)


def _call_tool(server: AHSMCPServer, name: str, arguments: dict | None = None, req_id: int = 1) -> dict:
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        }
    )
    assert isinstance(resp, dict)
    assert "result" in resp, f"Expected result, got {resp}"
    return resp["result"]


def _payload(tool_result: dict) -> dict:
    """Decode JSON payload from text content (works across all MCP protocol versions)."""
    return json.loads(tool_result["content"][0]["text"])


def test_mcp_handshake_protocol_versions_batching_and_strict_jsonrpc() -> None:
    server = AHSMCPServer(LivingMemory(mode="wiki"))

    # 2024-11-05 negotiated: NO structuredContent
    init_old = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "pytest"}},
        }
    )
    assert isinstance(init_old, dict)
    assert init_old["result"]["protocolVersion"] == "2024-11-05"
    assert init_old["result"]["serverInfo"]["version"] == ahs.__version__
    assert "recall" in init_old["result"]["instructions"]
    st_old = _call_tool(server, "status", {})
    assert "structuredContent" not in st_old

    # 2025-06-18 negotiated (and fallback from future version): structuredContent included
    init_new = server.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "2099-01-01"}}
    )
    assert isinstance(init_new, dict)
    assert init_new["result"]["protocolVersion"] == SUPPORTED_PROTOCOL_VERSIONS[0] == "2025-06-18"
    st_new = _call_tool(server, "status", {})
    assert st_new["structuredContent"]["mode"] == "wiki"

    # Notifications MUST NOT return a response
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    # Batch arrays: empty -> -32600; mixed -> returns only request responses; all-notification -> None
    empty_batch = server.handle_message([])
    assert isinstance(empty_batch, dict) and empty_batch["error"]["code"] == ERR_INVALID_REQUEST
    notif_batch = server.handle_message([{"jsonrpc": "2.0", "method": "notifications/initialized"}])
    assert notif_batch is None
    mixed_batch = server.handle_message(
        [
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": "b1", "method": "ping"},
            {"jsonrpc": "2.0", "id": 2, "method": "resources/list"},
        ]
    )
    assert isinstance(mixed_batch, list) and [m["id"] for m in mixed_batch] == ["b1", 2]

    # Strict JSON-RPC 2.0 validation: jsonrpc=="2.0", valid id (str/int only, not null/bool/float)
    assert server.handle_message({"id": 1, "method": "ping"})["error"]["code"] == ERR_INVALID_REQUEST  # type: ignore[index]
    assert server.handle_message({"jsonrpc": "1.0", "id": 1, "method": "ping"})["error"]["code"] == ERR_INVALID_REQUEST  # type: ignore[index]
    assert server.handle_message({"jsonrpc": "2.0", "id": None, "method": "ping"})["error"]["code"] == ERR_INVALID_REQUEST  # type: ignore[index]
    assert server.handle_message({"jsonrpc": "2.0", "id": True, "method": "ping"})["error"]["code"] == ERR_INVALID_REQUEST  # type: ignore[index]
    assert server.handle_message({"jsonrpc": "2.0", "id": 1.5, "method": "ping"})["error"]["code"] == ERR_INVALID_REQUEST  # type: ignore[index]
    assert server.handle_message({"jsonrpc": "2.0", "id": 7, "method": "nope/method"})["error"]["code"] == ERR_METHOD_NOT_FOUND  # type: ignore[index]
    assert (
        server.handle_message({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "no_such_tool"}})[  # type: ignore[index]
            "error"
        ]["code"]
        == ERR_INVALID_PARAMS
    )

    # tools/list exposes all 8 tools
    tools = server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})
    assert isinstance(tools, dict)
    assert [t["name"] for t in tools["result"]["tools"]] == [
        "remember",
        "recall",
        "feedback",
        "sleep",
        "status",
        "ingest_file",
        "list",
        "retire",
    ]

    # Parse error on NaN & malformed JSON, plus ensure_ascii escaping of Unicode & U+2028 line separator
    in_buf = io.StringIO(
        'not valid json\n'
        '{"jsonrpc":"2.0","id":NaN,"method":"ping"}\n'
        '{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"remember","arguments":{"content":"日本語\\u2028テスト","memory_id":"jp1"}}}\n'
    )
    out_buf = io.StringIO()
    assert server.serve_stdio(stdin=in_buf, stdout=out_buf) == 0
    raw_lines = out_buf.getvalue().splitlines()
    assert len(raw_lines) == 3  # U+2028 did NOT split into multiple lines!
    assert all(line.isascii() for line in raw_lines)  # Safe on ASCII-locale stdout!
    parsed = [json.loads(line) for line in raw_lines]
    assert parsed[0]["error"]["code"] == ERR_PARSE
    assert parsed[1]["error"]["code"] == ERR_PARSE
    assert parsed[2]["id"] == 10 and parsed[2]["result"]["isError"] is False


def test_mcp_closed_loop_validation_additional_props_and_failure_resilience() -> None:
    mem = LivingMemory(mode="agent")
    server = AHSMCPServer(mem, auto_sleep_every=2, max_pending_traces=2)

    # additionalProperties: False enforced across tools
    assert _call_tool(server, "remember", {"content": "hello", "id": "typo"})["isError"] is True
    assert _call_tool(server, "status", {"extra": 1})["isError"] is True
    assert _call_tool(server, "remember", {"content": "hello", "memory_id": "bad#clone1"})["isError"] is True
    # OverflowError (10**400) & out-of-range initial_energy / dt rejected cleanly as tool errors
    assert _call_tool(server, "remember", {"content": "hello", "initial_energy": 10**400})["isError"] is True
    assert _call_tool(server, "remember", {"content": "hello", "initial_energy": 1e-9})["isError"] is True
    assert _call_tool(server, "remember", {"content": "hello", "initial_energy": 99.0})["isError"] is True
    assert _call_tool(server, "sleep", {"dt": 1e308})["isError"] is True
    assert _call_tool(server, "sleep", {"dt": -0.5})["isError"] is True

    r1 = _call_tool(server, "remember", {"content": "API rate limit v1 is 60 req/min.", "memory_id": "rate_v1"})
    r2 = _call_tool(server, "remember", {"content": "API rate limit v2 supersedes v1: 300 req/min.", "memory_id": "rate_v2"})
    assert r1["isError"] is False and r2["isError"] is False

    # Read-only recall returns no recall_id
    ro = _call_tool(server, "recall", {"query": "API rate limit", "top_k": 2, "read_only": True})
    assert ro["isError"] is False and _payload(ro)["recall_id"] is None

    rec1 = _call_tool(server, "recall", {"query": "current API rate limit", "top_k": 2})
    rid1 = _payload(rec1)["recall_id"]
    assert isinstance(rid1, str) and rid1.startswith("rc_")

    # Typo in adopted_ids & weight > 2.0 are rejected WITHOUT consuming or punishing trace!
    assert _call_tool(server, "feedback", {"recall_id": rid1, "adopted_ids": ["rate_typo"]})["isError"] is True
    assert _call_tool(server, "feedback", {"recall_id": rid1, "adopted_ids": {"rate_v2": 99.0}})["isError"] is True
    assert _call_tool(server, "feedback", {"recall_id": rid1, "adopted_ids": [""]})["isError"] is True
    assert mem.swarm.cells["rate_v2"].rejection_count == 0

    # Valid feedback succeeds, double-settle fails cleanly
    fb1 = _call_tool(server, "feedback", {"recall_id": rid1, "adopted_ids": ["rate_v2"]})
    assert fb1["isError"] is False and "auto_sleep" not in _payload(fb1)
    assert _call_tool(server, "feedback", {"recall_id": rid1, "adopted_ids": ["rate_v2"]})["isError"] is True

    # 2nd feedback triggers auto_sleep_every=2
    rec2 = _call_tool(server, "recall", {"query": "current API rate limit", "top_k": 2})
    rid2 = _payload(rec2)["recall_id"]
    fb2 = _call_tool(server, "feedback", {"recall_id": rid2, "adopted_ids": {"rate_v2": 1.0, "rate_v1": 0.0}})
    assert fb2["isError"] is False and "auto_sleep" in _payload(fb2)

    # Bounded pending trace cache evicts oldest
    t1 = _payload(_call_tool(server, "recall", {"query": "API rate limit", "top_k": 1}))["recall_id"]
    t2 = _payload(_call_tool(server, "recall", {"query": "API rate limit", "top_k": 1}))["recall_id"]
    t3 = _payload(_call_tool(server, "recall", {"query": "API rate limit", "top_k": 1}))["recall_id"]
    assert _call_tool(server, "feedback", {"recall_id": t1, "adopted_ids": []})["isError"] is True
    assert _call_tool(server, "feedback", {"recall_id": t2, "adopted_ids": []})["isError"] is False
    assert _call_tool(server, "feedback", {"recall_id": t3, "adopted_ids": []})["isError"] is False

    # Partial feedback failure (e.g. disk full after settle_feedback mutated state) MUST evict trace (no zombie!)
    class _FailingStore:
        def exists(self) -> bool:
            return True

        def save(self, _sw: object) -> int:
            raise OSError("disk full")

        def save_state_only(self, _sw: object) -> None:
            raise OSError("disk full")

    mem.store = _FailingStore()  # type: ignore[assignment]
    mem.auto_save = True
    rec_fail = _call_tool(server, "recall", {"query": "API rate limit", "top_k": 1})
    rid_fail = _payload(rec_fail)["recall_id"]
    res_fail = _call_tool(server, "feedback", {"recall_id": rid_fail, "adopted_ids": []})
    assert res_fail["isError"] is True and "disk full" in res_fail["content"][0]["text"]
    assert rid_fail not in server._pending_traces


def test_mcp_ingest_file_security_symlinks_extensions_and_limits(tmp_path: Path) -> None:
    allowed = tmp_path / "docs"
    allowed.mkdir()
    md = allowed / "deploy.md"
    md.write_text("# Deploy Guide\nAlways run database migrations before blue-green traffic cutover.\n", encoding="utf-8")
    env_file = allowed / ".env"
    env_file.write_text("SECRET_TOKEN=supersecret\n", encoding="utf-8")
    py_file = allowed / "script.py"
    py_file.write_text("print('not allowed by default extensions')\n", encoding="utf-8")
    outside = tmp_path / "secret.md"
    outside.write_text("top secret outside root", encoding="utf-8")

    # Symlink spoofing .md extension pointing to .env inside root, and symlink escaping root
    spoof_link = allowed / "innocent.md"
    spoof_link.symlink_to(env_file)
    escape_link = allowed / "escape.md"
    escape_link.symlink_to(outside)

    # 1. Disabled by default when ingest_root is None
    srv_disabled = AHSMCPServer(LivingMemory(mode="wiki"))
    dis = _call_tool(srv_disabled, "ingest_file", {"path": str(md)})
    assert dis["isError"] is True and "disabled" in dis["content"][0]["text"]

    # 2. Enabled with ingest_root + tight size limit
    server = AHSMCPServer(LivingMemory(mode="wiki"), ingest_root=allowed, max_file_bytes=200, max_total_bytes=400)

    # Valid .md inside root succeeds (including relative path & id_prefix revision)
    ok = _call_tool(server, "ingest_file", {"path": "deploy.md"})
    assert ok["isError"] is False and _payload(ok)["ingested_chunks"] >= 1
    rev = _call_tool(server, "ingest_file", {"path": "deploy.md", "id_prefix": "v2/"})
    assert rev["isError"] is False and all(mid.startswith("v2/") for mid in _payload(rev)["memory_ids"])

    # Single-file extension check blocks .py
    assert _call_tool(server, "ingest_file", {"path": "script.py"})["isError"] is True
    # Dotfile .env blocked
    assert _call_tool(server, "ingest_file", {"path": ".env", "extensions": [".env"]})["isError"] is True
    # Symlink spoofing .md -> .env blocked
    assert _call_tool(server, "ingest_file", {"path": "innocent.md"})["isError"] is True
    # Symlink escaping ingest_root blocked WITHOUT leaking resolved outside path!
    esc = _call_tool(server, "ingest_file", {"path": "escape.md"})
    assert esc["isError"] is True
    assert str(outside) not in esc["content"][0]["text"]

    # Oversized file rejected before reading unbounded bytes
    huge = allowed / "huge.md"
    huge.write_text("x" * 500, encoding="utf-8")
    assert _call_tool(server, "ingest_file", {"path": "huge.md"})["isError"] is True


def test_storage_long_origin_ids_and_recall_germination_persistence(tmp_path: Path) -> None:
    store_dir = tmp_path / "long_id_store"
    long_id = "org/" + ("segment_" * 40) + "v1"  # > 300 chars (> U256!)
    assert len(long_id) > 256

    mem = LivingMemory.open(store_dir, mode="wiki", auto_save=True)
    mem.remember("Rare quantum backup procedure step one.", memory_id=long_id)
    # Put cell to sleep into dormant SPORE and save
    mem.swarm._sporulate_cell(mem.swarm.cells[long_id])
    mem.save()

    # Reload must NOT raise KeyError (no U256 truncation!)
    reloaded = LivingMemory.load(store_dir, auto_save=True)
    assert long_id in reloaded.swarm.cells
    assert reloaded.swarm.cells[long_id].state.value == "SPORE"

    # Recall wakes dormant spore AND persists ACTIVE state immediately when auto_save=True
    rec = reloaded.recall("Rare quantum backup procedure", top_k=1)
    assert rec.germinated_ids == [long_id]
    reloaded_again = SwarmSnapshotStore(store_dir).load()
    assert reloaded_again.cells[long_id].state.value == "ACTIVE"


def test_broken_pipe_exits_cleanly() -> None:
    class _BrokenStdout:
        def write(self, _s: str) -> int:
            raise BrokenPipeError("client disconnected")

        def flush(self) -> None:
            pass

    server = AHSMCPServer(LivingMemory())
    in_buf = io.StringIO('{"jsonrpc":"2.0","id":1,"method":"ping"}\n')
    assert server.serve_stdio(stdin=in_buf, stdout=_BrokenStdout()) == 0  # type: ignore[arg-type]


def test_mcp_real_subprocess_stdio_cli_flags_and_persistence(tmp_path: Path) -> None:
    """Verify both `python -m ahs.mcp_server` and `ahs mcp --store ...` over real stdio pipes."""
    store_dir = tmp_path / "mcp_store"
    env = dict(os.environ)
    env["AHS_STORE"] = str(store_dir)
    env["AHS_MODE"] = "wiki"
    env["AHS_PROVIDER"] = "local"

    session1_requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "remember",
                "arguments": {
                    "memory_id": "arch_01",
                    "content": "We use PostgreSQL 16 with pg_stat_statements enabled in production.",
                },
            },
        },
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "status", "arguments": {}}},
    ]
    proc1 = subprocess.run(
        [sys.executable, "-m", "ahs.mcp_server"],
        input="\n".join(json.dumps(m) for m in session1_requests) + "\n",
        text=True,
        capture_output=True,
        env=env,
        timeout=20,
        check=False,
    )
    assert proc1.returncode == 0, f"stderr: {proc1.stderr}"
    out1 = [json.loads(line) for line in proc1.stdout.splitlines() if line.strip()]
    assert [m["id"] for m in out1] == [1, 2, 3]
    assert out1[0]["result"]["protocolVersion"] == "2025-06-18"
    assert out1[2]["result"]["structuredContent"]["mode"] == "wiki"

    # Session 2 tests `ahs mcp --store <path> --mode wiki` (subcommand flags!) with empty env vars ignored cleanly
    clean_env = dict(os.environ)
    clean_env["AHS_STORE"] = "   "
    clean_env["AHS_PROVIDER"] = ""
    clean_env["AHS_MODE"] = "  "
    session2_requests = [
        {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "recall", "arguments": {"query": "PostgreSQL production database", "top_k": 1}},
        },
    ]
    proc2 = subprocess.run(
        [sys.executable, "-m", "ahs.cli", "mcp", "--store", str(store_dir), "--mode", "wiki"],
        input="\n".join(json.dumps(m) for m in session2_requests) + "\n",
        text=True,
        capture_output=True,
        env=clean_env,
        timeout=20,
        check=False,
    )
    assert proc2.returncode == 0, f"stderr: {proc2.stderr}"
    out2 = [json.loads(line) for line in proc2.stdout.splitlines() if line.strip()]
    assert [m["id"] for m in out2] == [10, 11]
    assert "structuredContent" not in out2[1]["result"]  # 2025-03-26 omits structuredContent
    recalled = json.loads(out2[1]["result"]["content"][0]["text"])
    assert recalled["count"] == 1
    assert recalled["memories"][0]["memory_id"] == "arch_01"
    assert recalled["recall_id"].startswith("rc_")
