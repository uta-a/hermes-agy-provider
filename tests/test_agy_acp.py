"""Unit tests for the persistent Google Antigravity (agy) ACP provider plugin."""

from __future__ import annotations

import concurrent.futures
import importlib.util
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
_hermes_home = Path(os.environ.get("HERMES_HOME", "")) if os.environ.get("HERMES_HOME") else Path.home() / "AppData" / "Local" / "hermes"
for _candidate in (_hermes_home / "hermes-agent", Path.home() / ".hermes" / "hermes-agent"):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
        break

_spec = importlib.util.spec_from_file_location("agy_acp_test_client", PLUGIN_ROOT / "client.py")
assert _spec and _spec.loader
agy_client = importlib.util.module_from_spec(_spec)
sys.modules["agy_acp_test_client"] = agy_client
_spec.loader.exec_module(agy_client)


MOCK_ACP_SERVER = textwrap.dedent(
    r"""
    import json, os, sys, time

    session_counter = 0
    session_models = {}
    session_efforts = {}

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if "method" not in msg:
            continue
        rid = msg.get("id")
        method = msg["method"]
        params = msg.get("params") or {}

        if method == "initialize":
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "Mock AGY ACP", "version": "1.0.0"},
            }})
        elif method == "session/new":
            session_counter += 1
            sid = f"sess-{os.getpid()}-{session_counter}"
            session_models[sid] = "gemini-4-neon"
            session_efforts[sid] = "high"
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "sessionId": sid,
                "configOptions": [
                    {
                        "id": "model",
                        "name": "Model",
                        "category": "model",
                        "type": "select",
                        "currentValue": "gemini-4-neon",
                        "options": [
                            {"value": "gemini-4-neon", "name": "Gemini 4 Neon"},
                            {"value": "gemini-4-carbon", "name": "Gemini 4 Carbon"},
                            {"value": "gemini-4-hydrogen", "name": "Gemini 4 Hydrogen"},
                        ],
                    },
                    {
                        "id": "thought_level",
                        "name": "Thinking Level",
                        "category": "thought_level",
                        "type": "select",
                        "currentValue": "high",
                        "options": [
                            {"value": "low", "name": "Low"},
                            {"value": "medium", "name": "Medium"},
                            {"value": "high", "name": "High"},
                            {"value": "xhigh", "name": "Extra"},
                        ],
                    },
                ],
            }})
        elif method == "session/set_config_option":
            sid = params["sessionId"]
            cid = params["configId"]
            val = params["value"]
            if cid == "model":
                session_models[sid] = val
            elif cid == "thought_level":
                session_efforts[sid] = val
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "session/prompt":
            sid = params["sessionId"]
            model = session_models.get(sid, "unknown")
            effort = session_efforts.get(sid, "unknown")
            prompt_blocks = params.get("prompt") or []
            prompt_text = "".join(b.get("text", "") for b in prompt_blocks if b.get("type") == "text")

            if "TRIGGER_CRASH" in prompt_text:
                sys.exit(2)

            if "TRIGGER_PERMISSION" in prompt_text:
                send({"jsonrpc": "2.0", "id": 9999, "method": "session/request_permission", "params": {"tool": "shell"}})

            if "TRIGGER_TOOL_CALL" in prompt_text:
                send({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": "Need weather tool."},
                    },
                }})
                tc_payload = json.dumps({
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": json.dumps({"city": "Tokyo"})},
                })
                send({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"<tool_call>{tc_payload}</tool_call>"},
                    },
                }})
            else:
                send({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": "thinking..."},
                    },
                }})
                is_delta = "Conversation transcript:" not in prompt_text
                for part in [f"pid={os.getpid()} ", f"sid={sid} ", f"delta={int(is_delta)} ", f"model={model} ", f"effort={effort}"]:
                    send({"jsonrpc": "2.0", "method": "session/update", "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": part},
                        },
                    }})
                    time.sleep(0.01)

            send({"jsonrpc": "2.0", "id": rid, "result": {
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": 120,
                    "outputTokens": 15,
                    "cachedReadTokens": 10,
                    "thoughtTokens": 5,
                    "totalTokens": 135,
                },
            }})
        elif method == "session/close":
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        else:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown"}})
    """
)


class TestAgyACPClient(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.mock_script = self.tmp_path / "mock_agy_acp.py"
        self.mock_script.write_text(MOCK_ACP_SERVER, encoding="utf-8")

    def tearDown(self) -> None:
        agy_client.shutdown_all_processes()
        self._tmpdir.cleanup()

    def _make_client(self):
        return agy_client.AgyACPClient(
            acp_command=sys.executable,
            acp_args=["-u", str(self.mock_script)],
            acp_cwd=str(self.tmp_path),
            persistent=True,
        )

    @staticmethod
    def _extract_server_pid(text: str) -> str:
        for tok in text.split():
            if tok.startswith("pid="):
                return tok.split("=", 1)[1]
        raise AssertionError(f"No pid= token found in {text!r}")

    def test_split_model_and_effort_are_independent(self):
        self.assertEqual(agy_client.split_model_and_effort("neon"), ("gemini-4-neon", None))
        self.assertEqual(agy_client.split_model_and_effort("agy-acp/neon", reasoning_effort="high"), ("gemini-4-neon", "high"))
        self.assertEqual(agy_client.split_model_and_effort("agy/hydrogen", reasoning_effort="xhigh"), ("gemini-4-hydrogen", "xhigh"))
        # Legacy suffixed ID still decomposes cleanly, with explicit effort taking precedence.
        self.assertEqual(agy_client.split_model_and_effort("gemini-4-neon-low"), ("gemini-4-neon", "low"))
        self.assertEqual(
            agy_client.split_model_and_effort("gemini-4-hydrogen-low", reasoning_effort="high"),
            ("gemini-4-hydrogen", "high"),
        )

    def test_list_models_returns_pure_models_only(self):
        client = self._make_client()
        models = client.list_models()
        self.assertEqual(models, ["gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon"])

    def test_persistent_process_reused_with_separate_model_and_effort(self):
        client = self._make_client()

        r1 = client.chat.completions.create(
            model="neon",
            reasoning_effort="medium",
            messages=[{"role": "user", "content": "hello"}],
        )
        pid1 = client.subprocess_pid
        srv_pid1 = self._extract_server_pid(r1.choices[0].message.content)
        self.assertIsNotNone(pid1)
        self.assertIn("model=gemini-4-neon", r1.choices[0].message.content)
        self.assertIn("effort=medium", r1.choices[0].message.content)
        self.assertEqual(r1.choices[0].message.reasoning, "thinking...")
        self.assertEqual(r1.usage.prompt_tokens, 120)
        self.assertEqual(r1.usage.completion_tokens, 15)
        self.assertEqual(r1.usage.prompt_tokens_details.cached_tokens, 10)

        r2 = client.chat.completions.create(
            model="hydrogen",
            reasoning_effort="low",
            messages=[{"role": "user", "content": "world"}],
        )
        pid2 = client.subprocess_pid
        srv_pid2 = self._extract_server_pid(r2.choices[0].message.content)
        self.assertEqual(pid2, pid1)
        self.assertEqual(srv_pid2, srv_pid1)
        self.assertIn("model=gemini-4-hydrogen", r2.choices[0].message.content)
        self.assertIn("effort=low", r2.choices[0].message.content)

    def test_concurrent_sessions_on_single_persistent_process(self):
        client = self._make_client()

        def _call(model_name: str, effort: str):
            return client.chat.completions.create(
                model=model_name,
                reasoning_effort=effort,
                messages=[{"role": "user", "content": f"ping {model_name}"}],
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_call, "gemini-4-neon", "xhigh")
            f2 = pool.submit(_call, "gemini-4-hydrogen", "low")
            r1, r2 = f1.result(timeout=15), f2.result(timeout=15)

        self.assertIn("model=gemini-4-neon", r1.choices[0].message.content)
        self.assertIn("effort=xhigh", r1.choices[0].message.content)
        self.assertIn("model=gemini-4-hydrogen", r2.choices[0].message.content)
        self.assertIn("effort=low", r2.choices[0].message.content)
        self.assertEqual(
            self._extract_server_pid(r1.choices[0].message.content),
            self._extract_server_pid(r2.choices[0].message.content),
        )

    def test_auto_respawn_after_crash(self):
        client = self._make_client()

        r1 = client.chat.completions.create(model="neon", messages=[{"role": "user", "content": "ok"}])
        old_pid = client.subprocess_pid
        old_srv_pid = self._extract_server_pid(r1.choices[0].message.content)
        self.assertIsNotNone(old_pid)

        with self.assertRaises(RuntimeError):
            client.chat.completions.create(model="neon", messages=[{"role": "user", "content": "TRIGGER_CRASH"}])

        r2 = client.chat.completions.create(model="hydrogen", reasoning_effort="medium", messages=[{"role": "user", "content": "recovered"}])
        new_pid = client.subprocess_pid
        new_srv_pid = self._extract_server_pid(r2.choices[0].message.content)
        self.assertIsNotNone(new_pid)
        self.assertNotEqual(new_pid, old_pid)
        self.assertNotEqual(new_srv_pid, old_srv_pid)

    def test_tool_calls_and_streaming(self):
        client = self._make_client()

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        res = client.chat.completions.create(
            model="gemini-4-neon",
            reasoning_effort="low",
            messages=[{"role": "user", "content": "TRIGGER_TOOL_CALL TRIGGER_PERMISSION"}],
            tools=tools,
            stream=False,
        )
        self.assertEqual(res.choices[0].finish_reason, "tool_calls")
        self.assertEqual(len(res.choices[0].message.tool_calls), 1)
        self.assertEqual(res.choices[0].message.tool_calls[0].function.name, "get_weather")
        self.assertEqual(res.choices[0].message.content, "")

        chunks = list(
            client.chat.completions.create(
                model="gemini-4-hydrogen",
                reasoning_effort="medium",
                messages=[{"role": "user", "content": "stream test"}],
                stream=True,
            )
        )
        content = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices and c.choices[0].delta.content)
        reasoning = "".join(
            c.choices[0].delta.reasoning or "" for c in chunks if c.choices and c.choices[0].delta.reasoning
        )
        self.assertIn("model=gemini-4-hydrogen", content)
        self.assertIn("effort=medium", content)
        self.assertEqual(reasoning, "thinking...")
        self.assertEqual(chunks[-1].usage.total_tokens, 135)

    def test_format_messages_preserves_tool_history_and_images(self):
        blocks = agy_client.format_messages_as_acp_prompt(
            [
                {"role": "system", "content": "Be concise."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look at this"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_9", "type": "function", "function": {"name": "search", "arguments": '{"q": "hi"}'}}
                    ],
                },
                {"role": "tool", "name": "search", "tool_call_id": "call_9", "content": "result_ok"},
            ]
        )
        self.assertEqual(blocks[0]["type"], "text")
        prompt_text = blocks[0]["text"]
        self.assertIn("<tool_call>", prompt_text)
        self.assertIn('"name": "search"', prompt_text)
        self.assertIn("Tool (name=search, tool_call_id=call_9):", prompt_text)
        self.assertIn("result_ok", prompt_text)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[1], {"type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo="})

    def test_sticky_session_reuse_sends_delta_and_rebuilds_on_rewind(self):
        client = self._make_client()

        # Turn 1: fresh session with full transcript
        m1 = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "turn 1"},
        ]
        r1 = client.chat.completions.create(model="gemini-4-neon", reasoning_effort="low", messages=m1)
        sid1 = client.last_session_id
        self.assertIsNotNone(sid1)
        self.assertIn("delta=0", r1.choices[0].message.content)

        # Turn 2: continuation of the same conversation -> reuses sid1 and sends delta only
        m2 = m1 + [
            {"role": "assistant", "content": r1.choices[0].message.content},
            {"role": "user", "content": "turn 2"},
        ]
        r2 = client.chat.completions.create(model="gemini-4-neon", reasoning_effort="high", messages=m2)
        sid2 = client.last_session_id
        self.assertEqual(sid2, sid1)
        self.assertIn("delta=1", r2.choices[0].message.content)
        self.assertIn("effort=high", r2.choices[0].message.content)

        # Turn 3: rewind / unrelated conversation -> opens a new session with full transcript
        m3 = [
            {"role": "system", "content": "Different system prompt."},
            {"role": "user", "content": "new chat"},
        ]
        r3 = client.chat.completions.create(model="gemini-4-hydrogen", reasoning_effort="medium", messages=m3)
        sid3 = client.last_session_id
        self.assertNotEqual(sid3, sid1)
        self.assertIn("delta=0", r3.choices[0].message.content)


if __name__ == "__main__":
    unittest.main()
