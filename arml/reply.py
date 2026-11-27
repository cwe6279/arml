"""Reading a model's ARML from what a server sends back.

Two ways a model's tool call can go missing even when the model chose the right call:

- **Wrong channel.** Servers that split a thinking model's output put the thinking in
  `reasoning_content` (llama.cpp, vLLM) or `reasoning` (Ollama, some gateways) and the rest in
  `content`. Inkling 2 Mini on llama.cpp wrote a correct `<think>…</think><tool name="clock">{}</tool>`
  inside its native thinking channel, so `content` came back empty. `reply_text` takes the ARML
  from the reasoning when the content is empty.
- **Native dialect.** A model trained on its own tool format falls back to it. Qwen writes
  `<tool_call>` in three shapes: its XML (`<function=NAME><parameter=KEY>value</parameter>`), its
  JSON (`{"name": …, "arguments": …}`), and ARML wrapped in `<tool_call>`, plus hybrids of these.
  `from_native` rewrites each one as an ARML `<tool>` block.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Mapping, Optional, Tuple

# The opening tag of any ARML block (see BlockType). `<tool_call>` is not one: `\b` needs a
# non-word character after "tool".
_BLOCK_OPEN = re.compile(r"<(?:think|tool|output|halt|code|validate|guardrail)\b", re.I)
REASONING_KEYS = ("reasoning_content", "reasoning")

# Qwen's native call: <tool_call> … </tool_call> (the close is often missing), or a bare
# <function=NAME> … </function>.
_TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|(?=<tool_call>)|\Z)", re.S | re.I)
_BARE_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|(?=<function=)|\Z)", re.S | re.I)
_NAME = re.compile(r"<function=([^>\s]+)>|<tool[=\s]+(?:name\s*=\s*)?[\"']?([^\"'>\s]+)[\"']?\s*>", re.I)
_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)(?=</parameter>|<parameter=|</function>|</tool>|\Z)", re.S | re.I)


def reply_text(message: Mapping[str, Any], fallback: bool = True, native: bool = False) -> str:
    """The ARML text of one assistant message (a dict with `content`, maybe `reasoning_content`).

    With `fallback`, an empty `content` is replaced by the reasoning from its first ARML block on,
    if the reasoning has one. The model's own thinking before that block is left out: it is the
    server's reasoning, not ARML. Content that has any text is returned as it is, so a reply that
    answered in plain text is never overridden by something the model only thought about.
    With `native`, native tool calls are then rewritten as ARML (see `from_native`).
    """
    text = message.get("content") or ""
    if fallback and not text.strip():
        for key in REASONING_KEYS:
            reasoning = message.get(key) or ""
            m = _BLOCK_OPEN.search(reasoning) or (_TOOL_CALL.search(reasoning) if native else None)
            if m:
                text = reasoning[m.start():]
                break
    return from_native(text) if native else text


def from_native(text: str) -> str:
    """`text` with each native tool call it recognises rewritten as `<tool name="…">{json}</tool>`.
    Text without one comes back unchanged. A call it cannot read (no tool name) is left as it is,
    so the lint still reports it."""
    def tool_call(m: re.Match) -> str:
        call = _read_call(m.group(1))
        return _arml(*call) if call else m.group(0)

    def bare(m: re.Match) -> str:
        call = _read_call(m.group(0))
        return _arml(*call) if call else m.group(0)

    out = _TOOL_CALL.sub(tool_call, text)
    return _BARE_FUNCTION.sub(bare, out)


def _read_call(body: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """(name, arguments) from the inside of one native call, or None."""
    m = _NAME.search(body)
    name = (m.group(1) or m.group(2)) if m else None
    params = {k.strip(): _value(v) for k, v in _PARAM.findall(body)}
    if not params:
        obj = _first_json_object(body)
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and not name:
            name = obj["name"]
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):                  # some servers send arguments as a string
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            params = args if isinstance(args, dict) else {}
        elif isinstance(obj, dict):
            params = obj
    return (name, params) if name else None


def _value(raw: str) -> Any:
    """A <parameter> value as Qwen's own parser reads it: JSON if it parses, else the text."""
    v = raw.strip()
    try:
        return json.loads(v)
    except ValueError:
        return v


def _first_json_object(text: str) -> Any:
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            return obj
        except ValueError:
            start = text.find("{", start + 1)
    return None


def _arml(name: str, params: Dict[str, Any]) -> str:
    return f'<tool name="{name}">{json.dumps(params, ensure_ascii=False)}</tool>'
