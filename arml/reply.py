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
- **Near misses of ARML's own tags.** `<tool_name="X">…</tool_name>` (Qwen4, lint code
  TOOL_TAG_MALFORMED), a close written as a second opening tag, `<tool name="X">{…}<tool>`
  (Gemma 4 E4B, Inkling 2 Mini), and attributes escaped as in a JSON string,
  `<check type=\"file_exists\">` (Amazon Ergo 1.0, lint code TAG_ATTR_ESCAPED). `from_native` mends these too. Calls it cannot read for sure
  (broken JSON, no tool name) are left for the lint to report.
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
# The `<` before `tool` is optional: Flash Next wrote `<tool_call>\ntool name="X">{…}` too.
_NAME = re.compile(r"<function=([^>\s]+)>|<?tool[=\s]+(?:name\s*=\s*)?[\"']?([^\"'>\s]+)[\"']?\s*>", re.I)
# The tool's own name used as the tag, inside <tool_call>: <readThermometer>{…}</readThermometer>.
_TAG_NAME = re.compile(r"^\s*<([A-Za-z_][\w\-]*)>\s*(?=\{)")
_NOT_A_TOOL_NAME = {"tool", "tools", "function", "parameter", "invoke", "think", "output", "tool_call"}
# A generic word where the name belongs; the real name is in the arguments:
# <function=tool><parameter=name>X</parameter><parameter=arguments>{…}, <tool=call>{"name": X, …}.
_WRAPPER_NAMES = {"tool", "call", "function", "tool_call", "invoke"}
# A name a tool could have. Anything else (`<tool=*>`) is not guessed at.
_IDENT = re.compile(r"^[A-Za-z_][\w.\-]*$")
_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)(?=</parameter>|<parameter=|</function>|</tool>|\Z)", re.S | re.I)
# A near miss of the opening tag: <tool_name="X">, <tool-name=X>, <tool:name="X">. Qwen4-35B-A3B
# wrote <tool_name="comfy_image">{…}</tool> in Fuse Agents, and the call never ran.
# It closed the block with </tool_name>, so both ends need mending.
MALFORMED_TOOL_TAG = re.compile(r"(?<!`)<tool[_\-:.]name\s*=\s*[\"']?([A-Za-z0-9_.\-]+)[\"']?\s*>", re.I)
_MALFORMED_CLOSE = re.compile(r"(?<!`)</tool[_\-:.]name\s*>", re.I)
# The close written as a second opening tag, right after the JSON: <tool name="x">{…}<tool>.
# Gemma 4 E4B and Inkling 2 Mini wrote this in the benchmark.
_OPEN_AS_CLOSE = re.compile(r'(<tool\s+name\s*=\s*"[^"]+"\s*>\s*\{[^<>]*\})\s*<tool>', re.I)
# Attributes written as if inside a JSON string: <check type=\"file_exists\">, <tool name=\"x\">.
# Amazon Ergo 1.0 wrote these in Fuse Agents, the check type read as empty and the task never
# validated. Only ARML's own tags (and <check>, the child of <validate>) are mended, and never
# inside a <tool> body, where \" is legitimate JSON (HTML in a write_file argument).
ESCAPED_ATTR_TAG = re.compile(
    r'<(?:think|tool|output|o|halt|code|validate|guardrail|check)\b[^<>]*?\\"[^<>]*>', re.I)
_TOOL_BODY = re.compile(r"<tool\b[^<>]*>(.*?)</tool\s*>", re.S | re.I)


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

    out = _unescape_attrs(text)
    out = MALFORMED_TOOL_TAG.sub(lambda m: f'<tool name="{m.group(1)}">', out)
    out = _MALFORMED_CLOSE.sub("</tool>", out)
    out = _OPEN_AS_CLOSE.sub(r"\1</tool>", out)
    out = _TOOL_CALL.sub(tool_call, out)
    return _BARE_FUNCTION.sub(bare, out)


def _unescape_attrs(text: str) -> str:
    """Opening tags written with \\" for quotes, mended outside <tool> bodies."""
    if '\\"' not in text:
        return text
    bodies = [m.span(1) for m in _TOOL_BODY.finditer(text)]
    def fix(m: re.Match) -> str:
        if any(a <= m.start() < b for a, b in bodies):
            return m.group(0)
        return m.group(0).replace('\\"', '"')
    return ESCAPED_ATTR_TAG.sub(fix, text)


def _read_call(body: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """(name, arguments) from the inside of one native call, or None."""
    m = _NAME.search(body)
    name = (m.group(1) or m.group(2)) if m else None
    if not name:
        t = _TAG_NAME.match(body)
        name = t.group(1) if t and t.group(1).lower() not in _NOT_A_TOOL_NAME else None
    params = {k.strip(): _value(v) for k, v in _PARAM.findall(body)}
    if not params:
        obj = _first_json_object(body)
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and not name:
            name = obj["name"]
            params = _args(obj.get("arguments", obj.get("parameters", {})))
        elif isinstance(obj, dict):
            params = obj
    key = next((k for k in ("name", "tool") if isinstance(params.get(k), str)), None)
    named_args = key and ("arguments" in params or "parameters" in params)
    if key and ((name and name.lower() in _WRAPPER_NAMES) or (not name and named_args)):
        rest = {k: v for k, v in params.items() if k != key}
        name, params = params[key], _args(params.get("arguments", params.get("parameters", rest)))
    return (name, params) if name and _IDENT.match(name) else None


def _args(args: Any) -> Dict[str, Any]:
    if isinstance(args, str):                          # some servers send arguments as a string
        try:
            args = json.loads(args)
        except ValueError:
            return {}
    return args if isinstance(args, dict) else {}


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
