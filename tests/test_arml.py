"""ARML: visible vs silent text, streaming, shorthand tags, lint and canonical form.

Several cases are real failures from a voice assistant (running on a small home device)
that spoke text as it streamed in.
"""
import os
import random

import pytest
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arml import BlockType, StreamParser, canonical, is_clean, lint, parse

VOICE_NOTE = (
    "Got it. I'll note the reservation.\n\n<think>User booked a Denver flight; dates are now "
    "March 3 and 4. Reservation details are in their email. Stop the pending "
    "flight search.</think>\n\n<output>Should I have the agent read the email?</output>"
)

CORPUS = [
    VOICE_NOTE,
    '<think>Need the weather first.</think>\n<tool name="weather">{"city": "Paris"}</tool>',
    "<output>Here's what I found.</o>",
    "<o>Short form. Two sentences.</o>",
    '<output>Run this:\n<code lang="python">print(1 < 2)</code>\nDone.</output>',
    "Use the `<code execute=\"true\">` block for that. <output>See above.</output>",
    "<think>Something is wrong.</think><halt reason=\"loop\"/>",
    "Fine. <think>half a thought that never ends. Second sentence",
    "x < y and a <b>bold</b> word. </think> <output>ok</output>",
    "<output>Total: 3 < 5, and <think> is a word here</output>",
    "Plain text only, no tags. Two sentences.",
]


def chunked(text, rng):
    i = 0
    while i < len(text):
        n = rng.randint(1, 9)
        yield text[i:i + n]
        i += n


def stream(text, rng):
    sp = StreamParser()
    events = [e for ch in chunked(text, rng) for e in sp.feed(ch)] + sp.close()
    return sp, events


def words(s):
    return " ".join(s.split())


# ── visible vs silent ────────────────────────────────────────────

def test_silent_blocks_are_never_visible():
    r = parse(VOICE_NOTE)
    assert "Denver" not in r.visible_text()
    assert words(r.visible_text()) == "Got it. I'll note the reservation. Should I have the agent read the email?"


def test_an_unclosed_block_hides_everything_after_it():
    r = parse("Fine. <think>half a thought. Second sentence")
    assert r.visible_text() == "Fine."
    assert r.dangling == ["think"] and not r.is_well_formed()
    # text() keeps its old meaning: everything outside complete blocks
    assert "half a thought" in r.text()


def test_stray_closing_tags_are_dropped_and_reported():
    r = parse("All done. </think> <output>ok</output>")
    assert r.visible_text() == "All done.\n\nok"
    assert r.stray_closes == ["think"]


# ── shorthand ────────────────────────────────────────────────────

def test_mixed_shorthand_is_one_block():
    # Was the example in parse()'s own docstring, and matched nothing.
    r = parse("<output>Here's what I found.</o>")
    assert r.output() is not None and r.output().content == "Here's what I found."
    assert r.output().tag == "output" and r.aliased == ["o"]


def test_registered_tags_keep_their_names():
    from arml import create_parser
    p = create_parser().register("answer", BlockType.OUTPUT)
    r = p.parse("<answer>yes</answer>")
    assert r.blocks[0].tag == "answer" and r.visible_text() == "yes"


# ── streaming ────────────────────────────────────────────────────

def test_streaming_matches_the_batch_parser_for_any_chunking():
    for seed in range(40):
        rng = random.Random(seed)
        for text in CORPUS:
            sp, events = stream(text, rng)
            batch = parse(text)
            got = [(b.tag, b.content, b.attributes) for b in sp.blocks]
            want = [(b.tag, b.content, b.attributes) for b in batch.blocks]
            assert got == want, (seed, text)
            shown = "".join(e.text for e in events if e.kind == "text")
            assert words(shown) == words(batch.visible_text().replace("\n\n", " ")), (seed, text)
            assert sp.dangling == batch.dangling and sp.stray_closes == batch.stray_closes, (seed, text)


def test_a_silent_block_is_held_until_it_closes():
    sp = StreamParser()
    shown = []
    for ch in VOICE_NOTE:                       # one character at a time
        shown += [e.text for e in sp.feed(ch) if e.kind == "text"]
        assert "Denver" not in "".join(shown)
    shown += [e.text for e in sp.close() if e.kind == "text"]
    assert "read the email?" in "".join(shown)


def test_output_streams_as_it_arrives():
    sp = StreamParser()
    first = sp.feed("<output>Hello there, this is")
    assert [e.text for e in first] == ["Hello there, this is"]
    assert sp.feed(" the end.</outp") == [type(first[0])("text", text=" the end.")]
    assert [e.kind for e in sp.feed("ut>")] == ["block"]


def test_a_less_than_sign_is_not_held_forever():
    sp = StreamParser()
    assert [e.text for e in sp.feed("3 < 5 and 2 <")] == ["3 < 5 and 2 "]
    assert [e.text for e in sp.feed(" 4")] == ["< 4"]


# ── lint ─────────────────────────────────────────────────────────

def codes(text):
    return {i.code for i in lint(text)}


def test_lint_flags_what_a_parser_had_to_forgive():
    assert codes("") == {"EMPTY"}
    assert "UNCLOSED" in codes("<think>never closed")
    assert "STRAY_CLOSE" in codes("ok </tool> <output>x</output>")
    assert "TOOL_NO_NAME" in codes("<tool>{}</tool>")
    assert "TOOL_BAD_JSON" in codes('<tool name="a">not json at all</tool>')
    assert "TOOL_JSON_REPAIRED" in codes('<tool name="a">{"q": "x",}</tool>')
    assert "NO_ACTION" in codes("<think>just thinking</think>")
    assert "NO_BLOCKS" in codes("Plain text only.")
    assert "OUTPUT_WITH_TOOL" in codes('<tool name="a">{}</tool><output>done</output>')
    assert {"MIXED_ALIAS", "SHORTHAND"} <= codes("<output>x</o>")
    assert "STRAY_TEXT" in codes(VOICE_NOTE)


def test_clean_responses_pass():
    good = '<think>Need the weather.</think>\n<tool name="weather">{"city": "Paris"}</tool>'
    assert lint(good) == [] and is_clean(good)
    assert not is_clean("<think>never closed")


# ── canonical ────────────────────────────────────────────────────

def test_canonical_form_is_one_spelling():
    messy = "<think> plan it </think>\n\n\n<tool name='weather'>{\"city\":\"Paris\"}</tool><o>Done.</o>"
    want = ('<think>plan it</think>\n\n<tool name="weather">{"city": "Paris"}</tool>'
            "\n\n<output>Done.</output>")
    assert canonical(messy) == want
    assert canonical(want) == want                  # stable
    assert parse(canonical(messy)).visible_text() == parse(messy).visible_text()


def test_canonical_leaves_repaired_json_as_written():
    text = '<tool name="a">{"q": "x",}</tool>'
    assert canonical(text) == text


# ── prompt ───────────────────────────────────────────────────────

def test_format_rules_list_exact_tools_and_switch_for_voice():
    from arml.prompt import format_rules
    tools = [{"name": "weather", "description": "Current weather.",
              "parameters": {"city": {"type": "string", "required": True}}}]
    text = format_rules(tools)
    assert "- weather: Current weather." in text and "city (string, required)" in text
    assert '<tool name="weather">{"city": "value"}</tool>' in text
    assert "No <output> in the same response as a <tool>" in text and "SPOKEN" not in text
    voice = format_rules(tools, spoken=True)
    assert "may only acknowledge" in voice and "Do not read your plan out loud" in voice
    assert "<code" not in text and "<code" in format_rules(tools, code=True)


# ── turn records ─────────────────────────────────────────────────

def test_turn_records_lint_redact_and_round_trip(tmp_path):
    from arml.record import TurnRecord, append, read, training_example
    rec = TurnRecord.from_response(
        '<think>Text her.</think><tool name="send_sms">{"to": "212-555-0199", "body": "hi"}</tool>',
        model="m", harness="test/1", session="s", turn=1,
        context=[{"role": "user", "content": "text me at 212-555-0199 or a@b.com"}],
        system="You are a test.")
    assert rec.clean and rec.blocks == ["think", "tool:send_sms"]
    assert "212-555-0199" not in rec.to_json() and "a@b.com" not in rec.to_json()
    assert rec.system is None and len(rec.system_sha256) == 64
    path = str(tmp_path / "turns.jsonl")
    append(path, rec.set_outcome(tool_ok=True, user="accepted"))
    (back,) = list(read(path))
    assert back.outcome == {"tool_ok": True, "user": "accepted"}
    ex = training_example(back, system="You are a test.")
    assert ex["messages"][0]["role"] == "system" and ex["messages"][-1]["content"] == back.canonical


def test_bad_turns_are_kept_but_never_become_training_examples():
    from arml.record import TurnRecord, training_example
    broken = TurnRecord.from_response("Sure. <think>never closed", model="m", harness="t")
    assert not broken.clean and "UNCLOSED" in broken.lint and broken.canonical is None
    assert training_example(broken) is None
    corrected = TurnRecord.from_response("<output>It is 9 pm.</output>", model="m", harness="t")
    assert training_example(corrected) is not None
    corrected.set_outcome(user="corrected", note="it was 10 pm")
    assert training_example(corrected) is None
    with pytest.raises(ValueError):
        corrected.set_outcome(user="loved it")


# ── behavior checks, from a voice assistant's real logs ──────────

def test_lint_catches_what_went_wrong_in_the_field():
    # It invented a tool result: the venue's hours, as an "event", before the agent replied.
    assert "FAKE_RESULT" in codes("<output>(Event: g6f40, step 1 done: open until 10 p.m.)</output>")
    assert "FAKE_RESULT" in {i.code for i in lint("<output>[[result]] ok</output>", reserved=[r"\[\[result\]\]"])}
    # "Let me check your calendar" with no tool that could.
    assert "ANNOUNCED_NO_ACTION" in codes("<output>Let me check your calendar for tomorrow.</output>")
    assert "ANNOUNCED_NO_ACTION" not in codes(
        '<tool name="calendar">{"day": "tomorrow"}</tool><output>Let me check.</output>')
    # Claimed a text went out when nothing sent it.
    assert "CLAIMED_NO_ACTION" in codes("<output>I've sent the summary.</output>")
    # Long spoken replies, numbers read aloud.
    long = "<output>" + "word " * 45 + "</output>"
    assert "LONG_SPOKEN" in {i.code for i in lint(long, spoken=True)} and "LONG_SPOKEN" not in codes(long)
    assert "SPOKEN_NUMBER" in {i.code for i in lint("<output>Texting 212-555-0199 now.</output>", spoken=True)}


def test_deliberate_silence_is_a_valid_response():
    assert is_clean("<think>They are talking to someone else.</think><output/>")
    assert parse("<output/>").visible_text() == ""


def test_strict_leaves_out_warnings_and_a_failed_task_is_never_good():
    from arml.record import TurnRecord, training_example
    early = TurnRecord.from_response('<tool name="weather">{"city": "Lisbon"}</tool>'
                                     "<output>The weather is: {result}.</output>", model="m", harness="h")
    early.set_outcome(tool_ok=True)
    assert early.lint == ["OUTPUT_WITH_TOOL"] and early.clean
    assert early.good() and not early.good(strict=True)
    assert training_example(early) is not None and training_example(early, strict=True) is None
    short = TurnRecord.from_response("<o>Hi.</o>", model="m", harness="h")      # info only: still strict-good
    assert short.lint == ["SHORTHAND"] and training_example(short, strict=True) is not None
    done = TurnRecord.from_response("<output>Sent.</output>", model="m", harness="h")
    assert done.good(strict=True)
    done.set_outcome(task_ok=False, note="send_message called 2 times, expected 1")
    assert not done.good() and training_example(done) is None
    assert done.outcome == {"task_ok": False, "note": "send_message called 2 times, expected 1"}


def test_info_codes_match_the_lint_levels():
    from arml.lint import INFO_CODES
    assert [i.level for i in lint("<o>Hi.</o>") if i.code in INFO_CODES] == ["info"]
    assert all(i.code in INFO_CODES for i in lint("<o>Hi.</o>") if i.level == "info")


def test_tools_notice_and_its_rule():
    from arml import format_rules, tools_notice
    n = tools_notice(added=[{"name": "search", "description": "Web search.",
                             "parameters": {"query": {"type": "string", "required": True}}}],
                     removed=["old_tool"], renamed={"get_quote": "stock_price"})
    assert n.startswith("TOOLS CHANGED (from the runtime).")
    assert "- search: Web search." in n and "query (string, required)" in n
    assert "- get_quote is now stock_price" in n and "- old_tool" in n
    with pytest.raises(ValueError):
        tools_notice()
    assert "TOOLS CHANGED notice" in format_rules([]) and "TOOLS CHANGED notice" in format_rules([], spoken=True)
    assert format_rules([]) == format_rules([])                      # the system prompt never varies
    assert "FAKE_RESULT" in [i.code for i in lint("<output>TOOLS CHANGED: you now have search.</output>")]


def test_reply_text_takes_arml_from_the_reasoning_when_content_is_empty():
    """Inkling 2 Mini on llama.cpp wrote its ARML inside its native thinking channel."""
    from arml import reply_text
    lost = {"content": "", "reasoning_content": "Need the date. Use clock.<think>Use clock.</think>\n"
                                               '<tool name="clock">{}</tool>'}
    assert reply_text(lost) == '<think>Use clock.</think>\n<tool name="clock">{}</tool>'
    assert reply_text(lost, fallback=False) == ""
    assert reply_text({"content": "", "reasoning": '<tool name="x">{}</tool>'}) == '<tool name="x">{}</tool>'
    assert reply_text({"content": "", "reasoning_content": "just thinking"}) == ""      # no ARML there
    said = {"content": "It is sunny.", "reasoning_content": '<tool name="weather">{}</tool>'}
    assert reply_text(said) == "It is sunny."           # an answer is never overridden
    assert reply_text({"content": None}) == ""


def test_from_native_rewrites_qwen_tool_calls_as_arml():
    """Every shape below is a real Qwen3.8 Flash Next reply from distill run 4."""
    from arml.reply import from_native
    want = '<tool name="getTemperature">{"room": "office"}</tool>'
    assert from_native("<tool_call>\n<function=getTemperature>\n<parameter=room>\noffice\n</parameter>\n"
                       "</function>\n</tool_call>") == want                          # Qwen XML
    assert from_native('<tool_call>\n{"name": "getTemperature", "arguments": {"room": "office"}}\n'
                       "</tool_call>") == want                                       # Qwen JSON
    assert from_native('<tool_call>\n<tool name="getTemperature">\n{"room": "office"}\n</tool>\n'
                       "</tool_call>") == want                                       # ARML inside
    assert from_native('<tool_call>\n<tool name="getTemperature">{"room": "office"}</tool>') == want
    assert from_native("<tool_call>\n<tool name=\"getTemperature\">\n  <parameter=room>\n    office\n"
                       "  </parameter>\n</function>\n</tool_call>") == want          # hybrid
    assert from_native('<tool_call>\n<function=getTemperature>\n{"room": "office"}\n</parameter>\n'
                       "</function>\n</tool_call>") == want                          # XML name, JSON args
    assert from_native("<tool_call>\n<tool=travel_time>\n{\"destination\": \"airport\"}\n</tool>\n") == \
        '<tool name="travel_time">{"destination": "airport"}</tool>'
    assert from_native("<function=fx_rate>\n<parameter=pair>\nUSD/JPY\n</parameter>\n</function>") == \
        '<tool name="fx_rate">{"pair": "USD/JPY"}</tool>'                            # no wrapper
    assert from_native("<function=f><parameter=n>3</parameter></function>") == '<tool name="f">{"n": 3}</tool>'
    plain = '<think>x</think><tool name="a">{}</tool>'
    assert from_native(plain) == plain                    # ARML is left alone
    assert from_native("<tool_call>\nnothing here\n</tool_call>") == "<tool_call>\nnothing here\n</tool_call>"


def test_a_near_miss_tool_tag_is_linted_and_mended():
    """Qwen4-35B-A3B in Fuse Agents, 2026-12-03: the image call never ran. It closed the block
    with </tool_name> too, so mending only the opening tag is not enough."""
    from arml.reply import from_native
    real = ('Got it — M.L. Let me make the card.\n\n'
            '<tool_name="comfy_image">{"prompt": "Elegant luxury birthday card", "width": 1024}</tool_name>')
    codes = [i.code for i in lint(real)]
    assert "TOOL_TAG_MALFORMED" in codes and not parse(real).tools()
    mended = from_native(real)
    assert [(t.name, t.params()) for t in parse(mended).tools()] == \
        [("comfy_image", {"prompt": "Elegant luxury birthday card", "width": 1024})]
    assert "UNCLOSED" not in [i.code for i in lint(mended)]
    for near in ("<tool-name=comfy_image>{}</tool-name>", "<tool:name='comfy_image'>{}</tool>",
                 '<TOOL_NAME = "comfy_image">{}</tool_name>'):
        assert from_native(near) == '<tool name="comfy_image">{}</tool>'
    quoted = 'Write `<tool_name="x">` as <tool name="x">.'
    assert from_native(quoted) == quoted and "TOOL_TAG_MALFORMED" not in [i.code for i in lint(quoted)]


def test_other_near_misses_from_the_logs_are_mended():
    """Each input is a real reply: the benchmark (Gemma 4 E4B, Inkling 2 Mini) or distill runs
    (Flash Next). Calls that cannot be read for sure are left alone, so the lint reports them."""
    from arml.reply import from_native
    calls = lambda t: [(b.name, b.params()) for b in parse(from_native(t)).tools()]
    # the close written as a second opening tag
    t = '<tool name="weather">{"city": "Your city"}<tool>\n<output>Which city?</output>'
    assert calls(t) == [("weather", {"city": "Your city"})] and "UNCLOSED" not in [i.code for i in lint(from_native(t))]
    # a generic word where the tool's name belongs
    assert calls("<tool_call>\n<function=tool>\n<parameter=name>\ncurrent_wait\n</parameter>\n"
                 '<parameter=arguments>\n{"desk": "help desk"}\n</parameter>\n</function>\n</tool_call>') == \
        [("current_wait", {"desk": "help desk"})]
    assert calls('<tool_call>\n<tool=call>\n{"name": "get_price", "arguments": {"item": "desk chair"}}\n</tool>') == \
        [("get_price", {"item": "desk chair"})]
    # inside <tool_call>: the < missing, or the tool's name as the tag
    assert calls('<tool_call>\ntool name="flight_status">{"flight_number": "BA 98"}</tool>') == \
        [("flight_status", {"flight_number": "BA 98"})]
    assert calls('<tool_call>\n<readThermometer>\n{"room": "garage"}\n</readThermometer>\n</tool_call>') == \
        [("readThermometer", {"room": "garage"})]
    assert calls("<tool_call>\n<tool>\n<parameter=name>\naqi\n</parameter>\n<parameter=arguments>\n"
                 '{"area": "Hillcrest"}\n</parameter>\n</function>\n</tool_call>') == [("aqi", {"area": "Hillcrest"})]
    # not guessed: no name, a wildcard name, broken JSON. Each still fails the lint.
    for t in ('<tool_call>\n<tool>\n{"plant": "monstera"}\n</tool>', '<tool_call>\n<tool=*>\n</tool>',
              '<tool name="clock">{"}</tool>'):
        assert any(i.level == "error" for i in lint(from_native(t))), t


def test_reply_text_can_read_native_calls_too():
    from arml import reply_text
    msg = {"content": "<tool_call>\n<function=clock>\n</function>\n</tool_call>"}
    assert reply_text(msg) == msg["content"]                                  # off by default
    assert reply_text(msg, native=True) == '<tool name="clock">{}</tool>'
    lost = {"content": "", "reasoning_content": 'Plan.<tool_call>{"name": "clock", "arguments": {}}</tool_call>'}
    assert reply_text(lost, native=True) == '<tool name="clock">{}</tool>'


def test_an_empty_block_parses():
    """Qwen3-8B wrote <tool name="clock"></tool> in the benchmark, a call with no arguments.
    The parser needed one character between the tags, so it read as unclosed and stray."""
    t = '<tool name="clock"></tool>\n<output>Checking.</output>'
    assert [(b.tag, b.name) for b in parse(t).tools()] == [("tool", "clock")]
    assert not {"UNCLOSED", "STRAY_CLOSE"} & {i.code for i in lint(t)}
    assert is_clean("<output></output>")              # the same deliberate silence as <output/>


def test_escaped_attributes_are_linted_and_mended():
    # Amazon Ergo 1.0 in Fuse Agents: the check type read as empty and the task never validated.
    from arml.reply import from_native
    t = ('<think>Verify the page.</think>\n<validate task_id="1">\\n  <check type=\\"file_exists\\" '
         'target=\\"v8-engine/index.html\\">v8-engine/index.html</check>\\n</validate>')
    assert any(i.code == "TAG_ATTR_ESCAPED" for i in lint(t))
    mended = from_native(t)
    assert '<check type="file_exists" target="v8-engine/index.html">' in mended
    assert not any(i.code == "TAG_ATTR_ESCAPED" for i in lint(mended))
    assert from_native('<tool name=\\"clock\\">{}</tool>') == '<tool name="clock">{}</tool>'


def test_escaped_quotes_inside_tool_json_are_left_alone():
    from arml.reply import from_native
    t = '<tool name="write_file">{"path": "a.html", "content": "<code class=\\"x\\">hi</code>"}</tool>'
    assert from_native(t) == t
    assert not any(i.code == "TAG_ATTR_ESCAPED" for i in lint(t))


def test_a_claimed_restart_with_no_block_is_flagged():
    # Qwen4-35B-A3B in Fuse Agents claimed "I just restarted it" after code that only probed ports.
    assert any(i.code == "CLAIMED_NO_ACTION" for i in lint("<output>I just restarted it, it's spawning now.</output>"))
