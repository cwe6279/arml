# Benchmark: ARML or native tool calls?

Local model servers (llama.cpp, Ollama, vLLM, LM Studio) parse tool calls themselves, using
each model's own chat template. That is the format the model was trained on. ARML asks the
model to write its tool calls as text instead. This benchmark runs the same model on the same
tasks both ways.

```bash
python bench/native_vs_arml.py --model qwen3:8b                           # the server's default thinking
python bench/native_vs_arml.py --model qwen3:8b --reasoning-effort none   # thinking off
python bench/native_vs_arml.py --model qwen3:8b --model gemma4:latest --runs 5 --url http://localhost:8080/v1
```

No dependencies. Any server with the OpenAI-compatible chat API works. Results go to
`bench/results/`: a summary (`.md`, `.json`), every conversation (`.transcripts.jsonl`) and the
ARML turns in the shared log format (`.turns.jsonl`). Each turn's outcome carries `task_ok`,
whether its task passed, so `training_example(rec, strict=True)` keeps only clean turns from
tasks that came out right. The `.jsonl` files are not committed.

## This is a baseline, not a verdict

A model off the shelf was trained on its own tool format and has never seen ARML. Comparing
the two on that model gives native tool calls a head start. ARML's claim is about a model
trained on it, so the fair test has three arms:

| Arm | Model | Format | Status |
|---|---|---|---|
| 1 | base model | native tool calls | measured here |
| 2 | base model | ARML | measured here |
| 3 | the same model, fine-tuned on ARML | ARML | needs a tuned model |

- **Arm 3 beats arm 1:** ARML has earned its place as a format models write.
- **Arm 3 only matches arm 1:** the case for ARML rests on pooled, comparable logs alone.
- **Arm 2 against arm 1,** which is all this benchmark can measure today, shows the cost of
  asking for ARML without training. It says nothing about which format is better.

What arms 1 and 2 are still good for:

- **The starting gap.** How far an untuned model is from writing ARML correctly is the
  distance fine-tuning has to close.
- **What to train on.** The failed ARML turns are logged with their lint codes
  (`.turns.jsonl`). They show which mistakes each model makes.
- **The "before" number** for arm 3.

A tuned model is one more `--model`, so arm 3 needs no new code. It does need tasks the model
never saw in training: hold these 26 out of the training set, or add new ones before scoring.

## The two modes

| | `arml` | `native` |
|---|---|---|
| How the model learns the tools | `format_rules(tools)` in the system prompt | the request's `tools` field |
| How it calls one | a `<tool name="…">{json}</tool>` block in its text | the server's `tool_calls` |
| How the result comes back | a user message, `Result of weather: …`, as in `examples/minimal_harness.py` | a `tool` message |
| Calls per response | the first `<tool>` only (ARML's rule) | every call in the response |

Both modes get the same identity line and the same behaviour rules ("nothing runs between
responses", "facts that change come from a tool"). ARML's prompt carries those rules next to
its format rules, so native mode is given them too. Otherwise the comparison would measure
the prompt, not the format. `--no-native-rules` leaves them out.

## The tasks

26 tasks on 7 fake tools with fixed data (weather, calculate, clock, calendar, contacts,
send_message, set_timer). Nothing real is sent, and every task has a known right answer.

| Group | Tasks | What it tests |
|---|---|---|
| One tool | 7 | the right tool with the right argument |
| Exact arguments | 3 | "90 seconds" into a `minutes` parameter, an expression kept intact |
| Several steps | 6 | chains where one result feeds the next call |
| No tool needed | 4 | answering without reaching for a tool |
| Missing or impossible | 4 | asking or declining instead of acting on a guess |
| Facts that change | 2 | the day and the calendar come from a tool, not from memory |

A task passes when every needed call was made with correct arguments, no call was made that
the request did not ask for, no tool was invented, an action such as `send_message` ran once
and not twice, and the final answer says the right thing.

## What is reported

- **Tasks done right**, in total and per group.
- **Format errors.** For ARML these are its own lint errors, such as `NO_BLOCKS` (a plain-text
  answer) or `UNCLOSED`. For native: `TOOL_BAD_JSON`, `CALL_AS_TEXT` (the call came back as
  text because the server's parser missed it) and `EMPTY`. `MAX_STEPS` in either mode means
  the model was still calling tools after 6 steps.
- **Invented tools**, steps, output tokens and seconds per task.
- **Task by task:** how many task runs only one mode got right, with a sign test. With 26
  tasks and 3 runs, a difference of a few tasks is noise. Read the p value before the totals.

## Reading the result

- A format error is not a failed task. A right answer in plain text is `NO_BLOCKS` in ARML:
  the user got the answer, but the turn is not one to train on.
- Thinking changes the picture. With thinking off, ARML's `<think>` block is the only place the
  model can reason, and native mode has none. Run both settings.
- One server's parser is not every server's. `CALL_AS_TEXT` depends on the server and the
  model's template as much as on the model.

## Results so far (arms 1 and 2)

Measured on 2026-12-03 and 04 with five models on one llama.cpp build (commit 59b7165),
`-ngl 999 -fa on -c 32768 --parallel 1 --jinja` (Qwen4: `-c 65536`), temperature 0, 3 runs.
Thinking was either the server's default or off (`reasoning_effort: none`).
The ARML runs used `--reasoning-fallback` and `--native-dialects`, and include the parser fixes
in ARML commit 3d4e67c (a tool call with no arguments, `<tool name="clock"></tool>`, now parses;
near misses such as `<tool name="x">{…}<tool>` are mended). The strict column subtracts the tasks
that passed only because a reply was rescued: read from the reasoning field (`FROM_REASONING`) or
rewritten from a native dialect (`FROM_NATIVE`, which never fired). Summaries are in
`results/*__latest-*.md`; the earlier build's are in `results/*__llamacpp-fb-*.md`.

| Model | Thinking | Native | ARML | ARML strict | Earlier build: native / ARML / strict |
|---|---|---|---|---|---|
| Inkling 2 Mini UD-Q4_K_XL | default | **78** | 75 | 75 | 78 / 72 / 72 |
| Inkling 2 Mini UD-Q4_K_XL | none* | **78** | 72 | 69 | 78 / 75 / 75 |
| Inkling 2 Mini UD-Q8_K_XL | default | **78** | 72 | 72 | 78 / 75 / 72 |
| Inkling 2 Mini UD-Q8_K_XL | none* | 78 | 78 | 75 | 78 / 78 / 75 |
| Gemma 4 E4B Q8_0 | default | 75 | 78 | 75 | 78 / 78 / 78 |
| Gemma 4 E4B Q8_0 | off | 45 | **75** | **75** | 45 / 75 / 75 |
| Qwen3-8B Q8_0 | default | 72 | 72 | 72 | 70 / 78 / 78 |
| Qwen3-8B Q8_0 | off | 60 | 60 | 60 | 60 / 54 / 54 |
| Qwen4-35B-A3B Q8_0 | default | 78 | 78 | 78 | 78 / 78 / 78 (same build) |
| Qwen4-35B-A3B Q8_0 | off | 72 | 75 | 75 | 72 / 75 / 75 (same build) |

Each cell counts task runs done right, out of 78. \*`reasoning_effort: none` reduces Inkling's
thinking but does not turn it off. On Gemma and Qwen it turns thinking off completely. The earlier
build is mainline b12611 or later (2026-11-27), without the parser fixes; Qwen4 cannot load on it,
so its runs there are a repeat on the new build, and they came out identical.

**Read the differences in steps of 3.** At temperature 0 the three runs of a task almost always
agree, so a model passes or fails a whole task, and 78 is closer to 26 independent checks than
to 78. Moving to the new build flipped one or two tasks per model in either direction (Qwen3-8B
lost "until" and "weather-where" in ARML; Inkling Q4 with thinking off gained "tomorrow" and
lost "lookup-send" and "unknown-contact"). Differences of 3 to 6 are within that swing; only Gemma's thinking-off gap
(30) and Qwen4's thinking-off clock misses hold up across builds.

- **Gemma 4 E4B, thinking off:** native returns 33 empty replies (36 on the earlier build),
  which come from its chat template. They follow a tool message. Writing ARML as text avoids them.
- **Qwen3-8B, thinking on:** a tie at 72. ARML missed "until" (it called `clock`, then copied
  the `<halt>` example from the format rules) and "weather-where" (it guessed city after city
  until `MAX_STEPS`). Native missed "capital" and "spanish": final answers that leave out the fact.
  27 ARML replies were plain text with no blocks; the runtime accepts those as answers.
- **Qwen3-8B, thinking off:** the parser fix is worth one task. "time" used to fail on
  `<tool name="clock"></tool>`; it now passes, and ARML ties native at 60. The other misses are
  not format failures: the model answers without calling the tool, gets the units wrong, or
  repeats the same call until it hits `MAX_STEPS`. There were no `<tool_call>` leaks.
- **Qwen4-35B-A3B:** the first model to get every task right in both formats with thinking on.
  With thinking off, native mode never called `clock` for the time or the day of the week. It
  answered with a made-up date ("Thursday, June 12, 2025") in all 3 runs of both tasks. ARML
  called the tool every time, and its only misses were on "What's the weather like?": it
  guessed a city before asking.
- **Inkling 2 Mini:** a tool-trained model that can still lose to ARML. It fails in two ways:
  - It writes ARML inside its thinking channel. The fallback recovers these.
  - It thinks, then ends its turn without writing any ARML (`EMPTY`). On the new build this hit
    calendar (Q4, thinking on), flight and text (Q8, thinking on), and lookup-send and
    unknown-contact (Q4, thinking off). Which tasks it hits moves between builds; that it
    happens does not. Its native template goes from thinking straight into a tool-call channel,
    and ARML has no such step. This is the failure the fine-tune (arm 3) is meant to remove.
