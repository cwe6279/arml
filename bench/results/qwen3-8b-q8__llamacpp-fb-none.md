### qwen3-8b-q8, llamacpp-fb-none, 26 tasks x 3 runs

| | arml | native |
|---|---|---|
| Tasks done right | 54 of 78 | 60 of 78 |
| - one tool | 18 of 21 | 21 of 21 |
| - exact arguments | 6 of 9 | 9 of 9 |
| - several steps | 12 of 18 | 9 of 18 |
| - no tool needed | 12 of 12 | 9 of 12 |
| - missing or impossible | 3 of 12 | 9 of 12 |
| - facts that change | 3 of 6 | 3 of 6 |
| Runs with no format error | 42 of 78 | 78 of 78 |
| Format errors | MAX_STEPS x9, NO_BLOCKS x21, STRAY_CLOSE x3, TOOL_BAD_JSON x3, UNCLOSED x3 | none |
| Lint warnings (ARML only) | OUTPUT_WITH_TOOL x126 | none |
| Invented tools | 0 | 0 |
| Steps per task | 2.58 | 2.04 |
| Output tokens per task | 86 | 48 |
| Seconds per task | 3.43 | 1.92 |

Task by task: arml alone got 6 right, native alone got 12, both 48, neither 12 (sign test p = 0.238).
Only arml: spanish, until. Only native: seconds, send-what, time, unknown-contact.
