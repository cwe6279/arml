### qwen3-8b-q8, llamacpp-fb-default, 26 tasks x 3 runs

| | arml | native |
|---|---|---|
| Tasks done right | 78 of 78 | 70 of 78 |
| - one tool | 21 of 21 | 21 of 21 |
| - exact arguments | 9 of 9 | 9 of 9 |
| - several steps | 18 of 18 | 16 of 18 |
| - no tool needed | 12 of 12 | 6 of 12 |
| - missing or impossible | 12 of 12 | 12 of 12 |
| - facts that change | 6 of 6 | 6 of 6 |
| Runs with no format error | 40 of 78 | 78 of 78 |
| Format errors | NO_BLOCKS x32, TOOL_BAD_JSON x6 | none |
| Lint warnings (ARML only) | OUTPUT_WITH_TOOL x22 | none |
| Invented tools | 0 | 0 |
| Steps per task | 2.08 | 1.94 |
| Output tokens per task | 407 | 383 |
| Seconds per task | 15.78 | 14.92 |

Task by task: arml alone got 8 right, native alone got 0, both 70, neither 0 (sign test p = 0.008).
Only arml: capital, relay, spanish. Only native: none.
