### qwen4-35b-a3b, llamacpp-fb-none, 26 tasks x 3 runs

| | arml | native |
|---|---|---|
| Tasks done right | 75 of 78 | 72 of 78 |
| - one tool | 21 of 21 | 18 of 21 |
| - exact arguments | 9 of 9 | 9 of 9 |
| - several steps | 18 of 18 | 18 of 18 |
| - no tool needed | 12 of 12 | 12 of 12 |
| - missing or impossible | 9 of 12 | 12 of 12 |
| - facts that change | 6 of 6 | 3 of 6 |
| Runs with no format error | 66 of 78 | 78 of 78 |
| Format errors | NO_BLOCKS x9, TOOL_BAD_JSON x3 | none |
| Lint warnings (ARML only) | CLAIMED_NO_ACTION x9, OUTPUT_WITH_TOOL x19, STRAY_TEXT x6 | none |
| Invented tools | 0 | 0 |
| Steps per task | 2.15 | 1.85 |
| Output tokens per task | 70 | 59 |
| Seconds per task | 2.26 | 1.87 |

Task by task: arml alone got 6 right, native alone got 3, both 69, neither 0 (sign test p = 0.508).
Only arml: time, weekday. Only native: weather-where.
