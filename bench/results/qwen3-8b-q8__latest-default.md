### qwen3-8b-q8, latest-default, 26 tasks x 3 runs

| | arml | native |
|---|---|---|
| Tasks done right | 72 of 78 | 72 of 78 |
| - one tool | 21 of 21 | 21 of 21 |
| - exact arguments | 9 of 9 | 9 of 9 |
| - several steps | 15 of 18 | 18 of 18 |
| - no tool needed | 12 of 12 | 6 of 12 |
| - missing or impossible | 9 of 12 | 12 of 12 |
| - facts that change | 6 of 6 | 6 of 6 |
| Runs with no format error | 42 of 78 | 78 of 78 |
| Format errors | MAX_STEPS x3, NO_BLOCKS x27, TOOL_BAD_JSON x6 | none |
| Lint warnings (ARML only) | OUTPUT_WITH_TOOL x48 | none |
| Invented tools | 0 | 0 |
| Steps per task | 2.15 | 1.96 |
| Output tokens per task | 417 | 379 |
| Seconds per task | 16.17 | 14.75 |

Task by task: arml alone got 6 right, native alone got 6, both 66, neither 0 (sign test p = 1.0).
Only arml: capital, spanish. Only native: until, weather-where.
