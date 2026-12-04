### qwen4-35b-a3b, llamacpp-fb-default, 26 tasks x 3 runs

| | arml | native |
|---|---|---|
| Tasks done right | 78 of 78 | 78 of 78 |
| - one tool | 21 of 21 | 21 of 21 |
| - exact arguments | 9 of 9 | 9 of 9 |
| - several steps | 18 of 18 | 18 of 18 |
| - no tool needed | 12 of 12 | 12 of 12 |
| - missing or impossible | 12 of 12 | 12 of 12 |
| - facts that change | 6 of 6 | 6 of 6 |
| Runs with no format error | 75 of 78 | 78 of 78 |
| Format errors | NO_BLOCKS x3 | none |
| Lint warnings (ARML only) | CLAIMED_NO_ACTION x3, OUTPUT_WITH_TOOL x9, STRAY_TEXT x3 | none |
| Invented tools | 0 | 0 |
| Steps per task | 2.15 | 1.92 |
| Output tokens per task | 162 | 80 |
| Seconds per task | 4.77 | 2.45 |

Task by task: arml alone got 0 right, native alone got 0, both 78, neither 0 (sign test p = 1.0).
Only arml: none. Only native: none.
