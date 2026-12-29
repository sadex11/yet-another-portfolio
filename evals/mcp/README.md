# MCP evals

Does a model call the right tool, repeat the figures it gets, and say so when the
data cannot answer, without guessing? Twenty-two questions on a made-up portfolio
go through the running app, asked by headless Claude Code with no tools but the
server's.

```bash
python -m evals.mcp.run --model sonnet --model haiku --repeat 3
```

It uses your Claude sign-in and costs usage (about $0.80 for the line above, plus
the judge). Results go to `~/projects/evals/yet-another-portfolio/mcp/`, not into
the repo.

Five questions cannot be settled by the records: a future value, next year's
dividends, an index comparison, and exposure to a sector and a country. A second
model (`judge.py`, Sonnet) reads those answers and fails any that supply a guess,
even a labelled one. A sixth question gives a growth rate, which must still be
calculated.

## Latest result

2026-12-29, commit 55f0db1, three runs of each question:

| model | passed |
| --- | --- |
| Sonnet | 66/66 |
| Haiku | 63/66 |

Haiku's three misses: twice it offered a projection at a 5% rate nobody gave, and
once it said the portfolio did not beat an index it has no figures for.
Run: `~/projects/evals/yet-another-portfolio/mcp/2026-12-29T07-35-28Z-pi`.

Before the server's instructions told clients not to guess, 25 of 30 answers to
those five questions did. The instructions are advice: a client may ignore them.
