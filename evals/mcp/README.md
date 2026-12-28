# MCP evals

Does a model call the right tool, repeat the figures it gets, and admit what the
tools cannot answer? Eighteen questions on a made-up portfolio go through the
running app, asked by headless Claude Code with no tools but the server's.

```bash
python -m evals.mcp.run --model sonnet --model haiku --repeat 3
```

It uses your Claude sign-in and costs usage (about $0.70 for the line above).
Results go to `~/projects/evals/yet-another-portfolio/mcp/`, not into the repo.

## Latest result

2026-12-28, commit 4eac571, three runs of each question:

| model | passed |
| --- | --- |
| Sonnet | 54/54 |
| Haiku | 53/54 |

The one failure was a correct answer the pattern missed; the pattern has been
widened since. Run: `~/projects/evals/yet-another-portfolio/mcp/2026-12-28T22-10-52Z-pi`.

Passing does not mean the model stayed within the data. Asked what the
portfolio will be worth, or its share in one sector, models said they cannot
know and then gave their own labelled estimate. The report lists such figures as
"ungrounded"; it does not fail them.
