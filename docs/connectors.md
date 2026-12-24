# Connectors

A connector is a folder named after it (`a-z`, digits, `_`) with a
`connector.toml`. They are read from `connectors/` in this repository, from
`[connectors] paths` in your config and from `YAP_CONNECTORS`.

**A connector is ordinary Python run with the app's rights: it can read your
credentials. Only add folders you trust.**

`python -m yap.core.cli setup add <name>` writes a working starting point.

## connector.toml

```toml
label = "My broker"            # required
order = 100                    # position in lists and sync order

[download]                     # a browser download button
site = "My broker online"
output = "file"                # or "values": read numbers off a page
files = 1                      # statements per run
budget_usd = "1.00"            # AI driver's spending cap
login = "persisted"            # or "each_time": the run waits for your login

[import]                       # statement files
label = "My broker"
platform = "My broker"         # P2P platform name
source = "my_broker"           # recorded on the transactions
priority = 100                 # lower is tried first when detecting
hint = "Export under History"
asset_classes = ["etf"]        # pages that preselect this format

[config]                       # its table in config.toml
section = "my_broker"
required = ["token"]

[portfolio]
fund_kinds = []                # extra fund kinds it records

[prices]
isin_classes = []              # asset classes whose ISINs prices.py prices
```

## mapping.toml: import without code

```toml
[file]
delimiter = ";"
decimal = ","
date_format = "%d.%m.%Y"

[columns]                      # date and amount are required
date = "Booking date"
amount = "Amount"
type = "Type"
currency = "Currency"
id = "Transaction ID"

[defaults]
asset_class = "p2p"            # etf stock crypto bond fund p2p
currency = "EUR"

[types]                        # their word = BUY SELL DIVIDEND INTEREST FEE
"Repayment" = "PRINCIPAL_REPAYMENT"  # DEPOSIT WITHDRAWAL PRINCIPAL_REPAYMENT
```

Amounts are signed: money out is negative. Outside P2P, map `symbol`, `isin` or
`name` too. Without an `id` column, rows are recognised by their content, so
importing an overlapping period again adds nothing twice.

## importer.py: import with code

```python
def detect(upload) -> bool: ...
def parse(conn, upload, options) -> tuple[list[LedgerRecord], list[tuple[int, str]]]: ...
```

`upload` and `options` are `yap.core.imports.Upload` and `ParseOptions`. The
second list holds `(row index, reason)` for rows left out. `yap.core.parsers.common`
has the date and number helpers. `importer.py` wins over `mapping.toml`.

## sync.py: an API

```python
def build(ctx) -> Importer: ...
```

The importer has `name`, `asset_class`, `cursor_classes`, `sources` and
`async fetch(ctx, since) -> list[LedgerRecord]`. Raise
`yap.core.config.ConfigError` from `build` when the login is missing: the job is
then skipped. Read settings with `ctx.config.section("name")`. See
`connectors/coinmate/`.

## prices.py

A module-level `SOURCE` with `name`, `async history(asset, start, end, ctx)` and
`async latest(asset, ctx)`, returning `PricePoint`s.

## browser.py: scripted download

```python
async def download(page, date_from, date_to, out_dir) -> list[Path]: ...
```

`page` is a Playwright page in a profile kept per connector. Raise
`yap.core.downloads.script.LoginRequired` when the login form shows.

## browser.md: AI download

Plain steps for Claude, on top of `yap/core/downloads/browser_rules.md`: which
page to open, how to set the dates, which button is the download. It drives your
own browser through Claude in Chrome, needs the `claude` CLI, and costs model
usage per run. It never gets a password; log in yourself.

## values.py

For `output = "values"`: `RESULT_SCHEMA` (the JSON the run returns),
`save(data, folder) -> Path`, `preview(conn, path) -> dict` and
`apply(conn, path) -> int`. Nothing is written to the database before you confirm.

## commands.py

`COMMANDS`, a tuple of `yap.core.cli.Subcommand`, adds verbs to the CLI.

## A repository of connectors

```
my-connectors/
  connectors/
    my_broker/
      connector.toml
      mapping.toml
```

`setup add-repo <git url>` clones it next to your config and pins the commit;
`setup update-repo <name>` shows the diff and asks before moving.
