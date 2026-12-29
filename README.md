# Yet Another Portfolio

One place for your investments: ETFs, stocks, crypto, bonds, funds and P2P loans
in a local SQLite database, with a Streamlit app on top. You run it on your
own machine; portfolio data goes to an AI model only if you [connect an AI client](#ask-an-ai-client-mcp)
or use an AI browser download, which shows the model your provider's pages.

Two providers work out of the box, **Interactive Brokers** (Flex Web Service) and
**Coinmate** (API). Everything else is a *connector*: a folder you add yourself,
outside this repository, so what you use and how you log in stays private.

![Dashboard: portfolio value, profit and returns over time](docs/screenshots/dashboard.png)

| Holdings | Import |
| --- | --- |
| ![Stock holdings with profit and weight](docs/screenshots/holdings.png) | ![Statement upload and manual entry](docs/screenshots/import.png) |

*All figures in the screenshots are made up.*

## Quick start

Needs Python 3.12 or newer.

```bash
git clone https://github.com/sadex11/yet-another-portfolio.git
cd yet-another-portfolio
sh scripts/setup.sh      # installs into .venv and runs the setup wizard
.venv/bin/python -m streamlit run yap/app.py
```

By hand instead:

```bash
poetry install
poetry run playwright install chromium    # only for browser downloads
poetry run python -m yap.core.cli setup
poetry run python -m yap.core.cli init-db
poetry run python -m streamlit run yap/app.py
```

### Login

The app asks for a password or token once you set one:

```bash
python -m yap.core.cli auth set              # prompts for a password
python -m yap.core.cli auth set --generate   # or makes a token and prints it once
python -m yap.core.cli auth remove
```

Only a salted scrypt hash is stored, in `auth` next to the config file, so a
forgotten secret is replaced, not recovered. Each browser tab logs in again
after a reload. Until you set one there is no login.

The app answers only on this machine, as `localhost` or `127.0.0.1`. It speaks
plain HTTP, so to reach it from elsewhere set a login and use a VPN or a TLS
proxy, then name the address it is reached at:

```bash
# over a VPN: bind the VPN address, and allow the name or address you type
python -m streamlit run yap/app.py --server.address <VPN address> \
    --server.allowedHosts <VPN address or name>
# behind a proxy on the same machine: allow the public name
python -m streamlit run yap/app.py --server.allowedHosts <name>
```

## Ask an AI client (MCP)

The app also answers [MCP](https://modelcontextprotocol.io) at `/mcp`, on the
same port. It is off until you make a token:

```bash
python -m yap.core.cli mcp token            # valid 90 days, printed once
python -m yap.core.cli mcp token --days 30  # 1 to 365; replaces the old one
python -m yap.core.cli mcp status
python -m yap.core.cli mcp token --remove   # off again
```

Connect Claude Code:

```bash
claude mcp add --transport http yap http://127.0.0.1:8501/mcp \
  --header "Authorization: Bearer <token>"
```

The tools only read:

| Tool | What it returns |
| --- | --- |
| `get_data_status` | how current and complete the data is |
| `get_overview` | value, money invested, income and profit, in total and by class |
| `get_positions` | each holding: name, quantity, price, value, profit, weight |
| `get_performance` | returns, largest fall and monthly returns for a period |
| `get_contribution` | profit and value per holding over a period |
| `get_allocation` | shares by class, currency and largest holdings |
| `get_income` | dividends and interest by month, quarter or year |
| `list_transactions` | single transactions: date, type, asset, quantity, price, amount, source |

**What a tool returns goes to whichever model your client uses.** The web login
does not cover `/mcp`; the token does. With `server.baseUrlPath` set, the
path is `/<base path>/mcp`. It answers under the same names as the
app, so the `--server.address` and `--server.allowedHosts` above apply to it too.
The token is sent as is, so `/mcp` answers other machines only over HTTPS. If
a VPN already encrypts the way there, allow plain HTTP:

```toml
[mcp]
allow_plain_http = true
```

A request from this machine that says it was forwarded (`X-Forwarded-For`,
`Forwarded`, `X-Real-IP`, `Via`) needs HTTPS too: have a TLS proxy connect to
`127.0.0.1` and send `X-Forwarded-Proto: https`. A forwarder that adds no such
header (`ssh -L`, `socat`, nginx's plain `proxy_pass`) looks like a local
client and cannot be detected, so do not put one in front of the app without
TLS. A token from before tokens expired no longer works: run `cli mcp token`
again.

`claude mcp add` keeps the token in your shell history and in Claude Code's
settings. To avoid that, put it in an environment variable and add this to a
project's `.mcp.json`:

```json
{"mcpServers": {"yap": {"type": "http", "url": "http://127.0.0.1:8501/mcp",
  "headers": {"Authorization": "Bearer ${YAP_MCP_TOKEN}"}}}}
```

Every call is written to `mcp.log` in the log folder (`~/.config/yap/logs`
unless `[sync] log_dir` says otherwise): time, caller's address, tool,
arguments, outcome and duration, and refused requests with the reason (60 an
hour at most, the rest counted). Tokens and results are never written.

## Getting your data in

| How | When to use it | What you write |
| --- | --- | --- |
| API sync | the provider has an API | built in for IBKR and Coinmate; otherwise a `sync.py` |
| Upload a statement | you can export CSV or Excel | a `mapping.toml`, which `setup add` writes from an example file |
| Scripted download | the site is stable to script | a Playwright `browser.py` |
| AI browser download | the site changes or needs your own browser | a `browser.md` in plain words, run by Claude Code with Claude in Chrome |
| Manual entry | anything else | nothing: use the forms in the app |

Add your own provider:

```bash
python -m yap.core.cli setup add my_lender --kind file --sample ~/export.csv
python -m yap.core.cli setup add my_broker --kind browser
python -m yap.core.cli setup list
```

Share or move your connectors as a git repository (private, if you like):

```bash
python -m yap.core.cli setup add-repo git@github.com:you/my-connectors.git
```

A connector is code that runs with your logins. Only add repositories you trust;
updates show their diff and wait for your yes. Details:
[docs/connectors.md](docs/connectors.md).

## The browser can be on another machine

Downloads need a browser with your logins, which a home server does not have.
Run the agent on the machine that does:

```bash
# on the machine with the browser
YAP_AGENT_TOKEN=... python -m yap.core.cli agent --host <its VPN address>
# on the server
YAP_AGENT=http://<that address>:8765 YAP_AGENT_TOKEN=... python -m streamlit run yap/app.py
# or through any command that runs a shell line there, without the server holding the token
YAP_AGENT="exec:ssh laptop" python -m streamlit run yap/app.py
```

The link is plain HTTP, so use it only over an encrypted network or ssh. With
`exec:`, start the agent on `127.0.0.1` and put its token in
`~/.config/yap/agent.token` there.

| Variable | Meaning |
| --- | --- |
| `YAP_CONFIG` | config file, default `~/.config/yap/config.toml` |
| `YAP_DB` | database file, overrides the config |
| `YAP_CONNECTORS` | extra connector folders |
| `YAP_BROWSER` | `chrome` (default) or `brave`, for the AI downloads |
| `YAP_BROWSER_CDP` | scripted downloads attach to this DevTools endpoint |
| `YAP_AGENT`, `YAP_AGENT_TOKEN` | the browser agent, above |

AI downloads have been used on macOS; other desktops are untested. Claude is given browser
tools only, never a password, and the import happens only after you confirm it.

## Everyday commands

```bash
python -m yap.core.cli sync            # brokers, FX rates, prices
python -m yap.core.cli status
python -m yap.core.cli import my_lender ~/export.csv
python -m yap.core.cli config check    # never prints a credential
```

`deploy/` holds systemd units and a macOS LaunchAgent.

## Layout

```
yap/core/     data, parsers, sync, metrics; no Streamlit
yap/ui/       the Streamlit app
yap/mcp_server/  the MCP endpoint
connectors/   the built-in providers
tests/        pytest; stand-in connectors, no network
```

## Licence

MIT, see [LICENSE](LICENSE). Not financial or tax advice. You are responsible for
checking that automating a site is allowed by its terms.
