# yap/core

No Streamlit here, so scheduled jobs can use it.

| Part | What it does |
| --- | --- |
| `connectors/` | finds connector folders and loads their files |
| `imports.py`, `mapping.py` | statement files into ledger records |
| `downloads/` | browser downloads: AI or scripted driver, remote agent |
| `sync/` | broker, FX and price jobs |
| `sources/` | price and FX adapters, HTTP with limits and retries |
| `metrics/`, `read_api.py` | positions, series, returns, income |
| `db/`, `repositories/` | SQLite schema, migrations, queries |
| `cli.py`, `commands/` | `python -m yap.core.cli` |
| `setup.py` | config file, own connectors, connector repositories |
