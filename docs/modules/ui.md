# yap/ui

The Streamlit app. It imports `yap.core` only.

| Part | What it does |
| --- | --- |
| `shell.py`, `main.py` | pages and navigation |
| `app.py`, `guard.py` | entry point; checks on Streamlit's own endpoints |
| the `login` module | asks for the password or token, once one is set |
| `classes.py` | one page per asset class |
| `api.py`, `api_core.py` | the cached reading layer over `core.read_api` |
| `downloads.py`, `sync_status.py` | sidebar buttons and status |
| `import_page.py`, `forms.py` | upload and manual entry |
| `components/`, `panels/` | cards, charts, tables |
