# yap/ui

The Streamlit app. It imports `yap.core` only.

| Part | What it does |
| --- | --- |
| `shell.py`, `app.py` | pages and navigation |
| `classes.py` | one page per asset class |
| `api.py`, `api_core.py` | the cached reading layer over `core.read_api` |
| `downloads.py`, `sync_status.py` | sidebar buttons and status |
| `import_page.py`, `forms.py` | upload and manual entry |
| `components/`, `panels/` | cards, charts, tables |
