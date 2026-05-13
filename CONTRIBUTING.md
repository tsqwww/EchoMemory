# Contributing

Thanks for improving EchoMemory.

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Checks

```powershell
.\.venv\Scripts\python.exe -m py_compile main.py core.py
```

## Guidelines

- Keep private data out of commits.
- Prefer small, focused changes.
- Preserve the local-first default.
- Update `README.md` when changing setup, APIs, or user-facing behavior.
