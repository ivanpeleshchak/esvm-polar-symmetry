@echo off
REM Full reproduction on Windows (run from the repository root)
cd /d "%~dp0\.."
python scripts\run_all.py --jobs 2 || exit /b 1
python scripts\make_tables.py || exit /b 1
python scripts\make_figures.py || exit /b 1
python scripts\sanity_checks.py
