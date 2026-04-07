@echo off
setlocal EnableDelayedExpansion
set "PROJECT_ROOT=%~dp0"

if not exist "%PROJECT_ROOT%.venv\Scripts\python.exe" (
    echo Creating local virtual environment at %PROJECT_ROOT%.venv ...
    python -m venv "%PROJECT_ROOT%.venv" || goto :EOF
)

call "%PROJECT_ROOT%.venv\Scripts\activate.bat"
set "PYTHONPATH=%PROJECT_ROOT%src;%PYTHONPATH%"

set "REQ_FILE=%PROJECT_ROOT%requirements.txt"
set "REQ_HASH_FILE=%PROJECT_ROOT%.venv\.requirements.sha256"
if exist "%REQ_FILE%" (
    for /f %%H in ('python -c "import hashlib, pathlib;print(hashlib.sha256(pathlib.Path(r'%REQ_FILE%').read_bytes()).hexdigest())"') do set "CUR_REQ_HASH=%%H"
    set "STORED_REQ_HASH="
    if exist "%REQ_HASH_FILE%" (
        set /p "STORED_REQ_HASH=" < "%REQ_HASH_FILE%"
    )
    if defined RUN_WUMPUS_FORCE_PIP goto :do_pip
    if not defined CUR_REQ_HASH goto :do_pip
    if not defined STORED_REQ_HASH goto :do_pip
    if /I not "%CUR_REQ_HASH%"=="%STORED_REQ_HASH%" goto :do_pip
    echo Dependencies already satisfied (hash match). Skipping pip install.
    goto :pip_done
:do_pip
    set "PIP_FLAGS=--disable-pip-version-check"
    if not defined RUN_WUMPUS_PIP_VERBOSE (
        set "PIP_FLAGS=%PIP_FLAGS% --quiet"
        echo Installing dependencies from requirements.txt (quiet mode; set RUN_WUMPUS_PIP_VERBOSE=1 for full logs) ...
    ) else (
        echo Installing dependencies from requirements.txt ...
    )
    python -m pip install %PIP_FLAGS% -r "%REQ_FILE%"
    if defined CUR_REQ_HASH (
        > "%REQ_HASH_FILE%" echo %CUR_REQ_HASH%
    )
:pip_done
)

set NEED_AGENT=1
for %%A in (%*) do (
    set "ARG=%%~A"
    if /I "!ARG!"=="--agent" set NEED_AGENT=0
    if /I "!ARG:~0,8!"=="--agent" set NEED_AGENT=0
)

if "!NEED_AGENT!"=="1" (
    python -m wumpus.runner %* --agent prob
) else (
    python -m wumpus.runner %*
)
endlocal
