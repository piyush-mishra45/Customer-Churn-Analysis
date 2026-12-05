@echo off
REM ============================================================
REM  Customer Churn Analysis - one-click runner (Windows 10/11)
REM  Double-click, or run from Command Prompt in the project folder.
REM ============================================================
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3.10+ from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    pause
    exit /b 1
)

if not exist "data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv" (
    echo [ERROR] Dataset not found: data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv
    echo         Download it from https://www.kaggle.com/datasets/blastchar/telco-customer-churn and place it there.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\activate.bat" (
    echo [1/4] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 ( echo [ERROR] Could not create the virtual environment. & pause & exit /b 1 )
)
call ".venv\Scripts\activate.bat"

echo [2/4] Installing dependencies (first run takes a few minutes)...
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt
if errorlevel 1 ( echo [ERROR] Dependency installation failed. & pause & exit /b 1 )

echo [3/4] Running the full pipeline (clean, EDA, SQL, train, evaluate, Power BI export, report)...
python main.py
if errorlevel 1 (
    echo [ERROR] The pipeline failed. See logs\churn_project.log for details.
    pause
    exit /b 1
)

echo [4/4] Running unit tests...
python -m unittest discover -s tests

echo.
echo Done. Report: reports\Customer_Churn_Analysis_Report.pdf
set /p LAUNCH="Launch the Streamlit dashboard now? (y/n): "
if /i "%LAUNCH%"=="y" streamlit run dashboard\app.py
endlocal
