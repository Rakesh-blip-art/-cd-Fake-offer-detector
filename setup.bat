@echo off
REM Create virtual environment
python -m venv venv

REM Activate virtual environment
call venv\Scripts\activate

REM Upgrade pip, setuptools, wheel
python -m pip install --upgrade pip setuptools wheel

REM Install Python dependencies
pip install -r requirements.txt

echo Setup complete! To activate your environment later, run:
echo     venv\Scripts\activate
pause