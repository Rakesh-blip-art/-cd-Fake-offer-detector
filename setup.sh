#!/bin/bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
echo "Setup complete! To activate your environment later, run:"
echo "    source venv/bin/activate"