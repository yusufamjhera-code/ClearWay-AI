#!/bin/bash

# Navigate to the directory where this script is located
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

echo "==================================================="
echo "              Starting ClearWay AI                 "
echo "==================================================="
echo ""

# Check if the virtual environment exists
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
else
    echo "[WARNING] Virtual environment 'venv' not found."
    echo "Attempting to run using global Python..."
fi

echo "Launching application..."
echo ""

# Run the main application
python main.py

echo ""
echo "==================================================="
echo "Process finished."
