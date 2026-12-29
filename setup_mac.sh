#!/bin/bash
# ClearWay AI - macOS Setup Script
# For MacBook M1/M2/M3/M4 with Apple Silicon

echo "=============================================="
echo "ClearWay AI - macOS Setup"
echo "=============================================="

# Check if Homebrew is installed
if ! command -v brew &> /dev/null; then
    echo "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi

# Install Python 3.13 if not present
if ! command -v python3.13 &> /dev/null; then
    echo "Installing Python 3.13..."
    brew install python@3.13
fi

# Create virtual environment
echo "Creating virtual environment..."
python3.13 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install ultralytics
pip install opencv-python
pip install torch torchvision
pip install easyocr
pip install pyttsx3
pip install PyYAML
pip install loguru

# Verify MPS (Metal GPU) is available
echo ""
echo "=============================================="
echo "Checking Metal (MPS) GPU Support..."
echo "=============================================="
python -c "import torch; print(f'MPS Available: {torch.backends.mps.is_available()}')"

# Test speech
echo ""
echo "Testing Text-to-Speech..."
say "ClearWay AI setup complete"

echo ""
echo "=============================================="
echo "Setup Complete!"
echo "=============================================="
echo ""
echo "To run the application:"
echo "  1. Activate environment: source venv/bin/activate"
echo "  2. Run detection: python main.py --fast"
echo ""
echo "To train a model (uses M4 GPU):"
echo "  python train.py --data data/traffic_signs/dataset.yaml --epochs 50"
echo ""
