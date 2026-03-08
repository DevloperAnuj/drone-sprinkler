#!/bin/bash

# Autonomous Drone Sprinkler - System Simulation Launcher
# Run with: ./run_simulation.sh

cd "$(dirname "$0")"

echo "🚁 Starting Drone Sprinkler Simulation..."
echo ""

# Check if virtual environment exists
if [ ! -d "test_env" ]; then
    echo "❌ Virtual environment not found!"
    echo "Creating virtual environment..."
    python3 -m venv test_env
    source test_env/bin/activate
    echo "Installing dependencies..."
    pip install -q numpy opencv-python requests scipy
else
    source test_env/bin/activate
fi

# Check if simulation.py exists
if [ ! -f "simulation.py" ]; then
    echo "❌ simulation.py not found!"
    exit 1
fi

# Run the simulation
echo "✅ Launching simulation (press 'q' to quit)..."
echo ""
python3 simulation.py

deactivate
