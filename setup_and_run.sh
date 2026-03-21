#!/bin/bash
# ============================================================
# SEMICONDUCTOR SIMULATION — UBUNTU SETUP SCRIPT
# Run this script ONCE to set up the full project
# Usage: bash setup_and_run.sh
# ============================================================

set -e  # Exit on error

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║  SEMICONDUCTOR FABRICATION SIMULATION — SETUP        ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# ── Step 1: System packages ────────────────────────────────
echo "[1/6] Updating system and installing system dependencies..."
sudo apt update -q
sudo apt install -y python3 python3-pip python3-venv python3-dev \
                    build-essential libfreetype6-dev pkg-config -q
echo "      ✓ System packages ready"

# ── Step 2: Virtual environment ────────────────────────────
VENV_DIR="$HOME/semiconductor_sim/semisim_env"
PROJECT_DIR="$HOME/semiconductor_sim"

echo "[2/6] Creating virtual environment at $VENV_DIR..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
echo "      ✓ Virtual environment created and activated"

# ── Step 3: Install Python packages ────────────────────────
echo "[3/6] Installing Python packages..."
pip install --upgrade pip -q
pip install -r "$PROJECT_DIR/requirements.txt" -q
echo "      ✓ All Python packages installed"

# ── Step 4: Enable Jupyter widgets ────────────────────────
echo "[4/6] Enabling Jupyter widgets..."
pip install ipywidgets jupyterlab-widgets -q
echo "      ✓ Jupyter widgets enabled"

# ── Step 5: Create output directories ─────────────────────
echo "[5/6] Creating output directories..."
mkdir -p "$PROJECT_DIR/plots" "$PROJECT_DIR/results"
echo "      ✓ Directories: plots/, results/"

# ── Step 6: Run the simulation ─────────────────────────────
echo "[6/6] Running full simulation..."
cd "$PROJECT_DIR"
python main_simulation.py

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║  SETUP COMPLETE!                                      ║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║  To run again:                                        ║"
echo "║    source semisim_env/bin/activate                    ║"
echo "║    python main_simulation.py                          ║"
echo "║                                                       ║"
echo "║  To open Jupyter notebook:                            ║"
echo "║    source semisim_env/bin/activate                    ║"
echo "║    jupyter notebook notebooks/                        ║"
echo "╚══════════════════════════════════════════════════════╝"
