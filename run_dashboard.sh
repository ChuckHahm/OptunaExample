#!/bin/bash
# Script to run Optuna Dashboard

# Default storage location
STORAGE="${1:-sqlite:///optuna_study.db}"

echo "Starting Optuna Dashboard..."
echo "Storage: $STORAGE"
echo ""
echo "Dashboard will be available at: http://localhost:8080"
echo "Press Ctrl+C to stop the dashboard"
echo ""

optuna-dashboard "$STORAGE"

