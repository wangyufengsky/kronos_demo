
# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python project focused on financial data analysis, stock prediction, and visualization, primarily using the `akshare` library for Chinese stock market data and a custom Kronos machine learning model for stock price prediction.

## Project Structure

- `getData.py` - Simple script for fetching stock market data using akshare
- `export_stock_data.py` - Enhanced data export with CSV formatting
- `plot_stock_data.py` - Data visualization with price and volume charts
- `kronos_stock_predictor.py` - Main prediction script using Kronos model
- `model/` - Custom Kronos machine learning model implementation
- `data/` - Directory containing stock data CSV files
- `charts/` - Generated visualization charts
- `predictions_raw/` - Raw prediction output data
- `.venv/` - Python virtual environment with project dependencies
- `.idea/` - PyCharm IDE configuration

## Key Dependencies

The project uses the following main packages:
- `akshare` (1.17.62) - Chinese financial data API library
- `pandas` (2.2.2) - Data manipulation and analysis
- `numpy` (2.3.3) - Numerical computing
- `torch` (2.8.0) - PyTorch for machine learning
- `matplotlib` (3.9.3) - Data visualization
- `huggingface_hub` (0.33.1) - Model management

## Development Environment

- **Virtual Environment**: Located in `.venv/` - activate with `source .venv/bin/activate`
- **IDE**: PyCharm with project configuration in `.idea/`
- **Python**: Version 3.11 (based on virtual environment structure)

## Data Sources

- **Stock Data**: Uses akshare's `stock_zh_a_hist_min_em` function for Chinese A-share market minute-level data
- **Data Format**: CSV files contain OHLCV (Open, High, Low, Close, Volume) data with timestamps

## Common Tasks

### Running Stock Data Collection
```bash
python export_stock_data.py
```

### Running Stock Predictions
```bash
python kronos_stock_predictor.py
```

### Generating Visualizations
```bash
python plot_stock_data.py
```

### Activating Virtual Environment
```bash
source .venv/bin/activate
```

### Installing Dependencies
Dependencies are managed through requirements.txt:
```bash
pip install -r requirements.txt
```

## Model Architecture

- **Kronos Model**: Custom transformer-based model for time series prediction
- **Tokenizer**: Uses Binary Spherical Quantization (BSQuantizer) for data compression
- **Prediction**: Supports multi-step forecasting with configurable sampling parameters

## Data Processing Pipeline

1. **Data Collection**: Fetch stock data via akshare API
2. **Format Conversion**: Convert to standardized CSV format with OHLCV columns
3. **Model Prediction**: Use Kronos model for price forecasting
4. **Visualization**: Generate price/volume charts and prediction plots

## Notes

- The project focuses on Chinese A-share market data (e.g., stock "603129")
- Data files use 5-minute interval data for high-frequency analysis
- Model predictions include confidence intervals and multiple sampling paths
- Visualization outputs are saved to `charts/` directory
- Raw prediction data is saved to `predictions_raw/` directory