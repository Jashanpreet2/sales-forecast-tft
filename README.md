# Sales Forecasting Model Comparison System

A time series forecasting system for comparing different models on customer sales data. Currently implements Temporal Fusion Transformer (TFT) with an extensible architecture for adding additional models.

## Overview

This system:
- Trains forecasting models on 26 months of historical sales data
- Predicts 6 months of future sales
- Provides a web dashboard to compare model predictions against actual values
- Supports customer-level predictions with categorical features (Bullseye Market)

## Project Structure

```
/root/tft/
├── data_loader.py          # Data loading and preprocessing
├── train.py                # Model training script
├── api_server.py           # Flask REST API server
├── requirements.txt        # Python dependencies
├── models/
│   ├── __init__.py
│   ├── base_model.py       # Abstract base class for forecasters
│   └── tft_model.py        # TFT implementation
├── static/
│   └── index.html          # Web dashboard
├── saved_models/           # Trained model checkpoints
└── Sales.xlsx              # Source data
```

## Setup

### 1. Create Virtual Environment

```bash
cd /root/tft
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install pandas openpyxl pytorch-forecasting pytorch-lightning torch flask flask-cors scikit-learn matplotlib
```

## Usage

### Training a Model

```bash
source venv/bin/activate
python train.py --epochs 30
```

Options:
- `--epochs`: Maximum training epochs (default: 50)
- `--lr`: Learning rate (default: 0.03)
- `--hidden-size`: Hidden layer size (default: 16)
- `--batch-size`: Batch size (default: 32)
- `--model-dir`: Directory to save models (default: saved_models)

### Running the API Server

```bash
source venv/bin/activate
python api_server.py --port 5000
```

Then open http://localhost:5000 in your browser.

Options:
- `--host`: Host to bind to (default: 0.0.0.0)
- `--port`: Port to bind to (default: 5000)
- `--debug`: Enable debug mode

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /api/health` | Health check, returns available models |
| `GET /api/models` | List all available models with metadata |
| `GET /api/customers` | List all customers |
| `GET /api/data-info` | Dataset information |
| `GET /api/predict/<model>/<customer_id>` | Get predictions for a customer |
| `GET /api/compare/<customer_id>` | Compare all models for a customer |
| `GET /api/customer/<customer_id>/history` | Get customer's full history |

### Example API Response

```json
{
  "customer_id": 1,
  "historical": {
    "dates": ["2023-04", "2023-05", ...],
    "values": [195.0, 198.0, ...]
  },
  "actuals": {
    "dates": ["2025-06", "2025-07", ...],
    "values": [130.0, 128.0, ...]
  },
  "predictions": {
    "dates": ["2025-06", "2025-07", ...],
    "values": [182.1, 185.5, ...],
    "lower_bound": [178.2, 181.2, ...],
    "upper_bound": [183.7, 188.2, ...]
  },
  "metrics": {
    "mae": 43.93,
    "mape": 32.41
  }
}
```

## Data Format

The system expects an Excel file (`Sales.xlsx`) with:
- **Customer ID**: Unique identifier
- **Customer Name**: Customer name
- **Bullseye Market**: Categorical feature (Bullseye, Non Bullseye, Unassigned)
- **Date columns**: Monthly sales values (columns named as dates)

## Adding New Models

1. Create a new file in `models/` (e.g., `lstm_model.py`)
2. Inherit from `BaseForecaster` in `base_model.py`
3. Implement required methods:
   - `train(train_data, val_data, **kwargs) -> Dict`
   - `predict(data, prediction_length) -> Tuple[np.ndarray, Optional[np.ndarray]]`
   - `predict_customer(customer_id, data, prediction_length) -> Dict`
   - `save(path) -> str`
   - `load(path, data) -> bool`
4. Register the model in `api_server.py`:

```python
def initialize():
    # ... existing code ...

    # Add your new model
    lstm_model = LSTMForecaster()
    if lstm_model.load(data=train_data):
        models['lstm'] = lstm_model
```

The frontend will automatically display the new model button when available.

## Model Details

### Temporal Fusion Transformer (TFT)

- Uses pytorch-forecasting library
- Handles both static (Bullseye Market) and time-varying features
- Provides quantile predictions for uncertainty estimation
- Encoder length: 12 months
- Prediction horizon: 6 months

## Web Dashboard Features

- Customer selection dropdown
- Model selection buttons
- Interactive chart showing:
  - Historical data (gray line)
  - Actual values (green line)
  - Model predictions (blue dashed line)
  - Confidence intervals (shaded area)
- Error metrics display (MAE, MAPE)
- Detailed prediction table with bounds

## Requirements

- Python 3.10+
- CUDA-compatible GPU (optional, for faster training)
- ~2GB disk space for dependencies
