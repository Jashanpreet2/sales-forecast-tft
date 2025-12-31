#!/usr/bin/env python3
"""
Flask API server for model inference.
Provides REST endpoints for predictions from different models.
"""

import os
from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
from typing import Dict, Optional
import warnings
warnings.filterwarnings('ignore')

from data_loader import SalesDataLoader
from models.tft_model import TFTForecaster

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)  # Enable CORS for frontend access


@app.route('/')
def serve_index():
    """Serve the main dashboard page."""
    return send_from_directory(app.static_folder, 'index.html')

# Global model registry
models: Dict[str, object] = {}
data_loader: Optional[SalesDataLoader] = None


def initialize():
    """Initialize data loader and load available models."""
    global data_loader, models

    print("Initializing API server...")

    # Load data
    data_loader = SalesDataLoader('Sales.xlsx')
    data_loader.transform_to_long_format()
    print(f"Loaded data: {data_loader.get_data_info()}")

    # Get training data for model loading
    train_data, _, _ = data_loader.get_train_val_test_split()

    # Load TFT model if available
    tft_model = TFTForecaster()
    if tft_model.load(data=train_data):
        models['tft'] = tft_model
        print("TFT model loaded successfully")
    else:
        print("TFT model not found - please train first using train.py")

    # Add other models here as they are implemented
    # e.g., models['lstm'] = LSTMForecaster().load()

    print(f"Available models: {list(models.keys())}")


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'available_models': list(models.keys())
    })


@app.route('/api/models', methods=['GET'])
def get_models():
    """Get list of available models."""
    model_info = {}
    for name, model in models.items():
        model_info[name] = model.get_info()
    return jsonify({
        'models': model_info,
        'available': list(models.keys())
    })


@app.route('/api/customers', methods=['GET'])
def get_customers():
    """Get list of customers."""
    if data_loader is None:
        return jsonify({'error': 'Data not loaded'}), 500

    customers = data_loader.get_customer_list()
    return jsonify({'customers': customers})


@app.route('/api/data-info', methods=['GET'])
def get_data_info():
    """Get information about the dataset."""
    if data_loader is None:
        return jsonify({'error': 'Data not loaded'}), 500

    return jsonify(data_loader.get_data_info())


@app.route('/api/predict/<model_name>/<int:customer_id>', methods=['GET'])
def predict(model_name: str, customer_id: int):
    """
    Get predictions for a specific customer using a specific model.

    Returns both historical data, actual future values, and predictions.
    """
    if model_name not in models:
        return jsonify({
            'error': f'Model {model_name} not found',
            'available_models': list(models.keys())
        }), 404

    if data_loader is None:
        return jsonify({'error': 'Data not loaded'}), 500

    try:
        model = models[model_name]
        result = model.get_actuals_and_predictions(
            customer_id,
            data_loader.long_data,
            train_end_idx=26
        )

        # Calculate error metrics
        actuals = result['actuals']['values']
        preds = result['predictions']['values']

        if len(actuals) > 0 and len(preds) > 0:
            mae = sum(abs(a - p) for a, p in zip(actuals, preds)) / len(actuals)
            mape = sum(abs(a - p) / a * 100 for a, p in zip(actuals, preds) if a != 0) / len(actuals)
        else:
            mae = 0
            mape = 0

        result['metrics'] = {
            'mae': round(mae, 2),
            'mape': round(mape, 2)
        }
        result['model_name'] = model_name

        return jsonify(result)

    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/api/compare/<int:customer_id>', methods=['GET'])
def compare_models(customer_id: int):
    """
    Compare predictions from all available models for a customer.
    """
    if data_loader is None:
        return jsonify({'error': 'Data not loaded'}), 500

    if len(models) == 0:
        return jsonify({'error': 'No models available'}), 500

    results = {}

    for model_name, model in models.items():
        try:
            result = model.get_actuals_and_predictions(
                customer_id,
                data_loader.long_data,
                train_end_idx=26
            )

            # Calculate error metrics
            actuals = result['actuals']['values']
            preds = result['predictions']['values']

            if len(actuals) > 0 and len(preds) > 0:
                mae = sum(abs(a - p) for a, p in zip(actuals, preds)) / len(actuals)
                mape = sum(abs(a - p) / a * 100 for a, p in zip(actuals, preds) if a != 0) / len(actuals)
            else:
                mae = 0
                mape = 0

            result['metrics'] = {
                'mae': round(mae, 2),
                'mape': round(mape, 2)
            }

            results[model_name] = result

        except Exception as e:
            results[model_name] = {'error': str(e)}

    return jsonify({
        'customer_id': customer_id,
        'models': results
    })


@app.route('/api/customer/<int:customer_id>/history', methods=['GET'])
def get_customer_history(customer_id: int):
    """Get full historical data for a customer."""
    if data_loader is None:
        return jsonify({'error': 'Data not loaded'}), 500

    customer_data = data_loader.get_customer_data(customer_id)

    if len(customer_data) == 0:
        return jsonify({'error': f'Customer {customer_id} not found'}), 404

    # Get customer info
    customer_info = customer_data.iloc[0]

    # Sort by date and prepare response
    customer_data = customer_data.sort_values('time_idx')

    return jsonify({
        'customer_id': customer_id,
        'customer_name': customer_info['Customer Name'],
        'bullseye_market': customer_info['Bullseye Market'],
        'data': {
            'dates': customer_data['date'].dt.strftime('%Y-%m').tolist(),
            'values': customer_data['sales'].tolist(),
            'time_idx': customer_data['time_idx'].tolist()
        }
    })


def run_server(host: str = '0.0.0.0', port: int = 5000, debug: bool = False):
    """Run the Flask server."""
    initialize()
    print(f"\nStarting API server on http://{host}:{port}")
    print("Available endpoints:")
    print("  GET /api/health - Health check")
    print("  GET /api/models - List available models")
    print("  GET /api/customers - List customers")
    print("  GET /api/data-info - Dataset information")
    print("  GET /api/predict/<model>/<customer_id> - Get predictions")
    print("  GET /api/compare/<customer_id> - Compare all models")
    print("  GET /api/customer/<customer_id>/history - Get customer history")
    print(f"\nOpen http://{host if host != '0.0.0.0' else 'localhost'}:{port} in your browser")
    print()
    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run the inference API server')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')

    args = parser.parse_args()
    run_server(host=args.host, port=args.port, debug=args.debug)
