#!/usr/bin/env python3
"""
Training script for forecasting models.
Trains models and saves them for inference.
"""

import argparse
import os
import sys
from data_loader import SalesDataLoader
from models.tft_model import TFTForecaster


def train_tft(
    data_path: str = 'Sales.xlsx',
    model_dir: str = 'saved_models',
    max_epochs: int = 50,
    learning_rate: float = 0.03,
    hidden_size: int = 16,
    batch_size: int = 32
):
    """Train the TFT model."""
    print("=" * 60)
    print("Training Temporal Fusion Transformer (TFT) Model")
    print("=" * 60)

    # Load data
    print("\n1. Loading data...")
    loader = SalesDataLoader(data_path)
    loader.transform_to_long_format()

    data_info = loader.get_data_info()
    print(f"   - Customers: {data_info['num_customers']}")
    print(f"   - Months: {data_info['num_months']}")
    print(f"   - Date range: {data_info['date_range']['start']} to {data_info['date_range']['end']}")
    print(f"   - Training months: {data_info['train_months']}")
    print(f"   - Prediction horizon: {data_info['prediction_horizon']}")

    # Get train/val/test split
    print("\n2. Splitting data...")
    train_data, val_data, test_data = loader.get_train_val_test_split()
    print(f"   - Train: {len(train_data)} records")
    print(f"   - Validation: {len(val_data)} records")
    print(f"   - Test: {len(test_data)} records")

    # Train model
    print("\n3. Training model...")
    print(f"   - Max epochs: {max_epochs}")
    print(f"   - Learning rate: {learning_rate}")
    print(f"   - Hidden size: {hidden_size}")
    print(f"   - Batch size: {batch_size}")

    model = TFTForecaster(model_dir=model_dir)
    metrics = model.train(
        train_data,
        val_data,
        max_epochs=max_epochs,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        batch_size=batch_size
    )

    print(f"\n4. Training complete!")
    print(f"   - Validation loss: {metrics['val_loss']:.4f}")
    print(f"   - Epochs trained: {metrics['epochs_trained']}")

    # Save model
    print("\n5. Saving model...")
    save_path = model.save()
    print(f"   - Model saved to: {save_path}")

    # Test predictions
    print("\n6. Testing predictions...")
    full_data = loader.long_data

    for customer in loader.get_customer_list():
        result = model.get_actuals_and_predictions(
            customer['customer_id'],
            full_data,
            train_end_idx=26
        )

        print(f"\n   Customer {customer['customer_id']} ({customer['customer_name']}):")
        print(f"   Category: {customer['bullseye_market']}")
        print(f"   Actual values:     {[f'{v:.1f}' for v in result['actuals']['values']]}")
        print(f"   Predicted values:  {[f'{v:.1f}' for v in result['predictions']['values']]}")

        # Calculate error metrics
        actuals = result['actuals']['values']
        preds = result['predictions']['values']
        mae = sum(abs(a - p) for a, p in zip(actuals, preds)) / len(actuals)
        mape = sum(abs(a - p) / a * 100 for a, p in zip(actuals, preds) if a != 0) / len(actuals)
        print(f"   MAE: {mae:.2f}, MAPE: {mape:.2f}%")

    print("\n" + "=" * 60)
    print("Training complete! Model is ready for inference.")
    print("=" * 60)

    return model


def main():
    parser = argparse.ArgumentParser(description='Train forecasting models')
    parser.add_argument('--model', type=str, default='tft', choices=['tft'],
                        help='Model to train (default: tft)')
    parser.add_argument('--data', type=str, default='Sales.xlsx',
                        help='Path to data file')
    parser.add_argument('--model-dir', type=str, default='saved_models',
                        help='Directory to save models')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Maximum training epochs')
    parser.add_argument('--lr', type=float, default=0.03,
                        help='Learning rate')
    parser.add_argument('--hidden-size', type=int, default=16,
                        help='Hidden layer size')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')

    args = parser.parse_args()

    if args.model == 'tft':
        train_tft(
            data_path=args.data,
            model_dir=args.model_dir,
            max_epochs=args.epochs,
            learning_rate=args.lr,
            hidden_size=args.hidden_size,
            batch_size=args.batch_size
        )
    else:
        print(f"Unknown model: {args.model}")
        sys.exit(1)


if __name__ == "__main__":
    main()
