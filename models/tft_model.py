"""
Temporal Fusion Transformer (TFT) model implementation.
Uses pytorch-forecasting library for the TFT model.
"""

import os
import warnings
from typing import Dict, Optional, Tuple, List
import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import TorchNormalizer, EncoderNormalizer, NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss

# Add safe globals for torch.load
torch.serialization.add_safe_globals([GroupNormalizer, TorchNormalizer, EncoderNormalizer, NaNLabelEncoder])

from .base_model import BaseForecaster

warnings.filterwarnings('ignore')


class TFTForecaster(BaseForecaster):
    """Temporal Fusion Transformer forecaster using pytorch-forecasting."""

    def __init__(self, model_dir: str = 'saved_models'):
        super().__init__(model_name='tft', model_dir=model_dir)
        self.training_dataset: Optional[TimeSeriesDataSet] = None
        self.trainer: Optional[pl.Trainer] = None
        self.max_encoder_length = 12  # Reduced for smaller datasets
        self.max_prediction_length = 6

    def _create_dataset(
        self,
        data: pd.DataFrame,
        training: bool = True,
        reference_dataset: Optional[TimeSeriesDataSet] = None
    ) -> TimeSeriesDataSet:
        """Create a TimeSeriesDataSet from the data."""

        if reference_dataset is not None:
            # Create dataset based on existing training dataset
            return TimeSeriesDataSet.from_dataset(
                reference_dataset,
                data,
                predict=not training,
                stop_randomization=True
            )

        # Create new training dataset
        dataset = TimeSeriesDataSet(
            data,
            time_idx="time_idx",
            target="sales",
            group_ids=["customer_id"],
            min_encoder_length=6,  # Minimum history required
            max_encoder_length=self.max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=self.max_prediction_length,
            static_categoricals=["Bullseye Market"],
            time_varying_known_reals=["time_idx", "month"],
            time_varying_unknown_reals=["sales"],
            target_normalizer=GroupNormalizer(
                groups=["customer_id"],
                transformation="softplus"
            ),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True,
        )

        return dataset

    def train(
        self,
        train_data: pd.DataFrame,
        val_data: pd.DataFrame,
        max_epochs: int = 50,
        learning_rate: float = 0.03,
        hidden_size: int = 16,
        attention_head_size: int = 2,
        dropout: float = 0.1,
        batch_size: int = 32,
        **kwargs
    ) -> Dict:
        """
        Train the TFT model.

        Args:
            train_data: Training data in long format
            val_data: Validation data in long format
            max_epochs: Maximum number of training epochs
            learning_rate: Learning rate
            hidden_size: Hidden layer size
            attention_head_size: Number of attention heads
            dropout: Dropout rate
            batch_size: Training batch size

        Returns:
            Dictionary containing training metrics
        """
        # Store training config
        self.training_config = {
            'max_epochs': max_epochs,
            'learning_rate': learning_rate,
            'hidden_size': hidden_size,
            'attention_head_size': attention_head_size,
            'dropout': dropout,
            'batch_size': batch_size,
            'max_encoder_length': self.max_encoder_length,
            'max_prediction_length': self.max_prediction_length
        }

        # Create datasets
        self.training_dataset = self._create_dataset(train_data, training=True)
        validation_dataset = self._create_dataset(
            val_data,
            training=False,
            reference_dataset=self.training_dataset
        )

        # Create dataloaders
        train_dataloader = self.training_dataset.to_dataloader(
            train=True,
            batch_size=batch_size,
            num_workers=0
        )
        val_dataloader = validation_dataset.to_dataloader(
            train=False,
            batch_size=batch_size,
            num_workers=0
        )

        # Create model
        self.model = TemporalFusionTransformer.from_dataset(
            self.training_dataset,
            learning_rate=learning_rate,
            hidden_size=hidden_size,
            attention_head_size=attention_head_size,
            dropout=dropout,
            hidden_continuous_size=8,
            output_size=7,  # 7 quantiles for prediction intervals
            loss=QuantileLoss(),
            log_interval=10,
            reduce_on_plateau_patience=4,
        )

        print(f"Number of parameters in TFT model: {self.model.size() / 1e3:.1f}k")

        # Setup callbacks
        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            min_delta=1e-4,
            patience=10,
            verbose=False,
            mode="min"
        )

        checkpoint_callback = ModelCheckpoint(
            dirpath=self.model_dir,
            filename=f'{self.model_name}_checkpoint',
            monitor="val_loss",
            mode="min",
            save_top_k=1
        )

        # Create trainer
        self.trainer = pl.Trainer(
            max_epochs=max_epochs,
            accelerator="auto",
            enable_model_summary=True,
            gradient_clip_val=0.1,
            callbacks=[early_stop_callback, checkpoint_callback],
            enable_progress_bar=True,
            log_every_n_steps=10,
        )

        # Train
        self.trainer.fit(
            self.model,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )

        # Load best model (the current model in memory is already trained)
        # Skip loading from checkpoint as it causes serialization issues
        # The model in self.model is already the trained model
        best_model_path = checkpoint_callback.best_model_path
        # Note: We keep the model as-is since loading causes weights_only issues

        self.is_trained = True

        # Calculate metrics
        val_loss = float(self.trainer.callback_metrics.get('val_loss', 0))
        self.metrics = {
            'val_loss': val_loss,
            'epochs_trained': self.trainer.current_epoch + 1
        }

        return self.metrics

    def predict(
        self,
        data: pd.DataFrame,
        prediction_length: int = 6
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Generate predictions for all customers in the data."""
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")

        # Create prediction dataset
        prediction_dataset = self._create_dataset(
            data,
            training=False,
            reference_dataset=self.training_dataset
        )

        prediction_dataloader = prediction_dataset.to_dataloader(
            train=False,
            batch_size=32,
            num_workers=0
        )

        # Get predictions
        predictions = self.model.predict(prediction_dataloader)

        return predictions.cpu().numpy(), None

    def predict_customer(
        self,
        customer_id: int,
        data: pd.DataFrame,
        prediction_length: int = 6
    ) -> Dict:
        """Generate predictions for a specific customer."""
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")

        # Filter data for the customer
        customer_data = data[data['Customer ID'] == customer_id].copy()

        if len(customer_data) == 0:
            raise ValueError(f"No data found for customer {customer_id}")

        # Get the last time_idx from training data
        max_time_idx = customer_data['time_idx'].max()

        # Create prediction dataset
        prediction_dataset = self._create_dataset(
            customer_data,
            training=False,
            reference_dataset=self.training_dataset
        )

        prediction_dataloader = prediction_dataset.to_dataloader(
            train=False,
            batch_size=1,
            num_workers=0
        )

        # Get raw predictions with quantiles
        raw_predictions = self.model.predict(
            prediction_dataloader,
            mode="raw",
            return_x=True
        )

        # Extract predictions (median is index 3 in default quantiles)
        predictions = raw_predictions.output.prediction[:, :, 3].cpu().numpy().flatten()

        # Get prediction intervals (10% and 90% quantiles)
        lower_bound = raw_predictions.output.prediction[:, :, 1].cpu().numpy().flatten()
        upper_bound = raw_predictions.output.prediction[:, :, 5].cpu().numpy().flatten()

        # Generate future dates
        last_date = customer_data['date'].max()
        future_dates = pd.date_range(
            start=last_date + pd.DateOffset(months=1),
            periods=prediction_length,
            freq='MS'
        )

        return {
            'customer_id': customer_id,
            'predictions': predictions[:prediction_length].tolist(),
            'dates': [d.strftime('%Y-%m') for d in future_dates],
            'lower_bound': lower_bound[:prediction_length].tolist(),
            'upper_bound': upper_bound[:prediction_length].tolist()
        }

    def get_actuals_and_predictions(
        self,
        customer_id: int,
        full_data: pd.DataFrame,
        train_end_idx: int = 26
    ) -> Dict:
        """
        Get both actual values and predictions for comparison.

        Args:
            customer_id: Customer ID
            full_data: Full dataset including test data
            train_end_idx: Time index where training data ends

        Returns:
            Dictionary with actual and predicted values
        """
        customer_data = full_data[full_data['Customer ID'] == customer_id].copy()

        # Split into training and test
        train_data = customer_data[customer_data['time_idx'] < train_end_idx]
        test_data = customer_data[customer_data['time_idx'] >= train_end_idx]

        # Get predictions
        predictions_result = self.predict_customer(
            customer_id,
            train_data,
            prediction_length=len(test_data)
        )

        # Get actuals
        actuals = test_data.sort_values('time_idx')['sales'].tolist()
        actual_dates = test_data.sort_values('time_idx')['date'].dt.strftime('%Y-%m').tolist()

        # Get historical data for context
        historical = train_data.sort_values('time_idx')['sales'].tolist()
        historical_dates = train_data.sort_values('time_idx')['date'].dt.strftime('%Y-%m').tolist()

        return {
            'customer_id': customer_id,
            'historical': {
                'values': historical,
                'dates': historical_dates
            },
            'actuals': {
                'values': actuals,
                'dates': actual_dates
            },
            'predictions': {
                'values': predictions_result['predictions'],
                'dates': predictions_result['dates'],
                'lower_bound': predictions_result['lower_bound'],
                'upper_bound': predictions_result['upper_bound']
            }
        }

    def save(self, path: Optional[str] = None) -> str:
        """Save the trained model."""
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before saving")

        save_path = path or self.get_model_path()
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

        # Save model checkpoint
        model_path = f"{save_path}.ckpt"
        self.trainer.save_checkpoint(model_path)

        # Save training dataset for inference
        dataset_path = f"{save_path}_dataset.pt"
        torch.save({
            'dataset_parameters': self.training_dataset.get_parameters(),
            'training_config': self.training_config,
            'metrics': self.metrics
        }, dataset_path)

        # Save metadata
        self.save_metadata(save_path, {
            'model_name': self.model_name,
            'is_trained': self.is_trained,
            'training_config': self.training_config,
            'metrics': self.metrics
        })

        print(f"Model saved to {save_path}")
        return save_path

    def load(self, path: Optional[str] = None, data: Optional[pd.DataFrame] = None) -> bool:
        """
        Load a trained model.

        Args:
            path: Path to model files
            data: Training data to recreate the dataset (required for inference)
        """
        load_path = path or self.get_model_path()

        model_path = f"{load_path}.ckpt"
        dataset_path = f"{load_path}_dataset.pt"

        if not os.path.exists(model_path) or not os.path.exists(dataset_path):
            print(f"Model files not found at {load_path}")
            return False

        try:
            # Load dataset parameters and config
            dataset_info = torch.load(dataset_path, weights_only=False)
            self.training_config = dataset_info.get('training_config', {})
            self.metrics = dataset_info.get('metrics', {})

            # If data is provided, recreate the training dataset
            if data is not None:
                self.training_dataset = self._create_dataset(data, training=True)

            # Load model - need to patch torch.load to disable weights_only
            # for pytorch-forecasting compatibility (uses pickle for dataframes)
            _original_torch_load = torch.load

            def _patched_load(*args, **kwargs):
                kwargs['weights_only'] = False
                return _original_torch_load(*args, **kwargs)

            torch.load = _patched_load
            try:
                self.model = TemporalFusionTransformer.load_from_checkpoint(
                    model_path,
                    map_location='cpu'
                )
            finally:
                torch.load = _original_torch_load

            self.is_trained = True
            print(f"Model loaded from {load_path}")
            return True

        except Exception as e:
            print(f"Error loading model: {e}")
            import traceback
            traceback.print_exc()
            return False


if __name__ == "__main__":
    # Test the TFT model
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data_loader import SalesDataLoader

    print("Loading data...")
    loader = SalesDataLoader('Sales.xlsx')
    loader.transform_to_long_format()

    train_data, val_data, test_data = loader.get_train_val_test_split()

    print(f"Train data shape: {train_data.shape}")
    print(f"Val data shape: {val_data.shape}")
    print(f"Test data shape: {test_data.shape}")

    print("\nTraining TFT model...")
    model = TFTForecaster()
    metrics = model.train(train_data, val_data, max_epochs=5)  # Quick test with 5 epochs

    print(f"\nTraining metrics: {metrics}")

    print("\nSaving model...")
    model.save()

    print("\nTesting predictions...")
    for customer in loader.get_customer_list():
        result = model.get_actuals_and_predictions(
            customer['customer_id'],
            loader.long_data,
            train_end_idx=26
        )
        print(f"\nCustomer {customer['customer_id']} ({customer['customer_name']}):")
        print(f"  Actuals: {result['actuals']['values']}")
        print(f"  Predictions: {result['predictions']['values']}")
