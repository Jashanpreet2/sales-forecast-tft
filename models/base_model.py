"""
Base class for all forecasting models.
Provides a common interface for training, prediction, and model management.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import os
import json


class BaseForecaster(ABC):
    """Abstract base class for time series forecasting models."""

    def __init__(self, model_name: str, model_dir: str = 'saved_models'):
        self.model_name = model_name
        self.model_dir = model_dir
        self.model = None
        self.is_trained = False
        self.training_config: Dict = {}
        self.metrics: Dict = {}

        # Ensure model directory exists
        os.makedirs(model_dir, exist_ok=True)

    @abstractmethod
    def train(self, train_data: pd.DataFrame, val_data: pd.DataFrame, **kwargs) -> Dict:
        """
        Train the model on the provided data.

        Args:
            train_data: Training data in long format
            val_data: Validation data in long format
            **kwargs: Model-specific training parameters

        Returns:
            Dictionary containing training metrics
        """
        pass

    @abstractmethod
    def predict(
        self,
        data: pd.DataFrame,
        prediction_length: int = 6
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Generate predictions for the given data.

        Args:
            data: Input data for prediction (historical data)
            prediction_length: Number of time steps to predict

        Returns:
            Tuple of (predictions, prediction_intervals) where prediction_intervals
            may be None if the model doesn't support uncertainty estimation
        """
        pass

    @abstractmethod
    def predict_customer(
        self,
        customer_id: int,
        data: pd.DataFrame,
        prediction_length: int = 6
    ) -> Dict:
        """
        Generate predictions for a specific customer.

        Args:
            customer_id: ID of the customer
            data: Full dataset (will be filtered for the customer)
            prediction_length: Number of time steps to predict

        Returns:
            Dictionary containing:
                - 'predictions': List of predicted values
                - 'dates': List of prediction dates
                - 'lower_bound': Optional lower confidence bound
                - 'upper_bound': Optional upper confidence bound
        """
        pass

    @abstractmethod
    def save(self, path: Optional[str] = None) -> str:
        """
        Save the trained model to disk.

        Args:
            path: Optional custom path. If None, uses default model directory.

        Returns:
            Path where the model was saved
        """
        pass

    @abstractmethod
    def load(self, path: Optional[str] = None) -> bool:
        """
        Load a trained model from disk.

        Args:
            path: Optional custom path. If None, uses default model directory.

        Returns:
            True if loading was successful, False otherwise
        """
        pass

    def get_model_path(self) -> str:
        """Get the default path for saving/loading this model."""
        return os.path.join(self.model_dir, self.model_name)

    def save_metadata(self, path: str, metadata: Dict):
        """Save model metadata to JSON file."""
        metadata_path = f"{path}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

    def load_metadata(self, path: str) -> Optional[Dict]:
        """Load model metadata from JSON file."""
        metadata_path = f"{path}_metadata.json"
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                return json.load(f)
        return None

    def get_info(self) -> Dict:
        """Get information about the model."""
        return {
            'model_name': self.model_name,
            'model_type': self.__class__.__name__,
            'is_trained': self.is_trained,
            'training_config': self.training_config,
            'metrics': self.metrics
        }
