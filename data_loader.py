"""
Data loading and preprocessing module for time series forecasting.
Handles loading Sales.xlsx and preparing data for various forecasting models.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')


class SalesDataLoader:
    """Load and preprocess sales data for time series forecasting."""

    def __init__(self, file_path: str = 'Sales.xlsx'):
        self.file_path = file_path
        self.raw_data: Optional[pd.DataFrame] = None
        self.long_data: Optional[pd.DataFrame] = None
        self.category_encodings: Dict[str, Dict] = {}

    def load_data(self) -> pd.DataFrame:
        """Load raw data from Excel file."""
        self.raw_data = pd.read_excel(self.file_path)
        # Remove rows with missing Customer ID
        self.raw_data = self.raw_data.dropna(subset=['Customer ID'])
        self.raw_data['Customer ID'] = self.raw_data['Customer ID'].astype(int)
        return self.raw_data

    def get_date_columns(self) -> List[datetime]:
        """Get sorted list of date columns."""
        if self.raw_data is None:
            self.load_data()

        date_cols = [col for col in self.raw_data.columns if isinstance(col, datetime)]
        return sorted(date_cols)

    def transform_to_long_format(self) -> pd.DataFrame:
        """Transform wide-format data to long format for time series modeling."""
        if self.raw_data is None:
            self.load_data()

        # Get date columns sorted chronologically
        date_cols = self.get_date_columns()

        # Melt to long format
        id_vars = ['Customer ID', 'Customer Name', 'Bullseye Market']
        self.long_data = pd.melt(
            self.raw_data,
            id_vars=id_vars,
            value_vars=date_cols,
            var_name='date',
            value_name='sales'
        )

        # Convert date to proper datetime and sort
        self.long_data['date'] = pd.to_datetime(self.long_data['date'])
        self.long_data = self.long_data.sort_values(['Customer ID', 'date']).reset_index(drop=True)

        # Add time index (months from start)
        min_date = self.long_data['date'].min()
        self.long_data['time_idx'] = ((self.long_data['date'].dt.year - min_date.year) * 12 +
                                       (self.long_data['date'].dt.month - min_date.month))

        # Add time features
        self.long_data['month'] = self.long_data['date'].dt.month
        self.long_data['year'] = self.long_data['date'].dt.year

        # Encode categorical variables
        self._encode_categories()

        return self.long_data

    def _encode_categories(self):
        """Encode categorical variables and store mappings."""
        # Encode Bullseye Market
        categories = self.long_data['Bullseye Market'].unique()
        self.category_encodings['Bullseye Market'] = {
            cat: idx for idx, cat in enumerate(categories)
        }
        self.long_data['bullseye_market_encoded'] = self.long_data['Bullseye Market'].map(
            self.category_encodings['Bullseye Market']
        )

        # Customer ID is already numeric
        self.long_data['customer_id'] = self.long_data['Customer ID'].astype(str)

    def get_train_val_test_split(
        self,
        train_months: int = 26,
        prediction_horizon: int = 6
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.

        Args:
            train_months: Number of months to use for training (default 26)
            prediction_horizon: Number of months to predict (default 6)

        Returns:
            Tuple of (train_data, val_data, test_data)
        """
        if self.long_data is None:
            self.transform_to_long_format()

        # Training: months 0-25 (first 26 months)
        # Test: months 26-31 (last 6 months, what we want to predict)
        # Validation: Same as training data but with different prediction targets

        train_data = self.long_data[self.long_data['time_idx'] < train_months].copy()
        test_data = self.long_data[self.long_data['time_idx'] >= train_months].copy()

        # For validation, we use the same training data
        # The TimeSeriesDataSet will handle creating validation samples
        val_data = train_data.copy()

        return train_data, val_data, test_data

    def get_customer_data(self, customer_id: int) -> pd.DataFrame:
        """Get time series data for a specific customer."""
        if self.long_data is None:
            self.transform_to_long_format()

        return self.long_data[self.long_data['Customer ID'] == customer_id].copy()

    def get_customer_list(self) -> List[Dict]:
        """Get list of customers with their metadata."""
        if self.raw_data is None:
            self.load_data()

        customers = []
        for _, row in self.raw_data.iterrows():
            customers.append({
                'customer_id': int(row['Customer ID']),
                'customer_name': row['Customer Name'],
                'bullseye_market': row['Bullseye Market']
            })
        return customers

    def get_data_info(self) -> Dict:
        """Get information about the dataset."""
        if self.long_data is None:
            self.transform_to_long_format()

        date_cols = self.get_date_columns()

        return {
            'num_customers': self.raw_data['Customer ID'].nunique(),
            'num_months': len(date_cols),
            'date_range': {
                'start': date_cols[0].strftime('%Y-%m'),
                'end': date_cols[-1].strftime('%Y-%m')
            },
            'categories': {
                'bullseye_market': self.long_data['Bullseye Market'].unique().tolist()
            },
            'train_months': 26,
            'prediction_horizon': 6
        }


def prepare_pytorch_forecasting_data(data_loader: SalesDataLoader):
    """
    Prepare data in format required by pytorch-forecasting TimeSeriesDataSet.
    """
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer

    train_data, val_data, test_data = data_loader.get_train_val_test_split()

    # Define the training dataset
    max_encoder_length = 24  # Use up to 24 months of history
    max_prediction_length = 6  # Predict 6 months ahead

    training = TimeSeriesDataSet(
        train_data,
        time_idx="time_idx",
        target="sales",
        group_ids=["customer_id"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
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
    )

    # Create validation dataset with same parameters
    validation = TimeSeriesDataSet.from_dataset(training, val_data, predict=True, stop_randomization=True)

    return training, validation, train_data, val_data, test_data


if __name__ == "__main__":
    # Test the data loader
    loader = SalesDataLoader('Sales.xlsx')
    loader.load_data()
    loader.transform_to_long_format()

    print("Data Info:")
    info = loader.get_data_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    print("\nSample long-format data:")
    print(loader.long_data.head(10))

    print("\nTrain/Val/Test split:")
    train, val, test = loader.get_train_val_test_split()
    print(f"  Train: {len(train)} records, time_idx range: {train['time_idx'].min()}-{train['time_idx'].max()}")
    print(f"  Val: {len(val)} records, time_idx range: {val['time_idx'].min()}-{val['time_idx'].max()}")
    print(f"  Test: {len(test)} records, time_idx range: {test['time_idx'].min()}-{test['time_idx'].max()}")
