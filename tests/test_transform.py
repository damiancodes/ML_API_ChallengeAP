# __define-ocg__ Data Transformation Tests
"""
Unit tests for data transformation module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.transform import DataTransformation, DataTransformationError

class TestDataTransformation:
    """Test cases for DataTransformation class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.transformer = DataTransformation(timeframe_days=7)
        
        # Create test data
        dates = pd.date_range(start='2024-01-01', end='2024-01-10', freq='D')
        self.test_data = pd.DataFrame({
            'user_id': [f'user_{i}' for i in range(20)],
            'timestamp': np.random.choice(dates, 20),
            'action': np.random.choice(['login', 'view', 'click'], 20)
        })
    
    def test_parse_timestamps(self):
        """Test timestamp parsing"""
        df = self.transformer.parse_timestamps(self.test_data.copy())
        
        assert 'date' in df.columns
        assert 'hour' in df.columns
        assert 'day_of_week' in df.columns
        assert 'month' in df.columns
        assert 'is_weekend' in df.columns
        
        # Check data types
        assert pd.api.types.is_datetime64_any_dtype(df['timestamp'])
        assert pd.api.types.is_numeric_dtype(df['day_of_week'])
    
    def test_filter_timeframe(self):
        """Test timeframe filtering"""
        # Set transformer to filter last 3 days
        transformer = DataTransformation(timeframe_days=3)
        
        df_filtered = transformer.filter_timeframe(self.test_data.copy())
        
        # Should only include data from last 3 days
        cutoff_date = datetime.now() - timedelta(days=3)
        assert all(df_filtered['timestamp'] >= cutoff_date)
    
    def test_aggregate_daily_metrics(self):
        """Test daily metrics aggregation"""
        df_with_timestamps = self.transformer.parse_timestamps(self.test_data.copy())
        df_filtered = self.transformer.filter_timeframe(df_with_timestamps)
        df_aggregated = self.transformer.aggregate_daily_metrics(df_filtered)
        
        assert not df_aggregated.empty
        assert 'daily_active_users' in df_aggregated.columns
        assert 'total_events' in df_aggregated.columns
        assert 'rolling_7d_users' in df_aggregated.columns
    
    def test_create_features(self):
        """Test ML feature creation"""
        df_with_timestamps = self.transformer.parse_timestamps(self.test_data.copy())
        df_filtered = self.transformer.filter_timeframe(df_with_timestamps)
        df_aggregated = self.transformer.aggregate_daily_metrics(df_filtered)
        df_with_features = self.transformer.create_features(df_aggregated)
        
        # Check for engineered features
        expected_features = ['users_lag_1', 'users_ma_3', 'users_trend']
        for feature in expected_features:
            assert feature in df_with_features.columns
    
    def test_complete_transform_pipeline(self):
        """Test complete transformation pipeline"""
        df_transformed = self.transformer.transform(self.test_data.copy())
        
        assert not df_transformed.empty
        assert 'daily_active_users' in df_transformed.columns
        assert 'users_lag_1' in df_transformed.columns
    
    def test_required_variables(self):
        """Test that required variables are set"""
        assert hasattr(self.transformer, 'varOcg')
        assert hasattr(self.transformer, 'varFiltersCg')
        assert self.transformer.varOcg == 7
        assert self.transformer.varFiltersCg == "data_transformation"
    
    def test_error_handling(self):
        """Test error handling for missing timestamp column"""
        df_no_timestamp = self.test_data.drop(columns=['timestamp'])
        
        with pytest.raises(DataTransformationError, match="Timestamp column not found"):
            self.transformer.parse_timestamps(df_no_timestamp)
