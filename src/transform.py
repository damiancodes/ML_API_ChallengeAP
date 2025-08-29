# __define-ocg__ Data Transformation Module
"""
Data transformation module for filtering, cleaning, and aggregating user activity data.
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class DataTransformationError(Exception):
    """Custom exception for data transformation errors"""
    pass

class DataTransformation:
    """Handles data cleaning, filtering, and feature engineering"""
    
    def __init__(self, timeframe_days: int = 30):
        self.varOcg = timeframe_days
        self.varFiltersCg = "data_transformation"
        self.cutoff_date = datetime.now() - timedelta(days=timeframe_days)
        
    def parse_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse timestamp strings into datetime objects"""
        try:
            logger.info("Parsing timestamps")
            
            if 'timestamp' not in df.columns:
                raise DataTransformationError("Timestamp column not found")
            
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['date'] = df['timestamp'].dt.date
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['month'] = df['timestamp'].dt.month
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
            
            logger.info("Timestamps parsed successfully")
            return df
            
        except Exception as e:
            raise DataTransformationError(f"Timestamp parsing failed: {e}")
    
    def filter_timeframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter data to specified timeframe"""
        try:
            logger.info(f"Filtering data to last {self.varOcg} days")
            
            initial_count = len(df)
            df_filtered = df[df['timestamp'] >= self.cutoff_date].copy()
            
            filtered_count = len(df_filtered)
            logger.info(f"Filtered from {initial_count} to {filtered_count} records")
            
            return df_filtered
            
        except Exception as e:
            raise DataTransformationError(f"Timeframe filtering failed: {e}")
    
    def aggregate_daily_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate data into daily metrics"""
        try:
            logger.info("Aggregating daily metrics")
            
            daily_metrics = df.groupby('date').agg({
                'user_id': 'nunique',
                'timestamp': 'count',
                'hour': ['mean', 'std'],
                'is_weekend': 'mean'
            }).round(2)
            
            # Flatten column names
            daily_metrics.columns = [
                'daily_active_users',
                'total_events',
                'avg_hour',
                'std_hour',
                'weekend_ratio'
            ]
            
            # Add engineered features
            daily_metrics['day_of_week'] = pd.to_datetime(daily_metrics.index).dayofweek
            daily_metrics['month'] = pd.to_datetime(daily_metrics.index).month
            daily_metrics['is_weekend'] = daily_metrics['day_of_week'].isin([5, 6]).astype(int)
            
            # Calculate rolling averages
            daily_metrics['rolling_7d_users'] = daily_metrics['daily_active_users'].rolling(7, min_periods=1).mean()
            daily_metrics['rolling_7d_events'] = daily_metrics['total_events'].rolling(7, min_periods=1).mean()
            
            logger.info(f"Generated daily metrics for {len(daily_metrics)} days")
            return daily_metrics.reset_index()
            
        except Exception as e:
            raise DataTransformationError(f"Daily aggregation failed: {e}")
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create additional ML features"""
        try:
            logger.info("Creating ML features")
            
            # Lag features for time series
            df['users_lag_1'] = df['daily_active_users'].shift(1)
            df['users_lag_7'] = df['daily_active_users'].shift(7)
            df['events_lag_1'] = df['total_events'].shift(1)
            
            # Moving averages
            df['users_ma_3'] = df['daily_active_users'].rolling(3, min_periods=1).mean()
            df['users_ma_7'] = df['daily_active_users'].rolling(7, min_periods=1).mean()
            
            # Trend features
            df['users_trend'] = df['daily_active_users'] - df['users_lag_1']
            df['events_trend'] = df['total_events'] - df['events_lag_1']
            
            # Fill NaN values
            df = df.fillna(method='bfill').fillna(method='ffill')
            
            logger.info("ML features created successfully")
            return df
            
        except Exception as e:
            raise DataTransformationError(f"Feature creation failed: {e}")
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Execute complete transformation pipeline"""
        try:
            logger.info("Starting data transformation pipeline")
            
            # Step 1: Parse timestamps
            df = self.parse_timestamps(df)
            
            # Step 2: Filter timeframe
            df = self.filter_timeframe(df)
            
            # Step 3: Aggregate daily metrics
            df = self.aggregate_daily_metrics(df)
            
            # Step 4: Create ML features
            df = self.create_features(df)
            
            logger.info("Data transformation completed successfully")
            return df
            
        except Exception as e:
            raise DataTransformationError(f"Transformation pipeline failed: {e}")
