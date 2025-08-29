# __define-ocg__ Data Ingestion Module
"""
Data ingestion module for loading and validating user activity logs.
"""

import json
import pandas as pd
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

# Configure logging
logger = logging.getLogger(__name__)

class DataIngestionError(Exception):
    """Custom exception for data ingestion errors"""
    pass

class DataIngestion:
    """Handles data loading and initial validation"""
    
    def __init__(self, data_path: str = "data/user_logs.json"):
        self.data_path = Path(data_path)
        self.varOcg = 30  # Default timeframe in days
        self.varFiltersCg = "data_ingestion"
        
    def load_data(self) -> pd.DataFrame:
        """Load JSON dataset of user activity logs"""
        try:
            logger.info(f"Loading data from {self.data_path}")
            
            if not self.data_path.exists():
                raise DataIngestionError(f"Data file not found: {self.data_path}")
            
            with open(self.data_path, 'r') as f:
                data = json.load(f)
            
            df = pd.DataFrame(data)
            
            # Basic validation
            if df.empty:
                raise DataIngestionError("Loaded dataset is empty")
            
            required_columns = ['user_id', 'timestamp', 'action']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise DataIngestionError(f"Missing required columns: {missing_columns}")
            
            logger.info(f"Successfully loaded {len(df)} records with {len(df.columns)} columns")
            return df
            
        except json.JSONDecodeError as e:
            raise DataIngestionError(f"Invalid JSON format: {e}")
        except Exception as e:
            raise DataIngestionError(f"Unexpected error during data loading: {e}")
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """Validate data quality and structure"""
        try:
            logger.info("Validating data quality")
            
            # Check for null values
            null_counts = df.isnull().sum()
            if null_counts.any():
                logger.warning(f"Found null values: {null_counts[null_counts > 0].to_dict()}")
            
            # Check timestamp format
            if 'timestamp' in df.columns:
                try:
                    pd.to_datetime(df['timestamp'])
                except Exception:
                    raise DataIngestionError("Invalid timestamp format")
            
            # Check user_id uniqueness
            total_users = df['user_id'].nunique()
            logger.info(f"Total unique users: {total_users}")
            
            return True
            
        except Exception as e:
            logger.error(f"Data validation failed: {e}")
            return False
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate data summary statistics"""
        try:
            summary = {
                'total_records': len(df),
                'total_users': df['user_id'].nunique(),
                'date_range': {
                    'start': df['timestamp'].min() if 'timestamp' in df.columns else None,
                    'end': df['timestamp'].max() if 'timestamp' in df.columns else None
                },
                'actions': df['action'].value_counts().to_dict() if 'action' in df.columns else {},
                'varOcg': self.varOcg,
                'varFiltersCg': self.varFiltersCg
            }
            
            logger.info(f"Data summary generated: {summary}")
            return summary
            
        except Exception as e:
            logger.error(f"Failed to generate data summary: {e}")
            return {}
