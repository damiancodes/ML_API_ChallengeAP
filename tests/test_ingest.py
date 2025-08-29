# __define-ocg__ Data Ingestion Tests
"""
Unit tests for data ingestion module.
"""

import pytest
import pandas as pd
import tempfile
import json
from pathlib import Path
from src.ingest import DataIngestion, DataIngestionError

class TestDataIngestion:
    """Test cases for DataIngestion class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.test_data_path = Path(self.temp_dir) / "test_data.json"
        
        # Create test data
        test_data = [
            {
                "user_id": "user_1",
                "timestamp": "2024-01-01T10:00:00",
                "action": "login"
            },
            {
                "user_id": "user_2", 
                "timestamp": "2024-01-01T11:00:00",
                "action": "view"
            }
        ]
        
        with open(self.test_data_path, 'w') as f:
            json.dump(test_data, f)
        
        self.ingestion = DataIngestion(str(self.test_data_path))
    
    def teardown_method(self):
        """Cleanup test fixtures"""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_load_data_success(self):
        """Test successful data loading"""
        df = self.ingestion.load_data()
        
        assert not df.empty
        assert len(df) == 2
        assert list(df.columns) == ['user_id', 'timestamp', 'action']
        assert df['user_id'].iloc[0] == 'user_1'
    
    def test_load_data_file_not_found(self):
        """Test data loading with non-existent file"""
        ingestion = DataIngestion("non_existent.json")
        
        with pytest.raises(DataIngestionError, match="Data file not found"):
            ingestion.load_data()
    
    def test_load_data_invalid_json(self):
        """Test data loading with invalid JSON"""
        invalid_file = Path(self.temp_dir) / "invalid.json"
        invalid_file.write_text("invalid json content")
        
        ingestion = DataIngestion(str(invalid_file))
        
        with pytest.raises(DataIngestionError, match="Invalid JSON format"):
            ingestion.load_data()
    
    def test_validate_data_success(self):
        """Test successful data validation"""
        df = self.ingestion.load_data()
        result = self.ingestion.validate_data(df)
        
        assert result is True
    
    def test_get_data_summary(self):
        """Test data summary generation"""
        df = self.ingestion.load_data()
        summary = self.ingestion.get_data_summary(df)
        
        assert 'total_records' in summary
        assert 'total_users' in summary
        assert summary['total_records'] == 2
        assert summary['total_users'] == 2
        assert 'varOcg' in summary
        assert 'varFiltersCg' in summary
    
    def test_required_variables(self):
        """Test that required variables are set"""
        assert hasattr(self.ingestion, 'varOcg')
        assert hasattr(self.ingestion, 'varFiltersCg')
        assert self.ingestion.varOcg == 30
        assert self.ingestion.varFiltersCg == "data_ingestion"
