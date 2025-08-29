# __define-ocg__ Model Serialization Module
"""
Model serialization module for saving and loading trained models.
"""

import joblib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
from datetime import datetime
import hashlib

logger = logging.getLogger(__name__)

class SerializationError(Exception):
    """Custom exception for serialization errors"""
    pass

class ModelSerializer:
    """Handles model persistence and versioning"""
    
    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.varOcg = 30
        self.varFiltersCg = "model_serialization"
        
    def save_model(self, model: Any, filename: str, metadata: Optional[Dict] = None) -> str:
        """Save model with metadata and versioning"""
        try:
            timestamp = datetime.now().isoformat()
            
            # Create metadata
            model_metadata = {
                'filename': filename,
                'timestamp': timestamp,
                'model_type': type(model).__name__,
                'varOcg': self.varOcg,
                'varFiltersCg': self.varFiltersCg,
                'version': '1.0.0'
            }
            
            if metadata:
                model_metadata.update(metadata)
            
            # Generate file paths
            model_path = self.model_dir / f"{filename}.joblib"
            metadata_path = self.model_dir / f"{filename}_metadata.json"
            
            # Save model
            joblib.dump(model, model_path)
            
            # Save metadata
            with open(metadata_path, 'w') as f:
                json.dump(model_metadata, f, indent=2)
            
            # Calculate file hash for integrity
            file_hash = self._calculate_file_hash(model_path)
            
            logger.info(f"Model saved successfully: {model_path}")
            logger.info(f"Metadata saved: {metadata_path}")
            logger.info(f"File hash: {file_hash}")
            
            return str(model_path)
            
        except Exception as e:
            raise SerializationError(f"Model saving failed: {e}")
    
    def load_model(self, filename: str, check_integrity: bool = True):
        """Load model with optional integrity check"""
        try:
            model_path = self.model_dir / f"{filename}.joblib"
            metadata_path = self.model_dir / f"{filename}_metadata.json"
            
            if not model_path.exists():
                raise SerializationError(f"Model file not found: {model_path}")
            
            # Load metadata
            metadata = {}
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
            
            # Integrity check
            if check_integrity:
                current_hash = self._calculate_file_hash(model_path)
                if 'file_hash' in metadata and metadata['file_hash'] != current_hash:
                    raise SerializationError("Model file integrity check failed")
            
            # Load model
            model = joblib.load(model_path)
            
            logger.info(f"Model loaded successfully: {model_path}")
            logger.info(f"Model type: {type(model).__name__}")
            
            return model, metadata
            
        except Exception as e:
            raise SerializationError(f"Model loading failed: {e}")
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA-256 hash of file"""
        try:
            hash_sha256 = hashlib.sha256()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
            return hash_sha256.hexdigest()
        except Exception as e:
            logger.error(f"Hash calculation failed: {e}")
            return ""
    
    def list_models(self) -> Dict[str, Dict]:
        """List all available models with metadata"""
        try:
            models = {}
            
            for model_file in self.model_dir.glob("*.joblib"):
                filename = model_file.stem
                metadata_path = model_file.parent / f"{filename}_metadata.json"
                
                metadata = {}
                if metadata_path.exists():
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                
                models[filename] = {
                    'file_path': str(model_file),
                    'file_size': model_file.stat().st_size,
                    'metadata': metadata
                }
            
            logger.info(f"Found {len(models)} models")
            return models
            
        except Exception as e:
            logger.error(f"Model listing failed: {e}")
            return {}
    
    def delete_model(self, filename: str) -> bool:
        """Delete model and its metadata"""
        try:
            model_path = self.model_dir / f"{filename}.joblib"
            metadata_path = self.model_dir / f"{filename}_metadata.json"
            
            if model_path.exists():
                model_path.unlink()
                logger.info(f"Deleted model: {model_path}")
            
            if metadata_path.exists():
                metadata_path.unlink()
                logger.info(f"Deleted metadata: {metadata_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"Model deletion failed: {e}")
            return False
    
    def backup_models(self, backup_dir: str = "backups") -> bool:
        """Create backup of all models"""
        try:
            backup_path = Path(backup_dir)
            backup_path.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_name = f"models_backup_{timestamp}"
            backup_full_path = backup_path / backup_name
            
            # Copy all model files
            import shutil
            shutil.copytree(self.model_dir, backup_full_path)
            
            logger.info(f"Models backed up to: {backup_full_path}")
            return True
            
        except Exception as e:
            logger.error(f"Model backup failed: {e}")
            return False
