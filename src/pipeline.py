# __define-ocg__ Main Pipeline Orchestration Module
"""
Main pipeline module that orchestrates the complete ETL + ML workflow.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional
import json

# Import our modules
from .ingest import DataIngestion
from .transform import DataTransformation
from .train import ModelTrainer
from .serialize import ModelSerializer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PipelineError(Exception):
    """Custom exception for pipeline errors"""
    pass

class MLPipeline:
    """Main pipeline orchestrator for ETL + ML workflow"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._default_config()
        self.varOcg = self.config.get('timeframe_days', 30)
        self.varFiltersCg = "main_pipeline"
        
        # Initialize components
        self.ingestion = DataIngestion(self.config.get('data_path', 'data/user_logs.json'))
        self.transformation = DataTransformation(self.varOcg)
        self.trainer = ModelTrainer(self.config.get('model_dir', 'models'))
        self.serializer = ModelSerializer(self.config.get('model_dir', 'models'))
        
        # Pipeline state
        self.pipeline_state = {
            'started_at': None,
            'completed_at': None,
            'status': 'idle',
            'steps_completed': [],
            'errors': [],
            'metrics': {}
        }
        
        logger.info("ML Pipeline initialized")
    
    def _default_config(self) -> Dict[str, Any]:
        """Default pipeline configuration"""
        return {
            'data_path': 'data/user_logs.json',
            'model_dir': 'models',
            'timeframe_days': 30,
            'test_size': 0.2,
            'random_state': 42,
            'save_model': True,
            'model_name': 'best_model'
        }
    
    def run_pipeline(self) -> Dict[str, Any]:
        """Execute complete ETL + ML pipeline"""
        try:
            self.pipeline_state['started_at'] = time.time()
            self.pipeline_state['status'] = 'running'
            self.pipeline_state['steps_completed'] = []
            self.pipeline_state['errors'] = []
            
            logger.info("Starting ML Pipeline execution")
            logger.info(f"Configuration: {self.config}")
            
            # Step 1: Data Ingestion
            logger.info("=" * 50)
            logger.info("STEP 1: DATA INGESTION")
            logger.info("=" * 50)
            
            df = self.ingestion.load_data()
            if df.empty:
                raise PipelineError("Data ingestion failed - empty dataset")
            
            # Validate data
            if not self.ingestion.validate_data(df):
                raise PipelineError("Data validation failed")
            
            data_summary = self.ingestion.get_data_summary(df)
            self.pipeline_state['steps_completed'].append('ingestion')
            self.pipeline_state['metrics']['ingestion'] = data_summary
            
            logger.info("Data ingestion completed successfully")
            
            # Step 2: Data Transformation
            logger.info("=" * 50)
            logger.info("STEP 2: DATA TRANSFORMATION")
            logger.info("=" * 50)
            
            df_transformed = self.transformation.transform(df)
            if df_transformed.empty:
                raise PipelineError("Data transformation failed - empty result")
            
            self.pipeline_state['steps_completed'].append('transformation')
            self.pipeline_state['metrics']['transformation'] = {
                'original_records': len(df),
                'transformed_records': len(df_transformed),
                'features_created': len(df_transformed.columns)
            }
            
            logger.info("Data transformation completed successfully")
            
            # Step 3: Model Training
            logger.info("=" * 50)
            logger.info("STEP 3: MODEL TRAINING")
            logger.info("=" * 50)
            
            training_results = self.trainer.train_and_save(
                df_transformed, 
                self.config.get('model_name', 'best_model')
            )
            
            if not training_results:
                raise PipelineError("Model training failed")
            
            self.pipeline_state['steps_completed'].append('training')
            self.pipeline_state['metrics']['training'] = training_results
            
            logger.info("Model training completed successfully")
            
            # Step 4: Pipeline Completion
            self.pipeline_state['status'] = 'completed'
            self.pipeline_state['completed_at'] = time.time()
            
            execution_time = self.pipeline_state['completed_at'] - self.pipeline_state['started_at']
            
            logger.info("=" * 50)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 50)
            logger.info(f"Total execution time: {execution_time:.2f} seconds")
            logger.info(f"Steps completed: {self.pipeline_state['steps_completed']}")
            
            # Save pipeline state
            self._save_pipeline_state()
            
            return self.pipeline_state
            
        except Exception as e:
            self.pipeline_state['status'] = 'failed'
            self.pipeline_state['errors'].append(str(e))
            self.pipeline_state['completed_at'] = time.time()
            
            logger.error(f"Pipeline failed: {e}")
            self._save_pipeline_state()
            
            raise PipelineError(f"Pipeline execution failed: {e}")
    
    def _save_pipeline_state(self):
        """Save pipeline state to file"""
        try:
            state_file = Path('pipeline_state.json')
            with open(state_file, 'w') as f:
                json.dump(self.pipeline_state, f, indent=2, default=str)
            logger.info(f"Pipeline state saved to {state_file}")
        except Exception as e:
            logger.error(f"Failed to save pipeline state: {e}")
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        return self.pipeline_state.copy()
    
    def run_step(self, step_name: str) -> Dict[str, Any]:
        """Run a specific pipeline step"""
        try:
            logger.info(f"Running pipeline step: {step_name}")
            
            if step_name == 'ingestion':
                df = self.ingestion.load_data()
                return {'status': 'success', 'data_shape': df.shape}
                
            elif step_name == 'transformation':
                df = self.ingestion.load_data()
                df_transformed = self.transformation.transform(df)
                return {'status': 'success', 'data_shape': df_transformed.shape}
                
            elif step_name == 'training':
                df = self.ingestion.load_data()
                df_transformed = self.transformation.transform(df)
                results = self.trainer.train_and_save(df_transformed)
                return {'status': 'success', 'results': results}
                
            else:
                raise PipelineError(f"Unknown step: {step_name}")
                
        except Exception as e:
            logger.error(f"Step {step_name} failed: {e}")
            return {'status': 'failed', 'error': str(e)}

def main():
    """Main entry point for the pipeline"""
    try:
        # Initialize pipeline
        pipeline = MLPipeline()
        
        # Run complete pipeline
        result = pipeline.run_pipeline()
        
        print("Pipeline completed successfully!")
        print(f"Status: {result['status']}")
        print(f"Steps completed: {result['steps_completed']}")
        
    except Exception as e:
        print(f"Pipeline failed: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
