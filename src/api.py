# __define-ocg__ Web API Service Module
"""
FastAPI web service for serving ML model predictions.
"""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
import uvicorn

# Import our modules
from .serialize import ModelSerializer
from .transform import DataTransformation

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
varOcg = 30
varFiltersCg = "web_api_service"

# Initialize FastAPI app
app = FastAPI(
    title="ML Challenge API",
    description="ML & Data Engineering Challenge Web Service",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
model_serializer = ModelSerializer()
transformer = DataTransformation()

# Global model and scaler
current_model = None
current_scaler = None

# Pydantic models
class PredictionRequest(BaseModel):
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    month: int = Field(..., ge=1, le=12, description="Month (1-12)")
    is_weekend: int = Field(..., ge=0, le=1, description="Weekend flag (0=No, 1=Yes)")
    total_events: int = Field(..., ge=0, description="Total events for the day")
    avg_hour: float = Field(..., ge=0, le=23, description="Average hour of activity")
    std_hour: float = Field(..., ge=0, description="Standard deviation of hour")
    weekend_ratio: float = Field(..., ge=0, le=1, description="Ratio of weekend events")
    rolling_7d_users: float = Field(..., description="7-day rolling average of users")
    rolling_7d_events: float = Field(..., description="7-day rolling average of events")
    users_lag_1: float = Field(..., description="Previous day's user count")
    users_lag_7: float = Field(..., description="7 days ago user count")
    events_lag_1: float = Field(..., description="Previous day's event count")
    users_ma_3: float = Field(..., description="3-day moving average of users")
    users_ma_7: float = Field(..., description="7-day moving average of users")
    users_trend: float = Field(..., description="User count trend")
    events_trend: float = Field(..., description="Event count trend")

class PredictionResponse(BaseModel):
    predicted_users: float = Field(..., description="Predicted daily active users")
    confidence: str = Field(..., description="Prediction confidence level")
    model_info: Dict[str, Any] = Field(..., description="Model metadata")

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    varOcg: int
    varFiltersCg: str
    uptime: str

# Dependency functions
def get_model():
    """Get current loaded model"""
    if current_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return current_model

def get_scaler():
    """Get current loaded scaler"""
    if current_scaler is None:
        raise HTTPException(status_code=503, detail="Scaler not loaded")
    return current_scaler

# Startup event
@app.on_event("startup")
async def startup_event():
    """Load the best available model on startup"""
    global current_model, current_scaler
    
    try:
        # Try to load the best model
        models = model_serializer.list_models()
        if models:
            best_model_name = list(models.keys())[0]  # Get first available model
            current_model, metadata = model_serializer.load_model(best_model_name)
            
            # Try to load scaler
            try:
                current_scaler, _ = model_serializer.load_model(f"{best_model_name}_scaler")
            except:
                logger.warning("Scaler not found, using default scaling")
                current_scaler = None
            
            logger.info(f"Model loaded successfully: {best_model_name}")
        else:
            logger.warning("No trained models found")
            
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")

# API endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "ML Challenge API is running",
        "version": "1.0.0",
        "varOcg": varOcg,
        "varFiltersCg": varFiltersCg
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    import time
    return HealthResponse(
        status="healthy",
        model_loaded=current_model is not None,
        varOcg=varOcg,
        varFiltersCg=varFiltersCg,
        uptime=f"{time.time():.0f}"
    )

@app.get("/models", response_model=Dict[str, Any])
async def list_models():
    """List available models"""
    try:
        models = model_serializer.list_models()
        return {
            "available_models": models,
            "current_model": type(current_model).__name__ if current_model else None,
            "varOcg": varOcg,
            "varFiltersCg": varFiltersCg
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list models: {str(e)}")

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make predictions using the trained model"""
    try:
        model = get_model()
        scaler = get_scaler()
        
        # Prepare features
        features = np.array([[
            request.day_of_week,
            request.month,
            request.is_weekend,
            request.total_events,
            request.avg_hour,
            request.std_hour,
            request.weekend_ratio,
            request.rolling_7d_users,
            request.rolling_7d_events,
            request.users_lag_1,
            request.users_lag_7,
            request.events_lag_1,
            request.users_ma_3,
            request.users_ma_7,
            request.users_trend,
            request.events_trend
        ]])
        
        # Scale features if scaler is available
        if scaler is not None:
            features = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Calculate confidence based on feature values
        confidence = "high" if request.total_events > 100 else "medium" if request.total_events > 50 else "low"
        
        # Get model info
        model_info = {
            "model_type": type(model).__name__,
            "features_used": len(features[0]),
            "scaled": scaler is not None
        }
        
        logger.info(f"Prediction made: {prediction:.2f} users with {confidence} confidence")
        
        return PredictionResponse(
            predicted_users=float(prediction),
            confidence=confidence,
            model_info=model_info
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/batch-predict")
async def batch_predict(requests: List[PredictionRequest]):
    """Make batch predictions"""
    try:
        model = get_model()
        scaler = get_scaler()
        
        # Prepare batch features
        features_list = []
        for req in requests:
            features = [
                req.day_of_week, req.month, req.is_weekend, req.total_events,
                req.avg_hour, req.std_hour, req.weekend_ratio, req.rolling_7d_users,
                req.rolling_7d_events, req.users_lag_1, req.users_lag_7, req.events_lag_1,
                req.users_ma_3, req.users_ma_7, req.users_trend, req.events_trend
            ]
            features_list.append(features)
        
        features_array = np.array(features_list)
        
        # Scale features if scaler is available
        if scaler is not None:
            features_array = scaler.transform(features_array)
        
        # Make predictions
        predictions = model.predict(features_array)
        
        # Format response
        results = []
        for i, pred in enumerate(predictions):
            confidence = "high" if requests[i].total_events > 100 else "medium" if requests[i].total_events > 50 else "low"
            results.append({
                "predicted_users": float(pred),
                "confidence": confidence,
                "request_id": i
            })
        
        logger.info(f"Batch prediction completed: {len(results)} predictions")
        return {"predictions": results}
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/docs")
async def get_docs():
    """Get API documentation"""
    return {
        "message": "API documentation available at /docs",
        "endpoints": [
            "GET / - Root endpoint",
            "GET /health - Health check",
            "GET /models - List available models",
            "POST /predict - Single prediction",
            "POST /batch-predict - Batch predictions"
        ],
        "varOcg": varOcg,
        "varFiltersCg": varFiltersCg
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
