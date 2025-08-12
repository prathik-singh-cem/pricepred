"""
ML Service module for T-Mobile Installation Cost Prediction API
Handles model loading and prediction logic.
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List
import logging
from datetime import datetime
import traceback
from fastapi import HTTPException

from .models import PredictionRequest, PredictionResponse, PredictionBreakdown, ConfidenceLevel
from .config import settings

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.DEBUG,  # 👈 Set this to DEBUG to see debug logs
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

class MLService:
    """Handles ML model loading and prediction operations."""
    
    def __init__(self):
        self.models: Dict[str, Dict[str, Any]] = {}
        self.is_initialized = False
        self.model_dir = settings.MODEL_DIR
        
    async def initialize(self):
        """Initialize ML models for all solution types."""
        try:
            logger.info("Initializing ML models...")
            
            # Load default models (for D-RAN, Ericsson DOT, etc.)
            await self._load_model_set("default", "model_rf.pkl", "model_xgb.pkl", "model_features.pkl")
            
            # Load DAS-specific models
            await self._load_model_set("das", "das_model_rf.pkl", "das_model_xgb.pkl", "das_model_features.pkl")
            
            self.is_initialized = True
            logger.info("ML models initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize ML models: {e}")
            raise
    
    async def _load_model_set(self, model_type: str, rf_file: str, xgb_file: str, features_file: str):
        """Load a set of models (RF, XGBoost, and features)."""
        try:
            rf_path = os.path.join(self.model_dir, rf_file)
            xgb_path = os.path.join(self.model_dir, xgb_file)
            features_path = os.path.join(self.model_dir, features_file)
            
            # Load models using joblib (same as main Streamlit app)
            rf_model = joblib.load(rf_path)
            xgb_model = joblib.load(xgb_path)
            model_features = joblib.load(features_path)
            
            self.models[model_type] = {
                'rf_model': rf_model,
                'xgb_model': xgb_model,
                'features': model_features
            }
            
            logger.info(f"Loaded {model_type} models successfully")
            
        except Exception as e:
            logger.error(f"Failed to load {model_type} models: {e}")
            raise
    
    def is_ready(self) -> bool:
        """Check if ML service is ready to make predictions."""
        return self.is_initialized and len(self.models) > 0 #updated from here
    

    # Inside your MLService class:
    async def predict(self, request: PredictionRequest) -> PredictionResponse:
        #body = await request.json()
        body = request.dict()
        logger.info(f"Incoming JSON: {request.dict()}")
        try:
            if not self.is_ready():
                raise RuntimeError("ML service is not ready")

            # Extract features for full (non-shared) prediction
            ml_features = self._extract_ml_features(request)
            solution_type = request.installation.solutionType.value.lower()
            model_key = "das" if solution_type == "das" else "default"

            if model_key not in self.models:
                raise ValueError(f"No models available for solution type: {solution_type}")

            models = self.models[model_key]

            # Build input for standard prediction
            input_df = self._prepare_input_dataframe(ml_features, request)
            input_encoded = pd.get_dummies(input_df, columns=['Solution', 'type_of_venue'])
            input_aligned = input_encoded.reindex(columns=models['features'], fill_value=0)

            rf_pred = models['rf_model'].predict(input_aligned)[0]
            xgb_pred = models['xgb_model'].predict(input_aligned)[0]

            if solution_type == "das":
                final_prediction = rf_pred * 0.8 + xgb_pred * 0.2
            else:
                final_prediction = (rf_pred + xgb_pred) / 2

            confidence = self._calculate_confidence(rf_pred, xgb_pred)

            #updated

            shared_prediction = None
            shared_cost = None
            final_prediction_tmo = None

            # Extract shared equipment items and adjust quantities
            # Build shared_equipment with adjustments
            shared_equipment = []
            for item in request.equipment:
                if hasattr(item, 'shared') and item.shared:
                    adjusted_qty = item.qty / item.numberOfOtherOperators
                    item_copy = item.copy(update={'qty': adjusted_qty})
                else:
                    item_copy = item
                shared_equipment.append(item_copy)

            if any(hasattr(item, 'shared') and item.shared for item in request.equipment):
                shared_request = PredictionRequest(
                    name=request.name,
                    origin=request.origin,
                    equipment=shared_equipment,
                    installation=request.installation
                )

                shared_features = self._extract_ml_features(shared_request)
                shared_input_df = self._prepare_input_dataframe(shared_features, shared_request)
                shared_input_encoded = pd.get_dummies(shared_input_df, columns=['Solution', 'type_of_venue'])
                shared_input_aligned = shared_input_encoded.reindex(columns=models['features'], fill_value=0)

                shared_rf_pred = models['rf_model'].predict(shared_input_aligned)[0]
                shared_xgb_pred = models['xgb_model'].predict(shared_input_aligned)[0]

                if solution_type == "das":
                    final_prediction_tmo = shared_rf_pred * 0.8 + shared_xgb_pred * 0.2
                else:
                    final_prediction_tmo = (shared_rf_pred + shared_xgb_pred) / 2

                shared_cost = final_prediction - final_prediction_tmo

                # if shared_cost<0:
                #     shared_rf_pred = shared_rf_pred*1.03
                #     shared_xgb_pred = shared_xgb_pred*1.03
                #     final_prediction = final_prediction*1.03


                #     #final_prediction_tmo = final_prediction_tmo*1.1
                #     shared_cost = final_prediction - final_prediction_tmo


                # logger.debug("Original encoded features: %s", input_aligned.iloc[0].to_dict())
                # logger.debug("Shared encoded features: %s", shared_input_aligned.iloc[0].to_dict())
                # logger.debug("Original preds: rf=%s, xgb=%s, final=%s", rf_pred, xgb_pred, final_prediction)
                # logger.debug("Shared preds: rf=%s, xgb=%s, final_tmo=%s", shared_rf_pred, shared_xgb_pred, final_prediction_tmo)

                # Log feature importances
                rf_importances = models['rf_model'].feature_importances_
                xgb_importances = models['xgb_model'].feature_importances_
                features = models['features']  # This is already loaded from model_features.pkl

                logger.debug("==== Feature Importances ====")
                for feat, rf_imp, xgb_imp in zip(features, rf_importances, xgb_importances):
                    logger.debug(f"{feat:30} | RF: {rf_imp:.5f} | XGB: {xgb_imp:.5f}")






            # ---------- Final Response ----------
            response = PredictionResponse(
                success=True,
                prediction=round(final_prediction, 2),
                confidence=confidence,
                breakdown=PredictionBreakdown(
                    randomForest=round(rf_pred, 2),
                    xgboost=round(xgb_pred, 2)
                ),
                final_prediction_tmo=round(final_prediction_tmo, 2) if final_prediction_tmo else None,
                shared_cost=round(shared_cost, 2) if shared_cost else None,
                timestamp=datetime.utcnow()
            )

            logger.info(f"Prediction completed: {final_prediction} | Shared: {final_prediction_tmo}")
            # Debugging / inspection
            # self.logger.debug("Original encoded features: %s", input_aligned.iloc[0].to_dict())
            # self.logger.debug("Shared encoded features:   %s", shared_input_aligned.iloc[0].to_dict())
            # self.logger.debug("Original preds: rf=%s, xgb=%s, final=%s", rf_pred, xgb_pred, final_prediction)
            # self.logger.debug("Shared preds:   rf=%s, xgb=%s, final_tmo=%s", shared_rf_pred, shared_xgb_pred, final_prediction_tmo)
            return response

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            traceback.print_exc()  # ✅ This prints the full error trace to the console
            #logger.exception("Prediction failed")  # full traceback to log
            # Return the error detail so you can see it in the HTTP response during debugging
            #raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
            raise




    def _extract_ml_features(self, request: PredictionRequest) -> Dict[str, float]:
        """Extract ML features from equipment list (similar to Streamlit app logic)."""
        features = {
            'Antenna Counts': 0,
            'Coax Length': 0,
            'Splitter Counts': 0,
            'Jumper Counts': 0,
            'Connector Counts': 0,
            "MPROU's": 0,
            'Fiber Length': 0,
            'iBiU / POI Count': 0,
            'oDU / oEU Count': 0
        }
        
        for equipment in request.equipment:
            equipment_type = equipment.type.lower()
            description = equipment.description.lower()
            qty = equipment.qty
            
            # Map equipment to features based on type and description
            if 'antenna' in equipment_type or 'antenna' in description:
                features['Antenna Counts'] += qty
            elif 'coax' in equipment_type or 'coax' in description or 'coaxial' in description:
                features['Coax Length'] += qty
            elif 'splitter' in equipment_type or 'splitter' in description:
                features['Splitter Counts'] += qty
            elif 'jumper' in equipment_type or 'jumper' in description:
                features['Jumper Counts'] += qty
            elif 'connector' in equipment_type or 'connector' in description:
                features['Connector Counts'] += qty
            elif 'mprou' in description or 'mpr' in description:
                features["MPROU's"] += qty
            elif 'fiber' in equipment_type or 'fiber' in description or 'fibre' in description:
                features['Fiber Length'] += qty
            elif 'ibiu' in description or 'poi' in description:
                features['iBiU / POI Count'] += qty
            elif 'odu' in description or 'oeu' in description:
                features['oDU / oEU Count'] += qty
        
        return features
    
    def _prepare_input_dataframe(self, ml_features: Dict[str, float], request: PredictionRequest) -> pd.DataFrame:
        """Prepare input dataframe for model prediction."""
        # Create dataframe with ML features
        input_data = ml_features.copy()
        
        # Add installation parameters
        input_data.update({
            'Coverage Area (sqft)': request.installation.totalCoverageArea,
            'Floor Counts': request.installation.numberOfFloors,
            'Building Counts': request.installation.numberOfBuildings,
            'Average_Sqft': request.installation.totalCoverageArea,
            'Solution': request.installation.solutionType.value,
            'type_of_venue': request.installation.venueType.value
        })
        
        # Create dataframe
        df = pd.DataFrame([input_data])
        
        # Ensure all required columns are present
        required_cols = [
            'Coverage Area (sqft)', 'Floor Counts', 'Building Counts',
            'Average_Sqft', 'Solution', 'Antenna Counts', 'Coax Length',
            'Splitter Counts', 'Jumper Counts', 'Connector Counts', "MPROU's",
            'Fiber Length', 'iBiU / POI Count', 'oDU / oEU Count', 'type_of_venue'
        ]
        
        for col in required_cols:
            if col not in df.columns:
                df[col] = 0
        
        return df[required_cols]
    
    def _calculate_confidence(self, rf_prediction: float, xgb_prediction: float) -> ConfidenceLevel:
        """
        Calculate confidence level based on agreement between models.
        
        Args:
            rf_prediction: Random Forest prediction
            xgb_prediction: XGBoost prediction
            
        Returns:
            ConfidenceLevel: Confidence level enum
        """
        # Calculate percentage difference between predictions
        avg_prediction = (rf_prediction + xgb_prediction) / 2
        if avg_prediction == 0:
            return ConfidenceLevel.LOW
        
        percentage_diff = abs(rf_prediction - xgb_prediction) / avg_prediction * 100
        
        if percentage_diff <= 10:
            return ConfidenceLevel.HIGH
        elif percentage_diff <= 25:
            return ConfidenceLevel.MEDIUM
        else:
            return ConfidenceLevel.LOW
