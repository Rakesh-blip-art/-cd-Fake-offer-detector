import pandas as pd
import numpy as np
import joblib
import os
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any
import logging

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Add parent directory to path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.feature_extractor import FeatureExtractor

logger = logging.getLogger(__name__)

class FakeOfferDetector:
    """
    Machine learning model for fake offer detection using ensemble methods
    """
    
    def __init__(self, model_path: str = 'ml_models/fake_offer_model.pkl'):
        self.model_path = model_path
        self.feature_extractor = FeatureExtractor()
        self.scaler = StandardScaler()
        self.models = {}
        self.is_trained = False
        
    def load_or_train_model(self, force_retrain: bool = False) -> bool:
        """
        Load existing model or train new one
        """
        if not force_retrain and os.path.exists(self.model_path):
            try:
                self.load_model()
                logger.info("Loaded existing model successfully")
                return True
            except Exception as e:
                logger.warning(f"Failed to load existing model: {e}")
        
        # Train new model
        logger.info("Training new model...")
        return self.train_model()
    
    def train_model(self) -> bool:
        """
        Train the ensemble model
        """
        try:
            # Load training data
            training_data = self.load_training_data()
            if training_data.empty:
                logger.error("No training data available")
                return False
            
            # Prepare features and labels
            X, y = self.prepare_training_data(training_data)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Initialize models (excluding SVM for faster training)
            self.models = {
                'random_forest': RandomForestClassifier(
                    n_estimators=100, 
                    max_depth=10, 
                    random_state=42
                ),
                'gradient_boosting': GradientBoostingClassifier(
                    n_estimators=100, 
                    max_depth=5, 
                    random_state=42
                ),
                'logistic_regression': LogisticRegression(
                    max_iter=1000, 
                    random_state=42
                )
            }
            
            # Train each model
            model_scores = {}
            for name, model in self.models.items():
                logger.info(f"Training {name}...")
                model.fit(X_train_scaled, y_train)
                
                # Evaluate
                y_pred = model.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                model_scores[name] = accuracy
                
                logger.info(f"{name} accuracy: {accuracy:.4f}")
            
            # Save model
            self.save_model()
            self.is_trained = True
            
            logger.info("Model training completed successfully")
            logger.info(f"Model scores: {model_scores}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            return False
    
    def load_training_data(self) -> pd.DataFrame:
        """
        Load training data from processed dataset
        """
        try:
            # Try to load from processed data
            training_file = 'data/training_data.json'
            if os.path.exists(training_file):
                with open(training_file, 'r') as f:
                    data = json.load(f)
                return pd.DataFrame(data)
            
            # Fallback to synthetic data
            logger.warning("No processed training data found, generating synthetic data")
            return self.generate_training_data()
            
        except Exception as e:
            logger.error(f"Error loading training data: {e}")
            return pd.DataFrame()
    
    def generate_training_data(self, num_samples: int = 1000) -> pd.DataFrame:
        """
        Generate synthetic training data
        """
        logger.info(f"Generating {num_samples} synthetic training samples...")
        
        synthetic_data = []
        
        for i in range(num_samples):
            # Generate fake offers (70% of data)
            is_fake = np.random.random() < 0.7
            
            if is_fake:
                # Fake offer characteristics
                current_price = np.random.uniform(10, 100)
                original_price = current_price * np.random.uniform(3, 10)  # High markup
                discount = ((original_price - current_price) / original_price) * 100
                
                title = np.random.choice([
                    f"AMAZING DEAL! Only {np.random.randint(1, 5)} left!",
                    f"INCREDIBLE SAVINGS! Limited time offer!",
                    f"UNBELIEVABLE PRICE! Hurry up!",
                    f"SHOCKING DISCOUNT! Don't miss out!"
                ])
                
                seller = np.random.choice(['unknown_seller', 'new_vendor', 'unverified_store'])
                rating = np.random.uniform(1.0, 3.0)
                
            else:
                # Genuine offer characteristics
                current_price = np.random.uniform(50, 500)
                original_price = current_price * np.random.uniform(1.1, 1.5)  # Reasonable markup
                discount = ((original_price - current_price) / original_price) * 100
                
                title = np.random.choice([
                    f"Regular Product {i}",
                    f"Quality Item {i}",
                    f"Standard Product {i}",
                    f"Normal Offer {i}"
                ])
                
                seller = np.random.choice(['amazon', 'walmart', 'target', 'bestbuy'])
                rating = np.random.uniform(3.5, 5.0)
            
            # Create offer data
            offer_data = {
                'title': title,
                'description': f'Description for {title}',
                'current_price': current_price,
                'original_price': original_price,
                'seller': seller,
                'rating': rating,
                'category': 'electronics',
                'brand': 'generic'
            }
            
            # Extract features
            features = self.feature_extractor.extract_features(offer_data)
            features['is_fake'] = is_fake
            
            synthetic_data.append(features)
        
        df = pd.DataFrame(synthetic_data)
        logger.info(f"Generated {len(df)} synthetic samples ({df['is_fake'].sum()} fake)")
        
        return df
    
    def prepare_training_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features and labels for training
        """
        # Only use numeric columns for features
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_columns = [col for col in numeric_columns if col != 'is_fake']
        
        # If no numeric columns found, use synthetic data
        if not feature_columns:
            logger.warning("No numeric columns found, using synthetic data")
            return self.prepare_training_data(self.generate_training_data())
        
        X = df[feature_columns].values
        y = df['is_fake'].values
        
        # Handle missing values
        X = np.nan_to_num(X, nan=0.0)
        
        logger.info(f"Using {len(feature_columns)} numeric features: {feature_columns}")
        
        return X, y
    
    def predict(self, offer_data: Dict[str, Any]) -> Tuple[bool, float, List[str]]:
        """
        Predict if an offer is fake
        
        Returns:
            Tuple of (is_fake, confidence_score, reasons)
        """
        if not self.is_trained:
            logger.warning("Model not trained, attempting to load or train...")
            if not self.load_or_train_model():
                return False, 0.0, ['Model not available']
        
        try:
            # Extract features
            features = self.feature_extractor.extract_features(offer_data)
            
            # Prepare feature vector
            feature_vector = self.extract_feature_vector(features)
            
            # Make ensemble prediction
            is_fake, confidence = self.ensemble_predict(feature_vector)
            
            # Generate reasons
            reasons = self.generate_reasons(features, is_fake, confidence)
            
            return is_fake, confidence, reasons
            
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            return False, 0.0, [f'Prediction error: {str(e)}']
    
    def extract_feature_vector(self, features: Dict[str, float]) -> np.ndarray:
        """
        Extract feature vector for prediction
        """
        # Define feature order (must match training)
        feature_order = [
            'current_price', 'original_price', 'discount_percentage', 'price_ratio',
            'price_difference', 'price_consistency', 'price_history_volatility',
            'title_length', 'description_length', 'urgency_score', 'manipulative_score',
            'title_sentiment', 'description_sentiment', 'title_complexity',
            'description_complexity', 'exclamation_count', 'caps_ratio',
            'offer_duration', 'time_of_day', 'day_of_week', 'seasonal_discount_factor',
            'time_since_last_update', 'seller_reputation_score', 'seller_history_length',
            'seller_rating', 'seller_verification_status', 'seller_suspicious_score',
            'competitor_price_diff', 'market_demand', 'product_category_risk',
            'brand_recognition', 'market_volatility', 'seasonal_trend'
        ]
        
        # Create feature vector
        feature_vector = []
        for feature in feature_order:
            feature_vector.append(features.get(feature, 0.0))
        
        return np.array(feature_vector).reshape(1, -1)
    
    def ensemble_predict(self, feature_vector: np.ndarray) -> Tuple[bool, float]:
        """
        Make ensemble prediction using all models
        """
        if not self.models:
            return False, 0.0
        
        # Scale features
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        # Get predictions from all models
        predictions = []
        probabilities = []
        
        for name, model in self.models.items():
            try:
                pred = model.predict(feature_vector_scaled)[0]
                prob = model.predict_proba(feature_vector_scaled)[0]
                predictions.append(pred)
                probabilities.append(prob[1] if len(prob) > 1 else prob[0])  # Probability of fake
            except Exception as e:
                logger.warning(f"Error with {name} model: {e}")
                continue
        
        if not predictions:
            return False, 0.0
        
        # Ensemble decision (majority vote)
        is_fake = sum(predictions) > len(predictions) / 2
        
        # Average confidence
        confidence = np.mean(probabilities) if probabilities else 0.0
        
        return is_fake, confidence
    
    def generate_reasons(self, features: Dict[str, float], is_fake: bool, confidence: float) -> List[str]:
        """
        Generate human-readable reasons for the prediction
        """
        reasons = []
        
        if is_fake:
            reasons.append(f"High confidence ({confidence:.2%}) that this offer is fake")
            
            # Add specific reasons based on features
            if features.get('discount_percentage', 0) > 80:
                reasons.append(f"Excessive discount of {features['discount_percentage']:.1f}%")
            
            if features.get('urgency_score', 0) > 0.3:
                reasons.append("Contains urgency-based manipulation")
            
            if features.get('manipulative_score', 0) > 0.3:
                reasons.append("Contains manipulative marketing language")
            
            if features.get('seller_suspicious_score', 0) > 0.5:
                reasons.append("Seller has suspicious characteristics")
            
            if features.get('price_ratio', 1) < 0.2:
                reasons.append("Suspiciously low price compared to original")
        
        else:
            reasons.append(f"Low confidence ({confidence:.2%}) that this offer is fake")
            
            if features.get('seller_reputation_score', 0) > 0.7:
                reasons.append("Seller has good reputation")
            
            if features.get('discount_percentage', 0) < 30:
                reasons.append("Reasonable discount percentage")
        
        return reasons
    
    def save_model(self):
        """
        Save the trained model
        """
        try:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            
            model_data = {
                'models': self.models,
                'scaler': self.scaler,
                'is_trained': self.is_trained,
                'trained_at': datetime.now().isoformat()
            }
            
            joblib.dump(model_data, self.model_path)
            logger.info(f"Model saved to {self.model_path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
    
    def load_model(self):
        """
        Load the trained model
        """
        try:
            model_data = joblib.load(self.model_path)
            
            self.models = model_data['models']
            self.scaler = model_data['scaler']
            self.is_trained = model_data['is_trained']
            
            logger.info(f"Model loaded from {self.model_path}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def evaluate_model(self, test_data_path: str = 'data/test_data.json') -> Dict[str, float]:
        """
        Evaluate model performance
        """
        try:
            # Load test data
            if os.path.exists(test_data_path):
                with open(test_data_path, 'r') as f:
                    data = json.load(f)
                test_df = pd.DataFrame(data)
            else:
                logger.warning("No test data found, using synthetic data")
                test_df = self.generate_training_data(200)
            
            # Prepare test data
            X_test, y_test = self.prepare_training_data(test_df)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Evaluate each model
            results = {}
            
            for name, model in self.models.items():
                try:
                    y_pred = model.predict(X_test_scaled)
                    accuracy = accuracy_score(y_test, y_pred)
                    results[name] = accuracy
                except Exception as e:
                    logger.warning(f"Error evaluating {name}: {e}")
            
            # Ensemble evaluation
            ensemble_predictions = []
            for i in range(len(X_test_scaled)):
                feature_vector = X_test_scaled[i:i+1]
                is_fake, _ = self.ensemble_predict(feature_vector)
                ensemble_predictions.append(is_fake)
            
            ensemble_accuracy = accuracy_score(y_test, ensemble_predictions)
            results['ensemble'] = ensemble_accuracy
            
            logger.info(f"Model evaluation results: {results}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error evaluating model: {e}")
            return {}
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the trained model
        """
        info = {
            'is_trained': self.is_trained,
            'model_path': self.model_path,
            'models': list(self.models.keys()) if self.models else [],
            'feature_count': len(self.feature_extractor.get_default_features())
        }
        
        if self.is_trained:
            info['trained_at'] = getattr(self, 'trained_at', 'Unknown')
        
        return info 