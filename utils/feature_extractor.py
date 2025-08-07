import re
import pandas as pd
import numpy as np
from textblob import TextBlob
from datetime import datetime, timedelta
import json
import os
from typing import Dict, Any, List

class FeatureExtractor:
    """
    Extracts various features from raw offer data for ML model input
    """
    
    def __init__(self):
        # Keywords for urgency and manipulative language
        self.urgency_keywords = [
            'only', 'left', 'stock', 'limited', 'hurry', 'last', 'chance',
            'final', 'ending', 'expiring', 'deadline', 'urgent', 'quick',
            'fast', 'immediate', 'instant', 'now', 'today', 'tonight'
        ]
        
        self.manipulative_keywords = [
            'amazing', 'incredible', 'unbelievable', 'shocking', 'stunning',
            'mind-blowing', 'revolutionary', 'breakthrough', 'exclusive',
            'secret', 'hidden', 'underground', 'insider', 'premium',
            'luxury', 'elite', 'vip', 'special', 'rare', 'unique'
        ]
        
        # Suspicious seller patterns
        self.suspicious_sellers = [
            'unknown', 'unverified', 'new_seller', 'anonymous',
            'unregistered', 'temp', 'test', 'demo'
        ]
    
    def extract_features(self, offer_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Extract all features from offer data
        """
        features = {}
        
        # Extract different types of features
        features.update(self.extract_price_features(offer_data))
        features.update(self.extract_text_features(offer_data))
        features.update(self.extract_temporal_features(offer_data))
        features.update(self.extract_seller_features(offer_data))
        features.update(self.extract_market_features(offer_data))
        
        # Normalize features
        features = self.normalize_features(features)
        
        return features
    
    def extract_price_features(self, offer_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Extract price-related features
        """
        features = {}
        
        try:
            current_price = self.extract_price(offer_data.get('current_price', '0'))
            original_price = self.extract_price(offer_data.get('original_price', '0'))
            
            if original_price > 0:
                discount_percentage = ((original_price - current_price) / original_price) * 100
                price_ratio = current_price / original_price
            else:
                discount_percentage = 0
                price_ratio = 1
            
            features.update({
                'current_price': current_price,
                'original_price': original_price,
                'discount_percentage': discount_percentage,
                'price_ratio': price_ratio,
                'price_difference': original_price - current_price,
                'price_consistency': self.calculate_price_consistency(current_price, original_price),
                'price_history_volatility': self.simulate_price_volatility(current_price)
            })
            
        except Exception as e:
            features.update(self.get_default_price_features())
        
        return features
    
    def extract_text_features(self, offer_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Extract text-based features
        """
        features = {}
        
        try:
            title = str(offer_data.get('title', '')).lower()
            description = str(offer_data.get('description', '')).lower()
            
            # Text length features
            features['title_length'] = len(title)
            features['description_length'] = len(description)
            
            # Keyword-based features
            features['urgency_score'] = self.calculate_keyword_score(title, self.urgency_keywords)
            features['manipulative_score'] = self.calculate_keyword_score(title, self.manipulative_keywords)
            
            # Sentiment analysis
            features['title_sentiment'] = self.analyze_sentiment(title)
            features['description_sentiment'] = self.analyze_sentiment(description)
            
            # Text complexity
            features['title_complexity'] = self.calculate_text_complexity(title)
            features['description_complexity'] = self.calculate_text_complexity(description)
            
            # Exclamation marks and caps
            features['exclamation_count'] = title.count('!') + description.count('!')
            features['caps_ratio'] = self.calculate_caps_ratio(title + ' ' + description)
            
        except Exception as e:
            features.update(self.get_default_text_features())
        
        return features
    
    def extract_temporal_features(self, offer_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Extract temporal features (simulated for now)
        """
        features = {}
        
        try:
            # Simulate temporal features
            current_time = datetime.now()
            
            features.update({
                'offer_duration': self.simulate_offer_duration(),
                'time_of_day': current_time.hour / 24.0,  # Normalized to 0-1
                'day_of_week': current_time.weekday() / 6.0,  # Normalized to 0-1
                'seasonal_discount_factor': self.calculate_seasonal_factor(current_time),
                'time_since_last_update': self.simulate_time_since_update()
            })
            
        except Exception as e:
            features.update(self.get_default_temporal_features())
        
        return features
    
    def extract_seller_features(self, offer_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Extract seller-related features
        """
        features = {}
        
        try:
            seller = str(offer_data.get('seller', '')).lower()
            
            features.update({
                'seller_reputation_score': self.calculate_seller_reputation(seller),
                'seller_history_length': self.simulate_seller_history(seller),
                'seller_rating': float(offer_data.get('rating', 0)) if offer_data.get('rating') else 0,
                'seller_verification_status': self.check_seller_verification(seller),
                'seller_suspicious_score': self.calculate_seller_suspicious_score(seller)
            })
            
        except Exception as e:
            features.update(self.get_default_seller_features())
        
        return features
    
    def extract_market_features(self, offer_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Extract market context features
        """
        features = {}
        
        try:
            features.update({
                'competitor_price_diff': self.simulate_competitor_price_difference(),
                'market_demand': self.simulate_market_demand(),
                'product_category_risk': self.calculate_category_risk(offer_data.get('category', '')),
                'brand_recognition': self.calculate_brand_recognition(offer_data.get('brand', '')),
                'market_volatility': self.simulate_market_volatility(),
                'seasonal_trend': self.calculate_seasonal_trend()
            })
            
        except Exception as e:
            features.update(self.get_default_market_features())
        
        return features
    
    def extract_price(self, price_str: str) -> float:
        """
        Extract numeric price from string
        """
        if not price_str:
            return 0.0
        
        # Remove currency symbols and commas
        price_str = str(price_str).replace(',', '').replace('₹', '').replace('$', '').replace('€', '')
        
        # Extract numeric value
        match = re.search(r'[\d,]+\.?\d*', price_str)
        if match:
            try:
                return float(match.group())
            except:
                return 0.0
        return 0.0
    
    def calculate_keyword_score(self, text: str, keywords: List[str]) -> float:
        """
        Calculate score based on keyword presence
        """
        text_lower = text.lower()
        score = 0
        for keyword in keywords:
            if keyword in text_lower:
                score += 1
        return score / len(keywords) if keywords else 0
    
    def analyze_sentiment(self, text: str) -> float:
        """
        Analyze sentiment of text
        """
        try:
            blob = TextBlob(text)
            return blob.sentiment.polarity
        except:
            return 0.0
    
    def calculate_text_complexity(self, text: str) -> float:
        """
        Calculate text complexity score
        """
        if not text:
            return 0.0
        
        words = text.split()
        if not words:
            return 0.0
        
        # Simple complexity based on word length and variety
        avg_word_length = sum(len(word) for word in words) / len(words)
        unique_words = len(set(words))
        complexity = (avg_word_length * unique_words) / len(words)
        
        return min(complexity / 10.0, 1.0)  # Normalize to 0-1
    
    def calculate_caps_ratio(self, text: str) -> float:
        """
        Calculate ratio of capital letters
        """
        if not text:
            return 0.0
        
        caps_count = sum(1 for char in text if char.isupper())
        return caps_count / len(text) if text else 0.0
    
    def calculate_price_consistency(self, current_price: float, original_price: float) -> float:
        """
        Calculate price consistency score
        """
        if original_price <= 0:
            return 0.0
        
        # Simulate price consistency based on typical e-commerce patterns
        typical_markup = 1.2  # 20% typical markup
        expected_price = original_price / typical_markup
        consistency = 1.0 - abs(current_price - expected_price) / expected_price
        return max(0.0, min(1.0, consistency))
    
    def simulate_price_volatility(self, price: float) -> float:
        """
        Simulate price volatility score
        """
        # Simulate based on price range
        if price < 100:
            return 0.3  # Low volatility for cheap items
        elif price < 500:
            return 0.5  # Medium volatility
        else:
            return 0.7  # High volatility for expensive items
    
    def simulate_offer_duration(self) -> float:
        """
        Simulate offer duration (normalized 0-1)
        """
        # Simulate typical offer durations
        durations = [1, 3, 7, 14, 30]  # days
        return np.random.choice(durations) / 30.0
    
    def calculate_seasonal_factor(self, current_time: datetime) -> float:
        """
        Calculate seasonal discount factor
        """
        month = current_time.month
        
        # Seasonal patterns (holiday seasons, etc.)
        if month in [11, 12]:  # November-December (holiday season)
            return 0.8
        elif month in [6, 7]:  # Summer sales
            return 0.6
        else:
            return 0.4
    
    def simulate_time_since_update(self) -> float:
        """
        Simulate time since last update (normalized 0-1)
        """
        return np.random.uniform(0, 1)
    
    def calculate_seller_reputation(self, seller: str) -> float:
        """
        Calculate seller reputation score
        """
        if not seller:
            return 0.0
        
        # Check for suspicious patterns
        for suspicious in self.suspicious_sellers:
            if suspicious in seller.lower():
                return 0.1
        
        # Simulate reputation based on seller name
        if 'amazon' in seller.lower():
            return 0.9
        elif 'walmart' in seller.lower() or 'target' in seller.lower():
            return 0.8
        else:
            return np.random.uniform(0.3, 0.7)
    
    def simulate_seller_history(self, seller: str) -> float:
        """
        Simulate seller history length (normalized 0-1)
        """
        if not seller:
            return 0.0
        
        # Simulate based on seller type
        if 'amazon' in seller.lower():
            return 1.0
        elif 'walmart' in seller.lower():
            return 0.9
        else:
            return np.random.uniform(0.1, 0.8)
    
    def check_seller_verification(self, seller: str) -> float:
        """
        Check seller verification status
        """
        if not seller:
            return 0.0
        
        # Simulate verification status
        if 'amazon' in seller.lower() or 'walmart' in seller.lower():
            return 1.0
        else:
            return np.random.choice([0.0, 0.5, 1.0], p=[0.3, 0.4, 0.3])
    
    def calculate_seller_suspicious_score(self, seller: str) -> float:
        """
        Calculate seller suspicious score
        """
        if not seller:
            return 1.0
        
        score = 0
        for suspicious in self.suspicious_sellers:
            if suspicious in seller.lower():
                score += 1
        
        return min(score / len(self.suspicious_sellers), 1.0)
    
    def simulate_competitor_price_difference(self) -> float:
        """
        Simulate competitor price difference
        """
        return np.random.uniform(-0.3, 0.3)  # -30% to +30%
    
    def simulate_market_demand(self) -> float:
        """
        Simulate market demand (normalized 0-1)
        """
        return np.random.uniform(0.2, 0.9)
    
    def calculate_category_risk(self, category: str) -> float:
        """
        Calculate category risk score
        """
        if not category:
            return 0.5
        
        high_risk_categories = ['electronics', 'jewelry', 'watches', 'designer']
        low_risk_categories = ['books', 'groceries', 'home']
        
        category_lower = category.lower()
        
        if any(risk in category_lower for risk in high_risk_categories):
            return 0.8
        elif any(safe in category_lower for safe in low_risk_categories):
            return 0.2
        else:
            return 0.5
    
    def calculate_brand_recognition(self, brand: str) -> float:
        """
        Calculate brand recognition score
        """
        if not brand:
            return 0.0
        
        well_known_brands = ['apple', 'samsung', 'nike', 'adidas', 'sony', 'lg']
        brand_lower = brand.lower()
        
        if any(known in brand_lower for known in well_known_brands):
            return 0.9
        else:
            return np.random.uniform(0.1, 0.6)
    
    def simulate_market_volatility(self) -> float:
        """
        Simulate market volatility
        """
        return np.random.uniform(0.1, 0.8)
    
    def calculate_seasonal_trend(self) -> float:
        """
        Calculate seasonal trend factor
        """
        current_month = datetime.now().month
        
        # Seasonal trends
        if current_month in [11, 12]:  # Holiday season
            return 0.9
        elif current_month in [6, 7]:  # Summer sales
            return 0.7
        else:
            return 0.4
    
    def normalize_features(self, features: Dict[str, float]) -> Dict[str, float]:
        """
        Normalize features to 0-1 range
        """
        normalized = {}
        
        for key, value in features.items():
            if isinstance(value, (int, float)):
                # Apply min-max normalization for most features
                if key in ['current_price', 'original_price', 'price_difference']:
                    # Keep price features as is (they have meaningful scales)
                    normalized[key] = value
                else:
                    # Normalize other features to 0-1
                    normalized[key] = max(0.0, min(1.0, value))
            else:
                normalized[key] = 0.0
        
        return normalized
    
    def get_default_features(self) -> Dict[str, float]:
        """
        Get default feature values
        """
        return {
            'current_price': 0.0,
            'original_price': 0.0,
            'discount_percentage': 0.0,
            'price_ratio': 1.0,
            'price_difference': 0.0,
            'price_consistency': 0.5,
            'price_history_volatility': 0.5,
            'title_length': 0.0,
            'description_length': 0.0,
            'urgency_score': 0.0,
            'manipulative_score': 0.0,
            'title_sentiment': 0.0,
            'description_sentiment': 0.0,
            'title_complexity': 0.0,
            'description_complexity': 0.0,
            'exclamation_count': 0.0,
            'caps_ratio': 0.0,
            'offer_duration': 0.5,
            'time_of_day': 0.5,
            'day_of_week': 0.5,
            'seasonal_discount_factor': 0.5,
            'time_since_last_update': 0.5,
            'seller_reputation_score': 0.5,
            'seller_history_length': 0.5,
            'seller_rating': 0.0,
            'seller_verification_status': 0.5,
            'seller_suspicious_score': 0.5,
            'competitor_price_diff': 0.0,
            'market_demand': 0.5,
            'product_category_risk': 0.5,
            'brand_recognition': 0.5,
            'market_volatility': 0.5,
            'seasonal_trend': 0.5
        }
    
    def get_default_price_features(self) -> Dict[str, float]:
        """Get default price features"""
        return {
            'current_price': 0.0,
            'original_price': 0.0,
            'discount_percentage': 0.0,
            'price_ratio': 1.0,
            'price_difference': 0.0,
            'price_consistency': 0.5,
            'price_history_volatility': 0.5
        }
    
    def get_default_text_features(self) -> Dict[str, float]:
        """Get default text features"""
        return {
            'title_length': 0.0,
            'description_length': 0.0,
            'urgency_score': 0.0,
            'manipulative_score': 0.0,
            'title_sentiment': 0.0,
            'description_sentiment': 0.0,
            'title_complexity': 0.0,
            'description_complexity': 0.0,
            'exclamation_count': 0.0,
            'caps_ratio': 0.0
        }
    
    def get_default_temporal_features(self) -> Dict[str, float]:
        """Get default temporal features"""
        return {
            'offer_duration': 0.5,
            'time_of_day': 0.5,
            'day_of_week': 0.5,
            'seasonal_discount_factor': 0.5,
            'time_since_last_update': 0.5
        }
    
    def get_default_seller_features(self) -> Dict[str, float]:
        """Get default seller features"""
        return {
            'seller_reputation_score': 0.5,
            'seller_history_length': 0.5,
            'seller_rating': 0.0,
            'seller_verification_status': 0.5,
            'seller_suspicious_score': 0.5
        }
    
    def get_default_market_features(self) -> Dict[str, float]:
        """Get default market features"""
        return {
            'competitor_price_diff': 0.0,
            'market_demand': 0.5,
            'product_category_risk': 0.5,
            'brand_recognition': 0.5,
            'market_volatility': 0.5,
            'seasonal_trend': 0.5
        } 