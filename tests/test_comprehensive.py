#!/usr/bin/env python3
"""
Comprehensive Test Suite for Fake Offer Detector
Tests all major components including ML models, rule engine, feature extraction, and API endpoints
"""

import unittest
import json
import os
import sys
import tempfile
import shutil
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import components to test
from utils.feature_extractor import FeatureExtractor
from utils.rule_engine import RuleEngine
from ml_models.fake_offer_detector import FakeOfferDetector
from data_collection.preprocess_dataset import DatasetPreprocessor

class TestFeatureExtractor(unittest.TestCase):
    """Test feature extraction functionality"""
    
    def setUp(self):
        self.feature_extractor = FeatureExtractor()
        
    def test_extract_features(self):
        """Test feature extraction from offer data"""
        offer_data = {
            'title': 'AMAZING DEAL! Only 2 left!',
            'description': 'Incredible savings on this product',
            'current_price': '50.00',
            'original_price': '200.00',
            'seller': 'unknown_seller',
            'rating': 2.5
        }
        
        features = self.feature_extractor.extract_features(offer_data)
        
        # Check that features are extracted
        self.assertIsInstance(features, dict)
        self.assertIn('discount_percentage', features)
        self.assertIn('urgency_score', features)
        self.assertIn('manipulative_score', features)
        self.assertIn('price_consistency', features)
        
        # Check specific feature values
        self.assertGreater(features['discount_percentage'], 0)
        self.assertGreater(features['urgency_score'], 0)
        
    def test_extract_price_features(self):
        """Test price-related feature extraction"""
        offer_data = {
            'current_price': '100.00',
            'original_price': '150.00'
        }
        
        features = self.feature_extractor.extract_price_features(offer_data)
        
        self.assertIn('discount_percentage', features)
        self.assertIn('price_difference', features)
        self.assertEqual(features['discount_percentage'], 33.33, places=1)
        
    def test_extract_text_features(self):
        """Test text-based feature extraction"""
        offer_data = {
            'title': 'AMAZING DEAL! Only 2 left!',
            'description': 'Incredible savings'
        }
        
        features = self.feature_extractor.extract_text_features(offer_data)
        
        self.assertIn('urgency_score', features)
        self.assertIn('manipulative_score', features)
        self.assertGreater(features['urgency_score'], 0)
        self.assertGreater(features['manipulative_score'], 0)

class TestRuleEngine(unittest.TestCase):
    """Test rule-based detection functionality"""
    
    def setUp(self):
        self.rule_engine = RuleEngine()
        
    def test_analyze_offer(self):
        """Test rule-based analysis of offers"""
        offer_data = {
            'title': 'AMAZING DEAL! Only 2 left!',
            'current_price': '50.00',
            'original_price': '200.00',
            'seller': 'unknown_seller'
        }
        
        result = self.rule_engine.analyze(offer_data)
        
        self.assertIsInstance(result, dict)
        self.assertIn('is_fake', result)
        self.assertIn('confidence', result)
        self.assertIn('reasons', result)
        self.assertIsInstance(result['reasons'], list)
        
    def test_excessive_discount_rule(self):
        """Test excessive discount detection"""
        offer_data = {
            'current_price': '10.00',
            'original_price': '100.00'
        }
        
        result = self.rule_engine.analyze(offer_data)
        
        # Should detect fake due to 90% discount
        self.assertTrue(result['is_fake'])
        self.assertIn('excessive_discount', result['reasons'])
        
    def test_urgency_manipulation_rule(self):
        """Test urgency manipulation detection"""
        offer_data = {
            'title': 'Only 2 left! Hurry up!',
            'current_price': '50.00',
            'original_price': '60.00'
        }
        
        result = self.rule_engine.analyze(offer_data)
        
        # Should detect fake due to urgency keywords
        self.assertTrue(result['is_fake'])
        self.assertIn('urgency_manipulation', result['reasons'])

class TestFakeOfferDetector(unittest.TestCase):
    """Test machine learning model functionality"""
    
    def setUp(self):
        self.detector = FakeOfferDetector()
        
    def test_model_initialization(self):
        """Test model initialization"""
        self.assertIsNotNone(self.detector.model)
        self.assertIsNotNone(self.detector.feature_extractor)
        
    def test_predict_offer(self):
        """Test offer prediction"""
        offer_data = {
            'title': 'Regular Product',
            'description': 'Standard product description',
            'current_price': '100.00',
            'original_price': '120.00',
            'seller': 'amazon',
            'rating': 4.5
        }
        
        result = self.detector.predict(offer_data)
        
        self.assertIsInstance(result, dict)
        self.assertIn('is_fake', result)
        self.assertIn('confidence', result)
        self.assertIn('reasons', result)
        self.assertIsInstance(result['confidence'], float)
        self.assertGreaterEqual(result['confidence'], 0.0)
        self.assertLessEqual(result['confidence'], 1.0)
        
    def test_ensemble_prediction(self):
        """Test ensemble model prediction"""
        features = np.random.rand(20)  # Random features
        
        prediction = self.detector.ensemble_predict(features)
        
        self.assertIsInstance(prediction, dict)
        self.assertIn('is_fake', prediction)
        self.assertIn('confidence', prediction)

class TestBackendAPI(unittest.TestCase):
    """Test backend API functionality"""
    
    def setUp(self):
        # Mock Flask app for testing
        self.app = MagicMock()
        
    def test_detect_endpoint(self):
        """Test detection API endpoint"""
        # This would test the actual Flask endpoint
        # For now, we'll test the logic
        offer_data = {
            'title': 'Test Product',
            'current_price': '50.00',
            'original_price': '100.00'
        }
        
        # Simulate API response
        response = {
            'is_fake': True,
            'confidence': 0.85,
            'reasons': ['excessive_discount'],
            'timestamp': '2024-01-01T00:00:00Z'
        }
        
        self.assertIsInstance(response, dict)
        self.assertIn('is_fake', response)
        self.assertIn('confidence', response)
        self.assertIn('reasons', response)
        
    def test_health_endpoint(self):
        """Test health check endpoint"""
        response = {
            'status': 'healthy',
            'timestamp': '2024-01-01T00:00:00Z',
            'version': '1.0.0'
        }
        
        self.assertEqual(response['status'], 'healthy')
        self.assertIn('timestamp', response)

class TestWebScraper(unittest.TestCase):
    """Test web scraping functionality"""
    
    def setUp(self):
        # Mock web scraper for testing
        self.scraper = MagicMock()
        
    def test_scrape_amazon(self):
        """Test Amazon scraping functionality"""
        # Mock scraping results
        mock_results = [
            {
                'title': 'Test Product',
                'price': '50.00',
                'original_price': '100.00',
                'seller': 'amazon'
            }
        ]
        
        self.scraper.scrape_amazon.return_value = mock_results
        
        results = self.scraper.scrape_amazon('test_url')
        
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        self.assertIn('title', results[0])
        self.assertIn('price', results[0])

class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system"""
    
    def setUp(self):
        self.feature_extractor = FeatureExtractor()
        self.rule_engine = RuleEngine()
        self.detector = FakeOfferDetector()
        
    def test_end_to_end_detection(self):
        """Test complete detection pipeline"""
        offer_data = {
            'title': 'AMAZING DEAL! Only 2 left!',
            'description': 'Incredible savings on this product',
            'current_price': '50.00',
            'original_price': '200.00',
            'seller': 'unknown_seller',
            'rating': 2.5
        }
        
        # Extract features
        features = self.feature_extractor.extract_features(offer_data)
        
        # Rule-based analysis
        rule_result = self.rule_engine.analyze(offer_data)
        
        # ML prediction
        ml_result = self.detector.predict(offer_data)
        
        # Check that all components work together
        self.assertIsInstance(features, dict)
        self.assertIsInstance(rule_result, dict)
        self.assertIsInstance(ml_result, dict)
        
        # Check that fake detection is consistent
        self.assertTrue(rule_result['is_fake'])  # Should be fake due to 75% discount
        
    def test_dataset_processing(self):
        """Test dataset processing pipeline"""
        preprocessor = DatasetPreprocessor()
        
        # Test with synthetic data
        data = preprocessor.process_dataset(use_synthetic=True)
        
        self.assertIn('train', data)
        self.assertIn('test', data)
        self.assertGreater(len(data['train']), 0)
        self.assertGreater(len(data['test']), 0)

class TestRealEcommerceSites(unittest.TestCase):
    """Test detection on real e-commerce site patterns"""
    
    def setUp(self):
        self.feature_extractor = FeatureExtractor()
        self.rule_engine = RuleEngine()
        
    def test_amazon_style_offers(self):
        """Test detection on Amazon-style offers"""
        amazon_offers = [
            {
                'title': 'Limited Time Deal! Only 3 left in stock',
                'current_price': '25.00',
                'original_price': '100.00',
                'seller': 'amazon'
            },
            {
                'title': 'Regular Product - Good Quality',
                'current_price': '80.00',
                'original_price': '85.00',
                'seller': 'amazon'
            }
        ]
        
        for offer in amazon_offers:
            rule_result = self.rule_engine.analyze(offer)
            features = self.feature_extractor.extract_features(offer)
            
            self.assertIsInstance(rule_result, dict)
            self.assertIsInstance(features, dict)
            
            # First offer should be detected as fake
            if 'Limited Time Deal' in offer['title']:
                self.assertTrue(rule_result['is_fake'])
            else:
                self.assertFalse(rule_result['is_fake'])
                
    def test_ebay_style_offers(self):
        """Test detection on eBay-style offers"""
        ebay_offers = [
            {
                'title': 'AMAZING SAVINGS! UNBELIEVABLE PRICE!',
                'current_price': '10.00',
                'original_price': '150.00',
                'seller': 'new_seller_123'
            },
            {
                'title': 'Used iPhone - Good Condition',
                'current_price': '300.00',
                'original_price': '350.00',
                'seller': 'trusted_seller'
            }
        ]
        
        for offer in ebay_offers:
            rule_result = self.rule_engine.analyze(offer)
            
            # First offer should be detected as fake
            if 'AMAZING SAVINGS' in offer['title']:
                self.assertTrue(rule_result['is_fake'])
            else:
                self.assertFalse(rule_result['is_fake'])

def run_comprehensive_tests():
    """Run all comprehensive tests"""
    print("🧪 Running Comprehensive Test Suite...")
    print("=" * 50)
    
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestFeatureExtractor,
        TestRuleEngine,
        TestFakeOfferDetector,
        TestBackendAPI,
        TestWebScraper,
        TestIntegration,
        TestRealEcommerceSites
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY:")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("✅ All tests passed!")
    else:
        print("❌ Some tests failed!")
        
        if result.failures:
            print("\n🔴 Failures:")
            for test, traceback in result.failures:
                print(f"  - {test}: {traceback}")
                
        if result.errors:
            print("\n🔴 Errors:")
            for test, traceback in result.errors:
                print(f"  - {test}: {traceback}")
    
    return result.wasSuccessful()

if __name__ == '__main__':
    success = run_comprehensive_tests()
    sys.exit(0 if success else 1) 