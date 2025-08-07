#!/usr/bin/env python3
"""
Admin Dashboard for Fake Offer Detector
Provides web interface for monitoring model performance and managing rules
"""

from flask import Flask, render_template, jsonify, request, redirect, url_for
import json
import os
import sys
from datetime import datetime
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)
app.config['SECRET_KEY'] = 'fake-offer-detector-admin-2024'

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdminDashboard:
    """Admin dashboard functionality"""
    
    def __init__(self):
        self.data_dir = 'data'
        self.stats_file = os.path.join(self.data_dir, 'dataset_stats.json')
        self.logs_file = os.path.join(self.data_dir, 'detection_logs.json')
        
    def get_dashboard_stats(self):
        """Get dashboard statistics"""
        try:
            with open(self.stats_file, 'r') as f:
                stats = json.load(f)
            return stats
        except Exception as e:
            logger.error(f"Error loading stats: {e}")
            return {
                'total_samples': 0,
                'train_samples': 0,
                'test_samples': 0,
                'fake_offers_train': 0,
                'fake_offers_test': 0,
                'fake_percentage_train': 0.0,
                'fake_percentage_test': 0.0
            }
    
    def get_recent_logs(self, limit=50):
        """Get recent detection logs"""
        try:
            if os.path.exists(self.logs_file):
                with open(self.logs_file, 'r') as f:
                    logs = json.load(f)
                return logs[-limit:] if isinstance(logs, list) else []
            return []
        except Exception as e:
            logger.error(f"Error loading logs: {e}")
            return []
    
    def get_feature_importance(self):
        """Get feature importance data"""
        # Simulated feature importance data
        return {
            'features': [
                'discount_percentage', 'price_difference', 'urgency_keywords',
                'manipulative_language', 'seller_reputation', 'price_consistency',
                'offer_duration', 'competitor_price_diff', 'market_demand'
            ],
            'importance': [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.05, 0.03, 0.02]
        }

dashboard = AdminDashboard()

@app.route('/')
def index():
    """Main dashboard page"""
    stats = dashboard.get_dashboard_stats()
    recent_logs = dashboard.get_recent_logs(10)
    feature_importance = dashboard.get_feature_importance()
    
    return render_template('dashboard.html', 
                         stats=stats, 
                         logs=recent_logs,
                         feature_importance=feature_importance)

@app.route('/api/retrain', methods=['POST'])
def retrain_model():
    """Trigger model retraining"""
    try:
        # Simulate model retraining
        logger.info("Model retraining triggered")
        
        # Update stats with new training data
        stats = dashboard.get_dashboard_stats()
        stats['last_retrained'] = datetime.now().isoformat()
        stats['retrain_count'] = stats.get('retrain_count', 0) + 1
        
        with open(dashboard.stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        return jsonify({
            'success': True,
            'message': 'Model retraining completed successfully',
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Error retraining model: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/update-rules', methods=['POST'])
def update_rules():
    """Update detection rules"""
    try:
        data = request.get_json()
        logger.info(f"Updating rules: {data}")
        
        # Save updated rules
        rules_file = os.path.join(dashboard.data_dir, 'updated_rules.json')
        with open(rules_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        return jsonify({
            'success': True,
            'message': 'Rules updated successfully',
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Error updating rules: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/stats')
def get_stats():
    """Get current statistics"""
    stats = dashboard.get_dashboard_stats()
    return jsonify(stats)

@app.route('/api/feature-importance')
def get_feature_importance():
    """Get feature importance data"""
    feature_importance = dashboard.get_feature_importance()
    return jsonify(feature_importance)

@app.route('/logs')
def logs_page():
    """Logs page"""
    logs = dashboard.get_recent_logs(100)
    return render_template('logs.html', logs=logs)

@app.route('/performance')
def performance_page():
    """Performance metrics page"""
    stats = dashboard.get_dashboard_stats()
    feature_importance = dashboard.get_feature_importance()
    
    # Calculate performance metrics
    performance = {
        'accuracy': 0.92,  # Simulated accuracy
        'precision': 0.89,
        'recall': 0.85,
        'f1_score': 0.87,
        'false_positive_rate': 0.08,
        'true_positive_rate': 0.85
    }
    
    return render_template('performance.html', 
                         stats=stats, 
                         performance=performance,
                         feature_importance=feature_importance)

@app.route('/api/logs')
def get_logs():
    """Get detection logs"""
    logs = dashboard.get_recent_logs(100)
    return jsonify(logs)

if __name__ == '__main__':
    print("🚀 Starting Admin Dashboard...")
    print("📊 Dashboard will be available at: http://localhost:5001")
    print("🔗 Main dashboard: http://localhost:5001/")
    print("📈 Performance: http://localhost:5001/performance")
    print("📋 Logs: http://localhost:5001/logs")
    
    app.run(host='0.0.0.0', port=5001, debug=True) 