from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import logging
import os
from datetime import datetime
from typing import Dict, Any, List

# Add parent directory to path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.feature_extractor import FeatureExtractor
from utils.rule_engine import RuleEngine
from ml_models.fake_offer_detector import FakeOfferDetector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Initialize components
feature_extractor = FeatureExtractor()
rule_engine = RuleEngine()
ml_detector = FakeOfferDetector()

# Statistics tracking
detection_stats = {
    'total_detections': 0,
    'fake_detections': 0,
    'genuine_detections': 0,
    'ml_predictions': 0,
    'rule_predictions': 0,
    'last_detection': None
}

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No input data provided'}), 400

    try:
        ml_is_fake, ml_confidence, ml_reasons = ml_detector.predict(data)
        rule_is_fake, rule_confidence, rule_reasons = rule_engine.analyze(data)

        final_is_fake, final_confidence, final_reasons = combine_predictions(
            ml_is_fake, ml_confidence, ml_reasons,
            rule_is_fake, rule_confidence, rule_reasons
        )

        log_detection(data, final_is_fake, final_confidence, final_reasons)
        update_stats(final_is_fake, ml_is_fake, rule_is_fake)

        return jsonify({
            'prediction': final_is_fake,
            'confidence': round(final_confidence, 2),
            'reasons': final_reasons
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detect', methods=['POST'])
def detect_fake_offer():
    # You can implement this if needed
    pass

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get detection statistics"""
    return jsonify({
        'total_detections': detection_stats['total_detections'],
        'fake_detections': detection_stats['fake_detections'],
        'genuine_detections': detection_stats['genuine_detections'],
        'ml_predictions': detection_stats['ml_predictions'],
        'rule_predictions': detection_stats['rule_predictions'],
        'last_detection': detection_stats['last_detection'],
        'model_info': ml_detector.get_model_info()
    })

def combine_predictions(ml_is_fake: bool, ml_confidence: float, ml_reasons: List[str],
                        rule_is_fake: bool, rule_confidence: float, rule_reasons: List[str]) -> tuple:
    """
    Combine ML and rule-based predictions using weighted averaging
    """
    ml_weight = 0.6
    rule_weight = 0.4

    final_confidence = (ml_confidence * ml_weight) + (rule_confidence * rule_weight)
    final_is_fake = final_confidence >= 0.6

    final_reasons = []
    if ml_is_fake:
        final_reasons.extend([f"ML: {r}" for r in ml_reasons[:2]])
    if rule_is_fake:
        final_reasons.extend([f"Rules: {r}" for r in rule_reasons[:2]])
    if not final_reasons:
        final_reasons = ['No suspicious patterns detected']

    return final_is_fake, final_confidence, final_reasons

def log_detection(offer_data: Dict[str, Any], is_fake: bool, confidence: float, reasons: List[str]):
    try:
        log_entry = {
            'offer_data': offer_data,
            'is_fake': is_fake,
            'confidence': confidence,
            'reasons': reasons,
            'timestamp': datetime.now().isoformat()
        }
        log_file = 'data/detection_logs.json'
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        logs = []
        if os.path.exists(log_file):
            try:
                with open(log_file, 'r') as f:
                    logs = json.load(f)
            except:
                logs = []

        logs.append(log_entry)
        if len(logs) > 1000:
            logs = logs[-1000:]

        with open(log_file, 'w') as f:
            json.dump(logs, f, indent=2)

    except Exception as e:
        logger.error(f"Error logging detection: {e}")

def update_stats(is_fake: bool, ml_is_fake: bool, rule_is_fake: bool):
    detection_stats['total_detections'] += 1

    if is_fake:
        detection_stats['fake_detections'] += 1
    else:
        detection_stats['genuine_detections'] += 1

    if ml_is_fake != rule_is_fake:
        detection_stats['ml_predictions'] += 1
    else:
        detection_stats['rule_predictions'] += 1

    detection_stats['last_detection'] = datetime.now().isoformat()

if __name__ == '__main__':
    logger.info("Initializing ML model...")
    ml_detector.load_or_train_model()
    logger.info("Starting Flask server...")
    app.run(host='0.0.0.0', port=5000, debug=True)
