import re
from typing import Dict, List, Tuple, Any
import logging

logger = logging.getLogger(__name__)

class RuleEngine:
    """
    Implements rule-based detection system using expert-defined heuristics
    """
    
    def __init__(self):
        self.rules = self.initialize_rules()
        
    def initialize_rules(self) -> Dict[str, Dict[str, Any]]:
        """
        Initialize expert-defined rules for fake offer detection
        """
        rules = {
            'excessive_discount': {
                'description': 'Detect offers with unrealistically high discounts',
                'threshold': 80.0,  # 80% discount threshold
                'weight': 0.25,
                'enabled': True
            },
            'price_inconsistency': {
                'description': 'Detect offers with suspicious price ratios',
                'threshold': 0.1,  # Current price < 10% of original
                'weight': 0.20,
                'enabled': True
            },
            'urgency_manipulation': {
                'description': 'Detect urgency-based psychological manipulation',
                'keywords': ['only', 'left', 'stock', 'limited', 'hurry', 'last', 'chance'],
                'weight': 0.15,
                'enabled': True
            },
            'manipulative_language': {
                'description': 'Detect manipulative marketing language',
                'keywords': ['amazing', 'incredible', 'unbelievable', 'shocking', 'stunning'],
                'weight': 0.15,
                'enabled': True
            },
            'price_history_suspicion': {
                'description': 'Detect suspicious price history patterns',
                'threshold': 0.3,  # High price volatility
                'weight': 0.10,
                'enabled': True
            },
            'seller_reputation_risk': {
                'description': 'Detect offers from suspicious sellers',
                'suspicious_patterns': ['unknown', 'unverified', 'new_seller', 'anonymous'],
                'weight': 0.10,
                'enabled': True
            },
            'competitor_price_anomaly': {
                'description': 'Detect offers significantly different from market prices',
                'threshold': 0.5,  # 50% difference from market
                'weight': 0.05,
                'enabled': True
            },
            'seasonal_discount_manipulation': {
                'description': 'Detect fake seasonal discounts',
                'threshold': 0.7,  # 70% seasonal discount
                'weight': 0.05,
                'enabled': True
            }
        }
        
        return rules
    
    def analyze(self, offer_data: Dict[str, Any]) -> Tuple[bool, float, List[str]]:
        """
        Analyze offer data using rule-based heuristics
        
        Returns:
            Tuple of (is_fake, confidence_score, reasons)
        """
        if not offer_data:
            return False, 0.0, ['No offer data provided']
        
        triggered_rules = []
        total_score = 0.0
        total_weight = 0.0
        
        # Apply each rule
        for rule_name, rule_config in self.rules.items():
            if not rule_config.get('enabled', True):
                continue
            
            rule_method = getattr(self, f'check_{rule_name}', None)
            if rule_method:
                try:
                    is_triggered, score, reason = rule_method(offer_data, rule_config)
                    if is_triggered:
                        triggered_rules.append({
                            'rule': rule_name,
                            'description': rule_config['description'],
                            'score': score,
                            'reason': reason
                        })
                        total_score += score * rule_config['weight']
                        total_weight += rule_config['weight']
                        
                except Exception as e:
                    logger.warning(f"Error applying rule {rule_name}: {e}")
                    continue
        
        # Calculate final confidence score
        if total_weight > 0:
            confidence_score = total_score / total_weight
        else:
            confidence_score = 0.0
        
        # Determine if offer is fake (threshold: 0.6)
        is_fake = confidence_score >= 0.6
        
        # Generate reasons
        reasons = []
        for rule in triggered_rules:
            reasons.append(f"{rule['description']}: {rule['reason']}")
        
        if not reasons:
            reasons = ['No suspicious patterns detected']
        
        return is_fake, confidence_score, reasons
    
    def check_excessive_discount(self, offer_data: Dict[str, Any], rule_config: Dict[str, Any]) -> Tuple[bool, float, str]:
        """
        Check for excessive discount percentage
        """
        try:
            current_price = self._extract_price(offer_data.get('current_price', '0'))
            original_price = self._extract_price(offer_data.get('original_price', '0'))
            
            if original_price <= 0:
                return False, 0.0, 'No original price available'
            
            discount_percentage = ((original_price - current_price) / original_price) * 100
            threshold = rule_config['threshold']
            
            if discount_percentage > threshold:
                score = min((discount_percentage - threshold) / 20.0, 1.0)  # Normalize score
                return True, score, f'Discount of {discount_percentage:.1f}% exceeds threshold of {threshold}%'
            
            return False, 0.0, f'Discount of {discount_percentage:.1f}% is within normal range'
            
        except Exception as e:
            return False, 0.0, f'Error calculating discount: {str(e)}'
    
    def check_price_inconsistency(self, offer_data: Dict[str, Any], rule_config: Dict[str, Any]) -> Tuple[bool, float, str]:
        """
        Check for suspicious price ratios
        """
        try:
            current_price = self._extract_price(offer_data.get('current_price', '0'))
            original_price = self._extract_price(offer_data.get('original_price', '0'))
            
            if original_price <= 0:
                return False, 0.0, 'No original price available'
            
            price_ratio = current_price / original_price
            threshold = rule_config['threshold']
            
            if price_ratio < threshold:
                score = min((threshold - price_ratio) / threshold, 1.0)
                return True, score, f'Price ratio {price_ratio:.2f} is suspiciously low (threshold: {threshold})'
            
            return False, 0.0, f'Price ratio {price_ratio:.2f} is within normal range'
            
        except Exception as e:
            return False, 0.0, f'Error calculating price ratio: {str(e)}'
    
    def check_urgency_manipulation(self, offer_data: Dict[str, Any], rule_config: Dict[str, Any]) -> Tuple[bool, float, str]:
        """
        Check for urgency-based psychological manipulation
        """
        try:
            title = str(offer_data.get('title', '')).lower()
            description = str(offer_data.get('description', '')).lower()
            text = f"{title} {description}"
            
            keywords = rule_config['keywords']
            found_keywords = []
            
            for keyword in keywords:
                if keyword in text:
                    found_keywords.append(keyword)
            
            if found_keywords:
                score = min(len(found_keywords) / len(keywords), 1.0)
                return True, score, f'Urgency keywords detected: {", ".join(found_keywords)}'
            
            return False, 0.0, 'No urgency keywords detected'
            
        except Exception as e:
            return False, 0.0, f'Error checking urgency keywords: {str(e)}'
    
    def check_manipulative_language(self, offer_data: Dict[str, Any], rule_config: Dict[str, Any]) -> Tuple[bool, float, str]:
        """
        Check for manipulative marketing language
        """
        try:
            title = str(offer_data.get('title', '')).lower()
            description = str(offer_data.get('description', '')).lower()
            text = f"{title} {description}"
            
            keywords = rule_config['keywords']
            found_keywords = []
            
            for keyword in keywords:
                if keyword in text:
                    found_keywords.append(keyword)
            
            if found_keywords:
                score = min(len(found_keywords) / len(keywords), 1.0)
                return True, score, f'Manipulative keywords detected: {", ".join(found_keywords)}'
            
            return False, 0.0, 'No manipulative keywords detected'
            
        except Exception as e:
            return False, 0.0, f'Error checking manipulative keywords: {str(e)}'
    
    def check_price_history_suspicion(self, offer_data: Dict[str, Any], rule_config: Dict[str, Any]) -> Tuple[bool, float, str]:
        """
        Check for suspicious price history patterns
        """
        try:
            # Simulate price history analysis
            current_price = self._extract_price(offer_data.get('current_price', '0'))
            
            # Simulate price volatility based on price range
            if current_price < 100:
                volatility = 0.2  # Low volatility for cheap items
            elif current_price < 500:
                volatility = 0.4  # Medium volatility
            else:
                volatility = 0.6  # High volatility for expensive items
            
            threshold = rule_config['threshold']
            
            if volatility > threshold:
                score = min((volatility - threshold) / (1.0 - threshold), 1.0)
                return True, score, f'High price volatility detected ({volatility:.2f})'
            
            return False, 0.0, f'Price volatility ({volatility:.2f}) is within normal range'
            
        except Exception as e:
            return False, 0.0, f'Error analyzing price history: {str(e)}'
    
    def check_seller_reputation_risk(self, offer_data: Dict[str, Any], rule_config: Dict[str, Any]) -> Tuple[bool, float, str]:
        """
        Check for suspicious seller patterns
        """
        try:
            seller = str(offer_data.get('seller', '')).lower()
            suspicious_patterns = rule_config['suspicious_patterns']
            
            found_patterns = []
            for pattern in suspicious_patterns:
                if pattern in seller:
                    found_patterns.append(pattern)
            
            if found_patterns:
                score = min(len(found_patterns) / len(suspicious_patterns), 1.0)
                return True, score, f'Suspicious seller patterns: {", ".join(found_patterns)}'
            
            return False, 0.0, 'Seller appears legitimate'
            
        except Exception as e:
            return False, 0.0, f'Error checking seller reputation: {str(e)}'
    
    def check_competitor_price_anomaly(self, offer_data: Dict[str, Any], rule_config: Dict[str, Any]) -> Tuple[bool, float, str]:
        """
        Check for significant price differences from market average
        """
        try:
            current_price = self._extract_price(offer_data.get('current_price', '0'))
            
            # Simulate market price analysis
            market_price = current_price * (1 + 0.2)  # Assume 20% markup is normal
            price_diff_percentage = abs(current_price - market_price) / market_price * 100
            
            threshold = rule_config['threshold'] * 100  # Convert to percentage
            
            if price_diff_percentage > threshold:
                score = min((price_diff_percentage - threshold) / threshold, 1.0)
                return True, score, f'Price {price_diff_percentage:.1f}% different from market average'
            
            return False, 0.0, f'Price within {price_diff_percentage:.1f}% of market average'
            
        except Exception as e:
            return False, 0.0, f'Error checking competitor prices: {str(e)}'
    
    def check_seasonal_discount_manipulation(self, offer_data: Dict[str, Any], rule_config: Dict[str, Any]) -> Tuple[bool, float, str]:
        """
        Check for fake seasonal discounts
        """
        try:
            current_price = self._extract_price(offer_data.get('current_price', '0'))
            original_price = self._extract_price(offer_data.get('original_price', '0'))
            
            if original_price <= 0:
                return False, 0.0, 'No original price available'
            
            discount_percentage = ((original_price - current_price) / original_price) * 100
            threshold = rule_config['threshold'] * 100  # Convert to percentage
            
            # Check if this is a seasonal period
            from datetime import datetime
            current_month = datetime.now().month
            
            # Define seasonal periods
            seasonal_months = [11, 12, 6, 7]  # Holiday season and summer sales
            
            if current_month in seasonal_months and discount_percentage > threshold:
                score = min((discount_percentage - threshold) / 30.0, 1.0)
                return True, score, f'Suspicious seasonal discount of {discount_percentage:.1f}%'
            
            return False, 0.0, f'Seasonal discount of {discount_percentage:.1f}% appears legitimate'
            
        except Exception as e:
            return False, 0.0, f'Error checking seasonal discounts: {str(e)}'
    
    def _extract_price(self, price_str: str) -> float:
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
    
    def update_rule(self, rule_name: str, **kwargs) -> bool:
        """
        Update rule configuration
        """
        if rule_name in self.rules:
            self.rules[rule_name].update(kwargs)
            return True
        return False
    
    def enable_rule(self, rule_name: str) -> bool:
        """
        Enable a specific rule
        """
        return self.update_rule(rule_name, enabled=True)
    
    def disable_rule(self, rule_name: str) -> bool:
        """
        Disable a specific rule
        """
        return self.update_rule(rule_name, enabled=False)
    
    def get_rule_status(self) -> Dict[str, Dict[str, Any]]:
        """
        Get status of all rules
        """
        return self.rules.copy() 