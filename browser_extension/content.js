/**
 * Fake Offer Detector - Content Script
 * Analyzes e-commerce pages for fake offers
 */

class FakeOfferDetector {
    constructor() {
        this.backendUrl = 'http://localhost:5000/api';
        this.isEnabled = true;
        this.showAlerts = true;
        this.highlightOffers = true;
        this.init();
    }

    init() {
        console.log('Fake Offer Detector initialized');
        this.createAlertContainer();
        this.scanPage();
        this.observePageChanges();
    }

    createAlertContainer() {
        // Create alert container if it doesn't exist
        if (!document.getElementById('fake-offer-alerts')) {
            const alertContainer = document.createElement('div');
            alertContainer.id = 'fake-offer-alerts';
            alertContainer.style.cssText = `
                position: fixed;
                top: 20px;
                right: 20px;
                z-index: 10000;
                max-width: 400px;
                font-family: Arial, sans-serif;
            `;
            document.body.appendChild(alertContainer);
        }
    }

    async scanPage() {
        if (!this.isEnabled) return;

        try {
            const offers = this.extractOffers();
            console.log(`Found ${offers.length} offers to analyze`);

            for (const offer of offers) {
                await this.analyzeOffer(offer);
            }
        } catch (error) {
            console.error('Error scanning page:', error);
        }
    }

    extractOffers() {
        const offers = [];
        const selectors = this.getSelectors();

        for (const [site, selectors] of Object.entries(selectors)) {
            if (window.location.hostname.includes(site)) {
                const elements = document.querySelectorAll(selectors.product);
                
                elements.forEach((element, index) => {
                    const offer = this.parseOfferElement(element, selectors);
                    if (offer) {
                        offer.element = element;
                        offer.index = index;
                        offers.push(offer);
                    }
                });
                break;
            }
        }

        return offers;
    }

    getSelectors() {
        return {
            'amazon': {
                product: '[data-component-type="s-search-result"]',
                title: 'h2 a span, .a-text-normal',
                price: '.a-price-whole, .a-price .a-offscreen',
                originalPrice: '.a-text-strike, .a-price.a-text-price .a-offscreen',
                seller: '.a-row.a-size-small .a-link-normal',
                rating: '.a-icon-alt'
            },
            'ebay': {
                product: '.s-item',
                title: '.s-item__title',
                price: '.s-item__price',
                originalPrice: '.s-item__price-original',
                seller: '.s-item__seller-info-text',
                rating: '.x-star-rating'
            },
            'flipkart': {
                product: '[data-tracking-id="prd_title"]',
                title: '._4rR01T, .s1Q9rs',
                price: '._30jeq3._1_WHN1, ._1_WHN1',
                originalPrice: '._3I9_wc._27UcVY, ._3I9_wc',
                seller: '._2aUbKa',
                rating: '._3LWZlK'
            },
            'walmart': {
                product: '[data-item-id]',
                title: '[data-testid="product-title"]',
                price: '[data-testid="price-wrap"] .visuallyhidden',
                originalPrice: '[data-testid="price-wrap"] .strike-through',
                seller: '[data-testid="seller-name"]',
                rating: '[data-testid="rating"]'
            },
            'target': {
                product: '[data-test="product-card"]',
                title: '[data-test="product-title"]',
                price: '[data-test="product-price"]',
                originalPrice: '[data-test="product-price-original"]',
                seller: '[data-test="product-seller"]',
                rating: '[data-test="product-rating"]'
            }
        };
    }

    parseOfferElement(element, selectors) {
        try {
            const title = this.extractText(element, selectors.title);
            const price = this.extractText(element, selectors.price);
            const originalPrice = this.extractText(element, selectors.originalPrice);
            const seller = this.extractText(element, selectors.seller);
            const rating = this.extractText(element, selectors.rating);

            if (!title || !price) return null;

            return {
                title: title,
                description: title, // Use title as description for now
                current_price: price,
                original_price: originalPrice || price,
                seller: seller || 'Unknown',
                rating: this.parseRating(rating),
                category: this.detectCategory(title),
                brand: this.extractBrand(title)
            };
        } catch (error) {
            console.error('Error parsing offer element:', error);
            return null;
        }
    }

    extractText(element, selector) {
        try {
            const found = element.querySelector(selector);
            return found ? found.textContent.trim() : '';
        } catch (error) {
            return '';
        }
    }

    parseRating(ratingText) {
        if (!ratingText) return 0;
        
        const match = ratingText.match(/(\d+(?:\.\d+)?)/);
        return match ? parseFloat(match[1]) : 0;
    }

    detectCategory(title) {
        const categories = {
            'electronics': ['phone', 'laptop', 'computer', 'tablet', 'camera', 'tv', 'headphone'],
            'clothing': ['shirt', 'dress', 'pants', 'shoes', 'jacket', 'sweater'],
            'books': ['book', 'novel', 'textbook', 'magazine'],
            'home': ['furniture', 'kitchen', 'bedroom', 'living room', 'garden']
        };

        const titleLower = title.toLowerCase();
        for (const [category, keywords] of Object.entries(categories)) {
            if (keywords.some(keyword => titleLower.includes(keyword))) {
                return category;
            }
        }
        return 'general';
    }

    extractBrand(title) {
        const commonBrands = [
            'apple', 'samsung', 'sony', 'lg', 'nike', 'adidas', 'dell', 'hp', 'lenovo'
        ];
        
        const titleLower = title.toLowerCase();
        for (const brand of commonBrands) {
            if (titleLower.includes(brand)) {
                return brand;
            }
        }
        return 'generic';
    }

    async analyzeOffer(offer) {
        try {
            const response = await fetch(`${this.backendUrl}/detect`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(offer)
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const result = await response.json();
            
            if (result.success) {
                this.handleDetectionResult(offer, result);
            }
        } catch (error) {
            console.error('Error analyzing offer:', error);
        }
    }

    handleDetectionResult(offer, result) {
        if (result.is_fake) {
            if (this.showAlerts) {
                this.showAlert(offer, result);
            }
            if (this.highlightOffers) {
                this.highlightOffer(offer.element, result.confidence);
            }
        }
    }

    showAlert(offer, result) {
        const alertContainer = document.getElementById('fake-offer-alerts');
        if (!alertContainer) return;

        const alert = document.createElement('div');
        alert.className = 'fake-offer-alert';
        alert.style.cssText = `
            background: #ff4444;
            color: white;
            padding: 15px;
            margin: 10px 0;
            border-radius: 5px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.3);
            font-size: 14px;
            max-width: 350px;
        `;

        const title = document.createElement('div');
        title.style.cssText = 'font-weight: bold; margin-bottom: 8px;';
        title.textContent = '⚠️ Potential Fake Offer Detected';

        const confidence = document.createElement('div');
        confidence.style.cssText = 'font-size: 12px; margin-bottom: 8px;';
        confidence.textContent = `Confidence: ${(result.confidence * 100).toFixed(1)}%`;

        const reasons = document.createElement('div');
        reasons.style.cssText = 'font-size: 12px; margin-bottom: 8px;';
        reasons.textContent = result.reasons.slice(0, 2).join('; ');

        const productTitle = document.createElement('div');
        productTitle.style.cssText = 'font-size: 11px; opacity: 0.9;';
        productTitle.textContent = offer.title.substring(0, 50) + '...';

        alert.appendChild(title);
        alert.appendChild(confidence);
        alert.appendChild(reasons);
        alert.appendChild(productTitle);

        // Auto-remove after 10 seconds
        setTimeout(() => {
            if (alert.parentNode) {
                alert.parentNode.removeChild(alert);
            }
        }, 10000);

        alertContainer.appendChild(alert);
    }

    highlightOffer(element, confidence) {
        if (!element) return;

        element.style.cssText += `
            border: 3px solid #ff4444 !important;
            background-color: rgba(255, 68, 68, 0.1) !important;
            position: relative !important;
        `;

        // Add confidence indicator
        const indicator = document.createElement('div');
        indicator.style.cssText = `
            position: absolute;
            top: 5px;
            right: 5px;
            background: #ff4444;
            color: white;
            padding: 2px 6px;
            border-radius: 3px;
            font-size: 10px;
            font-weight: bold;
            z-index: 1000;
        `;
        indicator.textContent = `${(confidence * 100).toFixed(0)}%`;
        element.appendChild(indicator);
    }

    observePageChanges() {
        // Observe DOM changes for dynamic content
        const observer = new MutationObserver((mutations) => {
            let shouldRescan = false;
            
            mutations.forEach((mutation) => {
                if (mutation.type === 'childList' && mutation.addedNodes.length > 0) {
                    // Check if new product elements were added
                    for (const node of mutation.addedNodes) {
                        if (node.nodeType === Node.ELEMENT_NODE) {
                            const selectors = this.getSelectors();
                            for (const [site, selector] of Object.entries(selectors)) {
                                if (window.location.hostname.includes(site)) {
                                    if (node.matches && node.matches(selector.product)) {
                                        shouldRescan = true;
                                        break;
                                    }
                                    if (node.querySelector && node.querySelector(selector.product)) {
                                        shouldRescan = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            });

            if (shouldRescan) {
                // Debounce rescan
                clearTimeout(this.rescanTimeout);
                this.rescanTimeout = setTimeout(() => {
                    this.scanPage();
                }, 1000);
            }
        });

        observer.observe(document.body, {
            childList: true,
            subtree: true
        });
    }

    // Rule-based detection as fallback
    ruleBasedDetection(offer) {
        let score = 0;
        const reasons = [];

        // Check for excessive discount
        if (offer.original_price && offer.current_price) {
            const original = parseFloat(offer.original_price.replace(/[^\d.]/g, ''));
            const current = parseFloat(offer.current_price.replace(/[^\d.]/g, ''));
            
            if (original > 0 && current > 0) {
                const discount = ((original - current) / original) * 100;
                if (discount > 80) {
                    score += 0.4;
                    reasons.push(`Excessive discount: ${discount.toFixed(1)}%`);
                }
            }
        }

        // Check for urgency keywords
        const urgencyKeywords = ['only', 'left', 'stock', 'limited', 'hurry', 'last', 'chance'];
        const titleLower = offer.title.toLowerCase();
        const foundKeywords = urgencyKeywords.filter(keyword => titleLower.includes(keyword));
        
        if (foundKeywords.length > 0) {
            score += 0.3;
            reasons.push(`Urgency keywords: ${foundKeywords.join(', ')}`);
        }

        // Check for manipulative language
        const manipulativeKeywords = ['amazing', 'incredible', 'unbelievable', 'shocking', 'stunning'];
        const foundManipulative = manipulativeKeywords.filter(keyword => titleLower.includes(keyword));
        
        if (foundManipulative.length > 0) {
            score += 0.2;
            reasons.push(`Manipulative language: ${foundManipulative.join(', ')}`);
        }

        // Check seller reputation
        if (offer.seller && offer.seller.toLowerCase().includes('unknown')) {
            score += 0.1;
            reasons.push('Unknown seller');
        }

        return {
            is_fake: score >= 0.6,
            confidence: score,
            reasons: reasons
        };
    }
}

// Initialize the detector when the page loads
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        new FakeOfferDetector();
    });
} else {
    new FakeOfferDetector();
} 