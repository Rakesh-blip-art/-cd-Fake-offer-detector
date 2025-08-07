# Fake Offer Detector - Browser Extension

A comprehensive browser extension that detects fake or deceiving deals on online shops using a hybrid approach combining rule-based analysis and machine learning.

## Project Overview

This project implements a browser extension that analyzes e-commerce offers in real-time to identify potentially fake or misleading deals. The system uses both expert-defined rules and machine learning models to provide accurate detection with explainable results.

## Research Questions

1. How effective is a hybrid approach combining rule-based systems and machine learning for fake offer detection?
2. What features are most indicative of fake offers in e-commerce?
3. How can browser extensions provide real-time detection without compromising user experience?
4. What is the optimal balance between detection accuracy and false positive rates?

## Project Structure

```
Fake-offer-detector/
├── browser_extension/     # Chrome/Firefox extension
├── backend/              # Flask API server
├── ml_models/           # Machine learning models
├── utils/               # Feature extraction and rule engine
├── data_collection/     # Web scraping and data preprocessing
├── data/               # Dataset and processed data
├── admin_dashboard/    # Model management interface
├── tests/              # Unit and integration tests
├── research/           # Literature review and documentation
└── docs/              # Installation and usage guides
```

## Key Features

- **Real-time Detection**: Analyzes offers as users browse e-commerce sites
- **Hybrid Approach**: Combines rule-based heuristics with ML predictions
- **Visual Alerts**: Highlights suspicious offers with color-coded indicators
- **Explainable AI**: Provides reasons for detection decisions
- **Multi-site Support**: Works on Amazon, eBay, Flipkart, Walmart, Target
- **Admin Dashboard**: Monitor model performance and manage rules
- **Comprehensive Testing**: Unit tests and integration tests

## Technology Stack

### Frontend (Browser Extension)
- JavaScript (ES6+)
- HTML5/CSS3
- Chrome Extension Manifest V3
- DOM manipulation and content scripts

### Backend
- Python 3.8+
- Flask (RESTful API)
- CORS support
- JSON logging

### Machine Learning
- Scikit-learn (Random Forest, Gradient Boosting, SVM, Logistic Regression)
- Pandas (Data manipulation)
- NumPy (Numerical operations)
- Feature engineering and ensemble methods

### Data Processing
- Beautiful Soup (Web scraping)
- Selenium (Dynamic content)
- Data cleaning and preprocessing
- Synthetic data generation

## Installation

### Prerequisites
- Python 3.8+
- Node.js 14+
- Chrome or Firefox browser

## Quick Start (Recommended)

### Windows
1. Clone the repository
   ```sh
   git clone <repo-url>
   cd Fake-offer-detector
   ```
2. Run the setup script:
   ```sh
   setup.bat
   ```
3. Start the backend:
   ```sh
   cd backend
   python app.py
   ```

### Mac/Linux
1. Clone the repository
   ```sh
   git clone <repo-url>
   cd Fake-offer-detector
   ```
2. Run the setup script:
   ```sh
   bash setup.sh
   ```
3. Start the backend:
   ```sh
   cd backend
   python3 app.py
   ```

### Browser Extension (Optional)
If you want to use the browser extension, install Node.js dependencies:
```sh
npm install
```

---

## Troubleshooting

- **Pandas/numpy install errors:**  
  Make sure pip, setuptools, and wheel are up to date:
  ```sh
  python -m pip install --upgrade pip setuptools wheel
  ```
  If you see Visual Studio errors, install the [Build Tools for Visual Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/).

- **No module named 'pandas' or 'numpy':**  
  Ensure you have activated your virtual environment before running Python scripts:
  - Windows: `venv\Scripts\activate`
  - Mac/Linux: `source venv/bin/activate`

- **Other issues:**  
  See the [full documentation](docs/) or open an issue for help.

---

## Dataset

The project uses the Amazon E-commerce Dataset from Kaggle:
- **Source**: https://www.kaggle.com/datasets/thedevastator/2019-e-commerce-product-listings-from-amazon-ind
- **Size**: 30,000 product listings
- **Features**: Product titles, descriptions, prices, brands, categories
- **Processing**: Automatic cleaning, labeling, and feature extraction

## Research Areas

1. **Fake Offer Detection**: Identifying deceptive pricing and marketing tactics
2. **Psychological Manipulation**: Understanding urgency and scarcity tactics
3. **Machine Learning in Fraud Detection**: Ensemble methods and feature engineering
4. **Rule-based Systems**: Expert knowledge integration
5. **Browser Extension Development**: Real-time analysis and user experience
6. **Hybrid AI Systems**: Combining multiple detection approaches

## Project Timeline

- **Phase 1**: Data collection and preprocessing ✅
- **Phase 2**: Feature engineering and rule development ✅
- **Phase 3**: Machine learning model development ✅
- **Phase 4**: Browser extension implementation ✅
- **Phase 5**: Backend API development ✅
- **Phase 6**: Admin dashboard creation ✅
- **Phase 7**: Testing and validation ✅
- **Phase 8**: Documentation and deployment ✅

## Usage

1. **Load the Extension**: Install the browser extension in Chrome/Firefox
2. **Browse E-commerce Sites**: Visit Amazon, eBay, or other supported sites
3. **View Alerts**: Suspicious offers will be highlighted with alerts
4. **Check Details**: Click on alerts to see detection reasons
5. **Monitor Performance**: Use the admin dashboard to view statistics

## Testing

Run comprehensive tests:
```bash
python -m pytest tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is for research purposes. Please respect the terms of use for the dataset and any third-party services used.

## Contact

For questions about this research project, please refer to the documentation in the `docs/` directory. 