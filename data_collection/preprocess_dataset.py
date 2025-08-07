import pandas as pd
import numpy as np
import json
import os
import sys
from datetime import datetime
import re
from typing import Dict, List, Any
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatasetPreprocessor:
    """
    Preprocesses the Amazon e-commerce dataset for fake offer detection
    """
    
    def __init__(self, data_dir: str = 'data'):
        self.data_dir = data_dir
        
    def load_amazon_dataset(self, filename: str = None) -> pd.DataFrame:
        """
        Load the Amazon dataset with automatic filename detection
        """
        # List of possible filenames for the Amazon dataset
        possible_filenames = [
            'home_sdf_marketing_sample_for_amazon_in-ecommerce__20191001_20191031__30k_data.csv',
            'amazon_ecommerce_dataset.csv',
            'amazon_data.csv',
            'ecommerce_data.csv'
        ]
        
        # If specific filename provided, try that first
        if filename:
            possible_filenames.insert(0, filename)
        
        # Try to find the dataset file
        for filename in possible_filenames:
            filepath = os.path.join(self.data_dir, filename)
            if os.path.exists(filepath):
                try:
                    df = pd.read_csv(filepath)
                    logger.info(f"Successfully loaded dataset: {filename}")
                    logger.info(f"Dataset has {len(df)} rows and {len(df.columns)} columns")
                    return df
                except Exception as e:
                    logger.error(f"Error loading dataset {filename}: {e}")
                    continue
        
        # If no dataset found, provide helpful error message
        logger.error("No dataset file found in the data directory")
        logger.info("Please download the dataset from:")
        logger.info("https://www.kaggle.com/datasets/thedevastator/2019-e-commerce-product-listings-from-amazon-ind")
        logger.info(f"And place it in the {self.data_dir} directory")
        logger.info("Expected filenames:")
        for filename in possible_filenames:
            logger.info(f"  - {filename}")
        return pd.DataFrame()
    
    def clean_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and prepare the dataset
        """
        logger.info("Cleaning dataset...")
        
        # Map the actual columns to expected columns
        column_mapping = {
            'Product Title': 'title',
            'Product Description': 'description',
            'Price': 'price',
            'Mrp': 'original_price',
            'Brand': 'brand',
            'Category': 'category',
            'Site Name': 'seller'
        }
        
        # Only rename columns that exist
        existing_columns = {k: v for k, v in column_mapping.items() if k in df.columns}
        df_clean = df.rename(columns=existing_columns)
        
        # Calculate discount percentage
        df_clean['original_price'] = pd.to_numeric(df_clean['original_price'], errors='coerce')
        df_clean['price'] = pd.to_numeric(df_clean['price'], errors='coerce')
        
        # Add current_price column for consistency
        df_clean['current_price'] = df_clean['price']
        
        # Calculate discount percentage
        df_clean['discount_percentage'] = ((df_clean['original_price'] - df_clean['price']) / df_clean['original_price']) * 100
        
        # Remove rows with missing essential data
        essential_columns = ['title', 'price', 'original_price']
        df_clean = df_clean.dropna(subset=essential_columns)
        
        # Remove rows with invalid prices
        df_clean = df_clean[(df_clean['price'] > 0) & (df_clean['original_price'] > 0)]
        
        # Remove duplicates
        df_clean = df_clean.drop_duplicates(subset=['title', 'price'])
        
        # Add calculated fields
        df_clean['current_price'] = df_clean['price']
        
        logger.info(f"Cleaned dataset has {len(df_clean)} rows")
        return df_clean
    
    def create_fake_offer_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create labels for fake offers based on various criteria
        """
        logger.info("Creating fake offer labels...")
        
        # Initialize labels
        df['is_fake'] = False
        
        # Rule 1: Excessive discount (>80%)
        df.loc[df['discount_percentage'] > 80, 'is_fake'] = True
        
        # Rule 2: Unrealistic price difference
        df.loc[df['price'] < df['original_price'] * 0.1, 'is_fake'] = True
        
        # Rule 3: Suspicious titles (urgency/manipulative language)
        urgency_keywords = ['only', 'left', 'stock', 'limited', 'hurry', 'last', 'chance']
        manipulative_keywords = ['amazing', 'incredible', 'unbelievable', 'shocking', 'stunning']
        
        for keyword in urgency_keywords + manipulative_keywords:
            mask = df['title'].str.contains(keyword, case=False, na=False)
            df.loc[mask, 'is_fake'] = True
        
        fake_count = df['is_fake'].sum()
        total_count = len(df)
        
        logger.info(f"Labeled {fake_count} fake offers out of {total_count} total ({fake_count/total_count*100:.1f}%)")
        
        return df
    
    def process_dataset(self, use_synthetic: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Complete dataset processing pipeline
        """
        if use_synthetic:
            logger.info("Using synthetic data for testing")
            df = self.generate_synthetic_data(1000)
        else:
            # Load and clean real dataset
            df = self.load_amazon_dataset()
            if df.empty:
                logger.warning("Real dataset not available, falling back to synthetic data")
                df = self.generate_synthetic_data(1000)
            else:
                df = self.clean_dataset(df)
        
        # Create labels
        df = self.create_fake_offer_labels(df)
        
        # Split dataset
        split_data = self.split_dataset(df)
        
        # Save processed data
        self.save_processed_data(split_data)
        
        return split_data
    
    def split_dataset(self, df: pd.DataFrame, train_ratio: float = 0.8) -> Dict[str, pd.DataFrame]:
        """
        Split dataset into train and test sets
        """
        logger.info("Splitting dataset...")
        
        # Shuffle the dataset
        df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Split based on train ratio
        train_size = int(len(df_shuffled) * train_ratio)
        
        train_df = df_shuffled[:train_size]
        test_df = df_shuffled[train_size:]
        
        logger.info(f"Train set: {len(train_df)} samples")
        logger.info(f"Test set: {len(test_df)} samples")
        
        return {
            'train': train_df,
            'test': test_df
        }
    
    def save_processed_data(self, data: Dict[str, pd.DataFrame], output_dir: str = 'data'):
        """
        Save processed data to files
        """
        logger.info("Saving processed data...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save training data
        train_file = os.path.join(output_dir, 'training_data.json')
        train_df = data['train']
        train_records = train_df.to_dict('records')
        
        with open(train_file, 'w') as f:
            json.dump(train_records, f, indent=2)
        
        # Save test data
        test_file = os.path.join(output_dir, 'test_data.json')
        test_df = data['test']
        test_records = test_df.to_dict('records')
        
        with open(test_file, 'w') as f:
            json.dump(test_records, f, indent=2)
        
        # Save dataset statistics
        stats = {
            'total_samples': int(len(train_df) + len(test_df)),
            'train_samples': int(len(train_df)),
            'test_samples': int(len(test_df)),
            'fake_offers_train': int(train_df['is_fake'].sum()),
            'fake_offers_test': int(test_df['is_fake'].sum()),
            'fake_percentage_train': float((train_df['is_fake'].sum() / len(train_df)) * 100),
            'fake_percentage_test': float((test_df['is_fake'].sum() / len(test_df)) * 100),
            'processed_at': datetime.now().isoformat()
        }
        
        stats_file = os.path.join(output_dir, 'dataset_stats.json')
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"Saved processed data to {output_dir}")
        logger.info(f"Dataset statistics: {stats}")
    
    def generate_synthetic_data(self, num_samples: int = 1000) -> pd.DataFrame:
        """
        Generate synthetic data for testing when real dataset is not available
        """
        logger.info(f"Generating {num_samples} synthetic samples...")
        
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
            
            synthetic_data.append({
                'title': title,
                'current_price': current_price,
                'original_price': original_price,
                'discount_percentage': discount,
                'seller': seller,
                'is_fake': is_fake
            })
        
        df = pd.DataFrame(synthetic_data)
        logger.info(f"Generated {len(df)} synthetic samples ({df['is_fake'].sum()} fake)")
        
        return df

def main():
    """
    Main function to run dataset preprocessing
    """
    preprocessor = DatasetPreprocessor()
    
    # Try to process real dataset first, fall back to synthetic
    try:
        data = preprocessor.process_dataset(use_synthetic=False)
        logger.info("Successfully processed dataset!")
    except Exception as e:
        logger.error(f"Error processing dataset: {e}")
        logger.info("Falling back to synthetic data...")
        data = preprocessor.process_dataset(use_synthetic=True)
    
    return data

if __name__ == "__main__":
    main() 