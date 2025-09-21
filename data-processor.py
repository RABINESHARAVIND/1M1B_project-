"""
Data Processing Utilities for Afforestation Impact Modeling
Author: AI Assistant
Date: September 2025
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings

warnings.filterwarnings('ignore')


class AfforestationDataProcessor:
    """
    A comprehensive data processor for afforestation modeling datasets.
    Handles data cleaning, feature engineering, and preprocessing.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.species_encoder = LabelEncoder()
        self.feature_columns = []
        self.target_columns = ['co2_10_years_kg', 'co2_20_years_kg']
        
    def clean_dataset(self, df):
        """
        Comprehensive data cleaning function
        
        Args:
            df (pd.DataFrame): Raw dataset
            
        Returns:
            pd.DataFrame: Cleaned dataset
        """
        print("🔧 STARTING DATA CLEANING PROCESS")
        print("=" * 50)
        
        initial_shape = df.shape
        print(f"Initial dataset shape: {initial_shape}")
        
        # 1. Check for missing values
        missing_values = df.isnull().sum()
        print("\n❓ Missing Values:")
        for col, count in missing_values.items():
            if count > 0:
                percentage = (count / len(df)) * 100
                print(f"  {col}: {count} ({percentage:.2f}%)")
        
        # 2. Remove rows with missing critical values
        critical_cols = ['dbh_cm', 'height_m', 'co2_10_years_kg', 'co2_20_years_kg']
        available_critical = [col for col in critical_cols if col in df.columns]
        df_clean = df.dropna(subset=available_critical)
        
        # 3. Remove outliers using IQR method
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in numeric_cols:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers_before = len(df_clean)
            df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
            outliers_removed = outliers_before - len(df_clean)
            
            if outliers_removed > 0:
                print(f"  Removed {outliers_removed} outliers from {col}")
        
        # 4. Validate data ranges
        if 'dbh_cm' in df_clean.columns:
            df_clean = df_clean[df_clean['dbh_cm'] > 0]
        if 'height_m' in df_clean.columns:
            df_clean = df_clean[df_clean['height_m'] > 0]
        if 'survival_rate' in df_clean.columns:
            df_clean = df_clean[(df_clean['survival_rate'] >= 0) & (df_clean['survival_rate'] <= 1)]
        
        # 5. Handle species encoding
        if 'species' in df_clean.columns:
            df_clean['species'].fillna('Unknown', inplace=True)
            print(f"\n🌲 Species distribution:")
            species_counts = df_clean['species'].value_counts()
            for species, count in species_counts.items():
                percentage = (count / len(df_clean)) * 100
                print(f"  {species}: {count} ({percentage:.1f}%)")
        
        final_shape = df_clean.shape
        removed_rows = initial_shape[0] - final_shape[0]
        
        print(f"\n✅ CLEANING COMPLETE")
        print(f"Final dataset shape: {final_shape}")
        print(f"Rows removed: {removed_rows} ({(removed_rows/initial_shape[0]*100):.2f}%)")
        
        return df_clean
    
    def engineer_features(self, df):
        """
        Create engineered features for better model performance
        
        Args:
            df (pd.DataFrame): Cleaned dataset
            
        Returns:
            pd.DataFrame: Dataset with engineered features
        """
        print("\n🔧 FEATURE ENGINEERING")
        print("=" * 30)
        
        df_fe = df.copy()
        
        # Encode species if present
        if 'species' in df_fe.columns:
            df_fe['species_encoded'] = self.species_encoder.fit_transform(df_fe['species'])
            species_mapping = dict(zip(self.species_encoder.classes_, 
                                     self.species_encoder.transform(self.species_encoder.classes_)))
            print(f"Species encoding: {species_mapping}")
        
        # Create interaction features
        if 'dbh_cm' in df_fe.columns and 'height_m' in df_fe.columns:
            df_fe['dbh_height_ratio'] = df_fe['dbh_cm'] / df_fe['height_m']
            df_fe['tree_volume_proxy'] = df_fe['dbh_cm'] * df_fe['height_m']
            print("✅ Created dbh_height_ratio and tree_volume_proxy")
        
        if 'survival_rate' in df_fe.columns and 'dbh_cm' in df_fe.columns:
            df_fe['adjusted_survival'] = df_fe['survival_rate'] * df_fe['dbh_cm']
            print("✅ Created adjusted_survival feature")
        
        # Create biomass proxy features
        if 'dbh_cm' in df_fe.columns:
            df_fe['dbh_squared'] = df_fe['dbh_cm'] ** 2
            df_fe['dbh_cubed'] = df_fe['dbh_cm'] ** 3
            print("✅ Created polynomial DBH features")
        
        if 'height_m' in df_fe.columns:
            df_fe['height_log'] = np.log1p(df_fe['height_m'])  # log(1+x) to handle zeros
            print("✅ Created log-transformed height feature")
        
        # Define feature columns for modeling
        potential_features = [
            'dbh_cm', 'height_m', 'survival_rate', 'species_encoded',
            'dbh_height_ratio', 'tree_volume_proxy', 'adjusted_survival',
            'dbh_squared', 'dbh_cubed', 'height_log'
        ]
        
        self.feature_columns = [col for col in potential_features if col in df_fe.columns]
        
        print(f"✅ Available features for modeling: {len(self.feature_columns)}")
        print(f"Feature list: {self.feature_columns}")
        
        return df_fe
    
    def prepare_for_modeling(self, df, test_size=0.2, random_state=42):
        """
        Prepare dataset for machine learning modeling
        
        Args:
            df (pd.DataFrame): Feature-engineered dataset
            test_size (float): Proportion of test set
            random_state (int): Random seed for reproducibility
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test, feature_names)
        """
        from sklearn.model_selection import train_test_split
        
        print("\n🎯 PREPARING FOR MODELING")
        print("=" * 35)
        
        # Separate features and targets
        X = df[self.feature_columns]
        
        targets = {}
        for target_col in self.target_columns:
            if target_col in df.columns:
                targets[target_col] = df[target_col]
        
        if not targets:
            raise ValueError("No target columns found in dataset")
        
        print(f"Feature matrix shape: {X.shape}")
        print(f"Target variables: {list(targets.keys())}")
        
        # Train-test split
        split_data = train_test_split(X, *targets.values(), test_size=test_size, random_state=random_state)
        
        X_train = split_data[0]
        X_test = split_data[1]
        
        # Handle multiple targets
        train_targets = {}
        test_targets = {}
        
        for i, target_name in enumerate(targets.keys()):
            train_targets[target_name] = split_data[2 + i*2]
            test_targets[target_name] = split_data[2 + i*2 + 1]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrames for easier handling
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=self.feature_columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=self.feature_columns, index=X_test.index)
        
        print(f"✅ Training set shape: {X_train.shape}")
        print(f"✅ Test set shape: {X_test.shape}")
        print(f"✅ Feature scaling completed")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'X_train_scaled': X_train_scaled,
            'X_test_scaled': X_test_scaled,
            'y_train': train_targets,
            'y_test': test_targets,
            'feature_names': self.feature_columns
        }
    
    def get_data_summary(self, df):
        """
        Generate comprehensive data summary
        
        Args:
            df (pd.DataFrame): Dataset to summarize
            
        Returns:
            dict: Summary statistics and information
        """
        summary = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_summary': df.describe().to_dict() if not df.select_dtypes(include=[np.number]).empty else {},
        }
        
        # Species distribution if available
        if 'species' in df.columns:
            summary['species_distribution'] = df['species'].value_counts().to_dict()
        
        # Target variable statistics
        for target_col in self.target_columns:
            if target_col in df.columns:
                summary[f'{target_col}_stats'] = {
                    'mean': df[target_col].mean(),
                    'median': df[target_col].median(),
                    'std': df[target_col].std(),
                    'min': df[target_col].min(),
                    'max': df[target_col].max()
                }
        
        return summary
    
    def save_processor(self, filepath='data_processor.pkl'):
        """
        Save the data processor with all fitted transformers
        
        Args:
            filepath (str): Path to save the processor
        """
        import pickle
        
        processor_data = {
            'scaler': self.scaler,
            'species_encoder': self.species_encoder,
            'feature_columns': self.feature_columns,
            'target_columns': self.target_columns
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(processor_data, f)
        
        print(f"✅ Data processor saved to {filepath}")
    
    @classmethod
    def load_processor(cls, filepath='data_processor.pkl'):
        """
        Load a saved data processor
        
        Args:
            filepath (str): Path to the saved processor
            
        Returns:
            AfforestationDataProcessor: Loaded processor instance
        """
        import pickle
        
        processor = cls()
        
        with open(filepath, 'rb') as f:
            processor_data = pickle.load(f)
        
        processor.scaler = processor_data['scaler']
        processor.species_encoder = processor_data['species_encoder']
        processor.feature_columns = processor_data['feature_columns']
        processor.target_columns = processor_data['target_columns']
        
        print(f"✅ Data processor loaded from {filepath}")
        return processor


def load_and_process_dataset(filepath, processor=None):
    """
    Convenience function to load and process a dataset
    
    Args:
        filepath (str): Path to the dataset CSV file
        processor (AfforestationDataProcessor, optional): Pre-configured processor
        
    Returns:
        tuple: (processed_dataframe, data_processor, model_ready_data)
    """
    if processor is None:
        processor = AfforestationDataProcessor()
    
    # Load dataset
    print(f"📁 Loading dataset from {filepath}")
    df = pd.read_csv(filepath)
    print(f"Initial dataset shape: {df.shape}")
    
    # Process dataset
    df_clean = processor.clean_dataset(df)
    df_engineered = processor.engineer_features(df_clean)
    model_data = processor.prepare_for_modeling(df_engineered)
    
    # Generate summary
    summary = processor.get_data_summary(df_engineered)
    
    print("\n📊 DATA PROCESSING SUMMARY")
    print("=" * 40)
    print(f"Final dataset shape: {summary['shape']}")
    print(f"Features for modeling: {len(processor.feature_columns)}")
    print(f"Target variables: {processor.target_columns}")
    
    return df_engineered, processor, model_data, summary


if __name__ == "__main__":
    # Example usage
    print("🌳 Afforestation Data Processor - Example Usage")
    
    # Create sample data for testing
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'dbh_cm': np.random.normal(15, 5, 100),
        'height_m': np.random.normal(12, 3, 100),
        'species': np.random.choice(['Oak', 'Pine', 'Maple'], 100),
        'survival_rate': np.random.uniform(0.7, 0.9, 100),
        'co2_10_years_kg': np.random.normal(50, 15, 100),
        'co2_20_years_kg': np.random.normal(100, 30, 100)
    })
    
    # Save sample data
    sample_data.to_csv('sample_afforestation_data.csv', index=False)
    print("💾 Sample data saved to 'sample_afforestation_data.csv'")
    
    # Process the sample data
    df_processed, processor, model_data, summary = load_and_process_dataset('sample_afforestation_data.csv')
    
    print("✅ Processing complete - ready for modeling!")