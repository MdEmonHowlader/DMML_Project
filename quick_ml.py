#!/usr/bin/env python3
"""
Quick ML Runner - Ultra Simple Interface
Easy-to-use script for running machine learning models

Usage:
    python quick_ml.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')


def load_data():
    """Load and combine all datasets"""
    print("Loading data...")
    
    files = [
        "Global_Cybersecurity_Threats_2015-2024-Emon,3k.csv",
        "digital_habits_vs_mental_health-alamin,10k.csv", 
        "climate_change_impact_on_agriculture_2024-Emran,10k.csv",
        "digital_marketing_campaign_dataset-Muntasir,8k.csv",
        "mental_health_and_technology_usage_2024-shihab,10k.csv"
    ]
    
    dfs = []
    for file in files:
        try:
            df = pd.read_csv(file)
            dfs.append(df)
            print(f"✓ Loaded {file}")
        except:
            print(f"✗ Could not load {file}")
    
    if dfs:
        combined = pd.concat(dfs, axis=1).head(1000)  # Take first 1000 rows
        print(f"Combined dataset: {combined.shape}")
        return combined
    return None


def clean_data(df):
    """Simple data cleaning"""
    print("Cleaning data...")
    
    # Keep only numerical columns for simplicity
    numerical_df = df.select_dtypes(include=[np.number])
    
    # Fill missing values with median
    cleaned = numerical_df.fillna(numerical_df.median())
    
    # Remove columns with no variation
    cleaned = cleaned.loc[:, cleaned.var() > 0]
    
    print(f"Cleaned dataset: {cleaned.shape}")
    return cleaned


def prepare_target(df):
    """Create target variable from first suitable column"""
    print("Preparing target variable...")
    
    # Find a column with good variation for target
    target_col = None
    for col in df.columns:
        try:
            unique_count = int(df[col].nunique())
            if 5 < unique_count < 100:
                target_col = col
                break
        except:
            continue
    
    if target_col is None:
        target_col = df.columns[0]
    
    print(f"Using '{target_col}' as target variable")
    
    # Create 3 classes (Low, Medium, High)
    values = df[target_col]
    low_thresh = values.quantile(0.33)
    high_thresh = values.quantile(0.67)
    
    target = pd.cut(values, 
                   bins=[-np.inf, low_thresh, high_thresh, np.inf], 
                   labels=[0, 1, 2])
    
    features = df.drop(columns=[target_col])
    
    print(f"Target classes: {target.value_counts().to_dict()}")
    return features, target


def train_models(X, y):
    """Train all three models"""
    print("\nTraining models...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    # 1. KNN
    print("  Training KNN...")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    knn_pred = knn.predict(X_test_scaled)
    results['KNN'] = accuracy_score(y_test, knn_pred) * 100
    
    # 2. Random Forest
    print("  Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results['Random Forest'] = accuracy_score(y_test, rf_pred) * 100
    
    # 3. Neural Network
    print("  Training Neural Network...")
    nn = MLPClassifier(hidden_layer_sizes=(50, 25), max_iter=200, random_state=42)
    nn.fit(X_train_scaled, y_train)
    nn_pred = nn.predict(X_test_scaled)
    results['Neural Network'] = accuracy_score(y_test, nn_pred) * 100
    
    return results


def show_results(results):
    """Display results in a simple format"""
    print("\n" + "="*50)
    print("RESULTS")
    print("="*50)
    
    # Sort by accuracy
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    
    for i, (model, accuracy) in enumerate(sorted_results, 1):
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
        print(f"{medal} {model}: {accuracy:.2f}%")
    
    best_model, best_accuracy = sorted_results[0]
    print(f"\n🏆 Winner: {best_model} with {best_accuracy:.2f}% accuracy!")


def main():
    """Main execution"""
    print("🚀 QUICK ML RUNNER")
    print("="*50)
    
    # Step 1: Load data
    data = load_data()
    if data is None:
        print("❌ No data could be loaded. Check if CSV files exist.")
        return
    
    # Step 2: Clean data
    clean_data_df = clean_data(data)
    
    # Step 3: Prepare features and target
    X, y = prepare_target(clean_data_df)
    
    # Step 4: Train models
    results = train_models(X, y)
    
    # Step 5: Show results
    show_results(results)
    
    print("\n✅ Done! Check the results above.")


if __name__ == "__main__":
    main()
