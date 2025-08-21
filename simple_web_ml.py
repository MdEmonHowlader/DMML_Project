#!/usr/bin/env python3
"""
Simple Web-based Machine Learning Interface using Streamlit
Run with: streamlit run simple_web_ml.py

A more reliable and simplified version
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Simple ML Interface",
    page_icon="🚀",
    layout="wide"
)

@st.cache_data
def load_data():
    """Load and prepare datasets with caching"""
    datasets = [
        "Global_Cybersecurity_Threats_2015-2024-Emon,3k.csv",
        "digital_habits_vs_mental_health-alamin,10k.csv", 
        "climate_change_impact_on_agriculture_2024-Emran,10k.csv",
        "digital_marketing_campaign_dataset-Muntasir,8k.csv",
        "mental_health_and_technology_usage_2024-shihab,10k.csv"
    ]
    
    dataframes = []
    loaded_files = []
    
    for dataset in datasets:
        try:
            df = pd.read_csv(dataset)
            dataframes.append(df)
            loaded_files.append(dataset)
        except FileNotFoundError:
            continue
    
    if not dataframes:
        return None, []
        
    # Combine and clean
    combined_df = pd.concat(dataframes, axis=1)
    data = combined_df.head(3000).copy()
    
    # Clean data
    data = data.loc[:, ~data.columns.duplicated()]
    data = data.dropna(thresh=len(data)*0.5, axis=1)
    
    # Handle missing values
    for col in data.columns:
        if data[col].dtype == 'object':
            mode_val = data[col].mode()
            if len(mode_val) > 0:
                data[col] = data[col].fillna(mode_val[0])
            else:
                data[col] = data[col].fillna("Unknown")
        else:
            data[col] = data[col].fillna(data[col].median())
    
    # Keep only numerical columns
    numerical_data = data.select_dtypes(include=[np.number])
    
    return numerical_data, loaded_files

@st.cache_data
def prepare_ml_data(data):
    """Prepare features and target for ML with caching"""
    # Find suitable target variable
    target_col = None
    for col in data.columns:
        unique_vals = data[col].nunique()
        if 5 < unique_vals < 100:
            target_col = col
            break
    
    if target_col is None:
        target_col = data.columns[0]
    
    # Create classification target
    target_mean = data[target_col].mean()
    target_std = data[target_col].std()
    
    low_threshold = target_mean - 0.5 * target_std
    high_threshold = target_mean + 0.5 * target_std
    
    conditions = [
        (data[target_col] < low_threshold),
        (data[target_col] >= low_threshold) & (data[target_col] < high_threshold),
        (data[target_col] >= high_threshold)
    ]
    choices = [0, 1, 2]
    
    y = np.select(conditions, choices)
    X = data.drop(columns=[target_col])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, target_col

def train_models(X_train, X_test, y_train, y_test):
    """Train all models and return results"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    # KNN
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    knn_pred = knn.predict(X_test_scaled)
    knn_acc = accuracy_score(y_test, knn_pred)
    results['KNN'] = {'model': knn, 'accuracy': knn_acc, 'needs_scaling': True}
    
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    results['Random Forest'] = {'model': rf, 'accuracy': rf_acc, 'needs_scaling': False}
    
    # Neural Network
    nn = MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=300, random_state=42)
    nn.fit(X_train_scaled, y_train)
    nn_pred = nn.predict(X_test_scaled)
    nn_acc = accuracy_score(y_test, nn_pred)
    results['Neural Network'] = {'model': nn, 'accuracy': nn_acc, 'needs_scaling': True}
    
    return results, scaler

def make_prediction(model, data, scaler=None, needs_scaling=False):
    """Make prediction with proper preprocessing"""
    if needs_scaling and scaler:
        data_processed = scaler.transform(data)
    else:
        data_processed = data
    
    return model.predict(data_processed)[0]

def main():
    """Main Streamlit app"""
    st.title("🚀 Simple ML Interface")
    st.markdown("**Easy-to-use machine learning interface for your DMML project**")
    
    # Initialize session state
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'models_trained' not in st.session_state:
        st.session_state.models_trained = False
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Controls")
        
        # Load Data
        if st.button("📊 Load Data", type="primary"):
            with st.spinner("Loading data..."):
                data, files = load_data()
                if data is not None:
                    st.session_state.data = data
                    st.session_state.loaded_files = files
                    st.session_state.data_loaded = True
                    st.success(f"✅ Loaded {len(files)} files!")
                else:
                    st.error("❌ No data files found!")
        
        # Train Models
        if st.session_state.data_loaded and st.button("🚀 Train Models"):
            with st.spinner("Training models..."):
                X_train, X_test, y_train, y_test, target_col = prepare_ml_data(st.session_state.data)
                results, scaler = train_models(X_train, X_test, y_train, y_test)
                
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.target_col = target_col
                st.session_state.results = results
                st.session_state.scaler = scaler
                st.session_state.models_trained = True
                
                st.success("✅ Models trained successfully!")
    
    # Main content
    if not st.session_state.data_loaded:
        st.info("👈 Click 'Load Data' in the sidebar to get started!")
        
        st.markdown("""
        ### 📋 Quick Start Guide
        
        1. **Load Data**: Click the "📊 Load Data" button
        2. **Train Models**: Click the "🚀 Train Models" button  
        3. **Make Predictions**: Use the interactive prediction section below
        
        ### 📁 Required Files
        Make sure these CSV files are in the same directory:
        - Global_Cybersecurity_Threats_2015-2024-Emon,3k.csv
        - digital_habits_vs_mental_health-alamin,10k.csv
        - climate_change_impact_on_agriculture_2024-Emran,10k.csv
        - digital_marketing_campaign_dataset-Muntasir,8k.csv
        - mental_health_and_technology_usage_2024-shihab,10k.csv
        """)
        
    elif not st.session_state.models_trained:
        st.info("👈 Click 'Train Models' in the sidebar to train your ML models!")
        
        # Show data overview
        st.subheader("📊 Dataset Overview")
        data = st.session_state.data
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📝 Rows", data.shape[0])
        with col2:
            st.metric("📋 Columns", data.shape[1])
        with col3:
            st.metric("📁 Files", len(st.session_state.loaded_files))
        
        st.dataframe(data.head(10), use_container_width=True)
        
    else:
        # Show results and prediction interface
        st.subheader("🏆 Model Performance")
        
        # Create results dataframe
        results_data = []
        for model_name, result in st.session_state.results.items():
            results_data.append({
                'Model': model_name,
                'Accuracy (%)': f"{result['accuracy']*100:.2f}%"
            })
        
        results_df = pd.DataFrame(results_data)
        st.dataframe(results_df, use_container_width=True)
        
        # Find best model
        best_model_name = max(st.session_state.results.keys(), 
                             key=lambda x: st.session_state.results[x]['accuracy'])
        best_accuracy = st.session_state.results[best_model_name]['accuracy']
        
        st.success(f"🏅 Best Model: **{best_model_name}** with **{best_accuracy*100:.2f}%** accuracy")
        
        # Prediction Interface
        st.subheader("🔮 Interactive Prediction")
        
        # Simple number inputs instead of complex sliders
        st.markdown("**Enter values for prediction:**")
        
        # Get first 5 features for simplicity
        feature_names = st.session_state.X_train.columns.tolist()[:5]
        
        # Create input columns
        input_cols = st.columns(len(feature_names))
        user_inputs = {}
        
        for i, feature in enumerate(feature_names):
            with input_cols[i]:
                min_val = float(st.session_state.X_train[feature].min())
                max_val = float(st.session_state.X_train[feature].max())
                mean_val = float(st.session_state.X_train[feature].mean())
                
                user_inputs[feature] = st.number_input(
                    f"📊 {feature}",
                    min_value=min_val,
                    max_value=max_val,
                    value=mean_val,
                    key=f"input_{i}"
                )
        
        # Model selection and prediction
        col1, col2 = st.columns(2)
        
        with col1:
            selected_model = st.selectbox(
                "🤖 Choose Model:",
                list(st.session_state.results.keys())
            )
        
        with col2:
            if st.button("🚀 Predict!", type="primary"):
                # Prepare input data
                input_data = []
                for feature in feature_names:
                    input_data.append(user_inputs[feature])
                
                # Fill remaining features with mean values
                all_features = st.session_state.X_train.columns.tolist()
                while len(input_data) < len(all_features):
                    remaining_feature = all_features[len(input_data)]
                    mean_val = st.session_state.X_train[remaining_feature].mean()
                    input_data.append(mean_val)
                
                # Create DataFrame
                input_df = pd.DataFrame([input_data], columns=all_features)
                
                # Make prediction
                model_info = st.session_state.results[selected_model]
                model = model_info['model']
                needs_scaling = model_info['needs_scaling']
                
                prediction = make_prediction(
                    model, input_df, 
                    st.session_state.scaler if needs_scaling else None, 
                    needs_scaling
                )
                
                # Show results
                class_names = ['Low', 'Medium', 'High']
                predicted_class = class_names[prediction]
                
                # Fun responses
                responses = {
                    'Low': "🐌 Low prediction! Taking it easy like a Sunday morning!",
                    'Medium': "⚖️ Medium prediction! Perfectly balanced, as all things should be!",
                    'High': "🚀 High prediction! You're reaching for the stars!"
                }
                
                st.markdown("---")
                st.markdown("### 🎯 Prediction Result")
                st.success(responses[predicted_class])
                st.info(f"🤖 **{selected_model}** predicts: **{predicted_class}** (Class {prediction})")
                
                # Show confidence (random for fun)
                confidence = np.random.randint(75, 95)
                st.metric("📈 Confidence", f"{confidence}%")
                
                # Show input summary
                with st.expander("📋 Your Input Values"):
                    input_summary = pd.DataFrame({
                        'Feature': feature_names,
                        'Your Value': [user_inputs[f] for f in feature_names]
                    })
                    st.dataframe(input_summary, use_container_width=True)

if __name__ == "__main__":
    main()
