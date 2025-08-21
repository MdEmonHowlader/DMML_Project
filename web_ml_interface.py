#!/usr/bin/env python3
"""
Web-based Machine Learning Interface using Streamlit
Run with: streamlit run web_ml_interface.py

This creates a browser-based interface for your ML project
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="ML Interface",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

class WebMLInterface:
    """Web-based ML interface using Streamlit"""
    
    def __init__(self):
        if 'data_loaded' not in st.session_state:
            st.session_state.data_loaded = False
        if 'models_trained' not in st.session_state:
            st.session_state.models_trained = False
        if 'models' not in st.session_state:
            st.session_state.models = {}
        if 'results' not in st.session_state:
            st.session_state.results = {}

    def load_data(self):
        """Load and prepare datasets"""
        with st.spinner('Loading datasets...'):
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
                    st.warning(f"⚠️ {dataset} not found")
                    continue
            
            if not dataframes:
                st.error("❌ No datasets found!")
                return None
                
            # Combine and clean
            combined_df = pd.concat(dataframes, axis=1)
            
            # Reduce size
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
            
            # Keep only numerical columns for simplicity
            numerical_data = data.select_dtypes(include=[np.number])
            
            st.session_state.data = numerical_data
            st.session_state.loaded_files = loaded_files
            st.session_state.data_loaded = True
            
            return numerical_data

    def prepare_ml_data(self):
        """Prepare features and target for ML"""
        data = st.session_state.data
        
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
        
        st.session_state.X_train = X_train
        st.session_state.X_test = X_test
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test
        st.session_state.target_col = target_col
        
        return X_train, X_test, y_train, y_test

    def train_model(self, model_type):
        """Train a specific model"""
        X_train = st.session_state.X_train
        X_test = st.session_state.X_test
        y_train = st.session_state.y_train
        y_test = st.session_state.y_test
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        if model_type == "KNN":
            model = KNeighborsClassifier(n_neighbors=5)
            model.fit(X_train_scaled, y_train)
            predictions = model.predict(X_test_scaled)
            needs_scaling = True
            
        elif model_type == "Random Forest":
            model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            needs_scaling = False
            
        elif model_type == "Neural Network":
            model = MLPClassifier(
                hidden_layer_sizes=(64, 32, 16),
                max_iter=300,
                random_state=42,
                early_stopping=True
            )
            model.fit(X_train_scaled, y_train)
            predictions = model.predict(X_test_scaled)
            needs_scaling = True
        
        accuracy = accuracy_score(y_test, predictions)
        
        # Store results
        st.session_state.models[model_type] = model
        st.session_state.results[model_type] = {
            'accuracy': accuracy,
            'predictions': predictions,
            'needs_scaling': needs_scaling
        }
        
        if model_type == "Random Forest":
            st.session_state.scaler = scaler
        
        return accuracy, predictions

def main():
    """Main Streamlit app"""
    st.title("🤖 Machine Learning Interface")
    st.markdown("A simplified web interface for your DMML project")
    
    ml = WebMLInterface()
    
    # Sidebar
    st.sidebar.title("🎛️ Control Panel")
    
    # Data Loading Section
    st.sidebar.header("📊 Data Management")
    
    if st.sidebar.button("🔄 Load Data", type="primary"):
        data = ml.load_data()
        if data is not None:
            st.sidebar.success(f"✅ Data loaded! Shape: {data.shape}")
    
    if st.session_state.data_loaded:
        st.sidebar.info(f"📁 Files loaded: {len(st.session_state.loaded_files)}")
        
        # Prepare ML data
        if st.sidebar.button("🎯 Prepare ML Data"):
            ml.prepare_ml_data()
            st.sidebar.success("✅ ML data prepared!")
    
    # Model Training Section
    if st.session_state.data_loaded:
        st.sidebar.header("🚀 Model Training")
        
        model_options = ["KNN", "Random Forest", "Neural Network"]
        
        for model_type in model_options:
            if st.sidebar.button(f"Train {model_type}"):
                with st.spinner(f'Training {model_type}...'):
                    accuracy, predictions = ml.train_model(model_type)
                st.sidebar.success(f"✅ {model_type}: {accuracy*100:.2f}%")
    
    # Main content area
    if st.session_state.data_loaded:
        # Data Overview Tab
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🏆 Model Results", "📈 Detailed Analysis", "🔮 Predictions"])
        
        with tab1:
            st.header("Dataset Overview")
            data = st.session_state.data
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Rows", data.shape[0])
            with col2:
                st.metric("Columns", data.shape[1])
            with col3:
                st.metric("Missing Values", data.isnull().sum().sum())
            with col4:
                st.metric("Data Types", len(data.dtypes.unique()))
            
            # Show sample data
            st.subheader("Sample Data")
            st.dataframe(data.head(10))
            
            # Basic statistics
            st.subheader("Basic Statistics")
            st.dataframe(data.describe())
        
        with tab2:
            st.header("Model Performance Comparison")
            
            if st.session_state.results:
                # Create comparison dataframe
                comparison_data = []
                for model_name, result in st.session_state.results.items():
                    comparison_data.append({
                        'Model': model_name,
                        'Accuracy (%)': result['accuracy'] * 100
                    })
                
                comparison_df = pd.DataFrame(comparison_data)
                comparison_df = comparison_df.sort_values('Accuracy (%)', ascending=False)
                
                # Display table
                st.dataframe(comparison_df, use_container_width=True)
                
                # Create visualization
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                
                # Bar plot
                colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
                bars = ax1.bar(comparison_df['Model'], comparison_df['Accuracy (%)'], 
                              color=colors[:len(comparison_df)])
                ax1.set_title('Model Accuracy Comparison')
                ax1.set_ylabel('Accuracy (%)')
                ax1.tick_params(axis='x', rotation=45)
                
                # Add value labels
                for bar in bars:
                    height = bar.get_height()
                    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                            f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')
                
                # Pie chart
                ax2.pie(comparison_df['Accuracy (%)'], labels=comparison_df['Model'], 
                       autopct='%1.2f%%', colors=colors[:len(comparison_df)])
                ax2.set_title('Accuracy Distribution')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Best model
                best_model = comparison_df.iloc[0]['Model']
                best_accuracy = comparison_df.iloc[0]['Accuracy (%)']
                st.success(f"🏆 Best Model: **{best_model}** with **{best_accuracy:.2f}%** accuracy")
            
            else:
                st.info("Train some models to see results here!")
        
        with tab3:
            st.header("Detailed Model Analysis")
            
            if st.session_state.results:
                selected_model = st.selectbox("Choose model to analyze:", 
                                             list(st.session_state.results.keys()))
                
                if selected_model:
                    result = st.session_state.results[selected_model]
                    predictions = result['predictions']
                    y_test = st.session_state.y_test
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Classification Report")
                        report = classification_report(y_test, predictions, output_dict=True)
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df)
                    
                    with col2:
                        st.subheader("Confusion Matrix")
                        cm = confusion_matrix(y_test, predictions)
                        
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                        ax.set_title(f'{selected_model} - Confusion Matrix')
                        ax.set_ylabel('True Label')
                        ax.set_xlabel('Predicted Label')
                        st.pyplot(fig)
                    
                    # Feature importance for Random Forest
                    if selected_model == "Random Forest":
                        st.subheader("Feature Importance")
                        model = st.session_state.models[selected_model]
                        feature_importance = pd.DataFrame({
                            'feature': st.session_state.X_train.columns,
                            'importance': model.feature_importances_
                        }).sort_values('importance', ascending=False)
                        
                        top_features = feature_importance.head(15)
                        
                        fig, ax = plt.subplots(figsize=(10, 8))
                        ax.barh(range(len(top_features)), top_features['importance'])
                        ax.set_yticks(range(len(top_features)))
                        ax.set_yticklabels(top_features['feature'])
                        ax.set_xlabel('Feature Importance')
                        ax.set_title('Top 15 Feature Importance')
                        ax.invert_yaxis()
                        plt.tight_layout()
                        st.pyplot(fig)
            
            else:
                st.info("Train some models to see detailed analysis here!")
        
        with tab4:
            st.header("🔮 Make Predictions")
            
            if st.session_state.models:
                # Create two columns for different prediction methods
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🎯 Sample Predictions")
                    selected_model = st.selectbox("Choose model for sample prediction:", 
                                                 list(st.session_state.models.keys()),
                                                 key="sample_pred_model")
                    
                    if st.button("🔮 Make Sample Predictions"):
                        model = st.session_state.models[selected_model]
                        needs_scaling = st.session_state.results[selected_model]['needs_scaling']
                        
                        # Use sample test data
                        X_test = st.session_state.X_test.head(5)
                        
                        if needs_scaling:
                            scaler = StandardScaler()
                            scaler.fit(st.session_state.X_train)
                            X_test_processed = scaler.transform(X_test)
                        else:
                            X_test_processed = X_test
                        
                        predictions = model.predict(X_test_processed)
                        
                        st.subheader(f"Predictions using {selected_model}")
                        
                        class_names = ['Low', 'Medium', 'High']
                        results_df = pd.DataFrame({
                            'Sample': [f"Sample {i+1}" for i in range(len(predictions))],
                            'Predicted Class': predictions,
                            'Class Name': [class_names[pred] for pred in predictions]
                        })
                        
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Prediction distribution
                        fig, ax = plt.subplots(figsize=(8, 5))
                        pred_counts = pd.Series(predictions).value_counts().sort_index()
                        ax.bar([class_names[i] for i in pred_counts.index], pred_counts.values)
                        ax.set_title('Prediction Distribution')
                        ax.set_ylabel('Count')
                        st.pyplot(fig)
                
                with col2:
                    st.subheader("🎮 Interactive Prediction")
                    st.markdown("**Input your own data for prediction!**")
                    
                    # Model selection for user input
                    user_model = st.selectbox("Choose your AI fortune teller:", 
                                            list(st.session_state.models.keys()),
                                            key="user_pred_model")
                    
                    # Get feature names (limit to first 10 for user-friendliness)
                    feature_names = st.session_state.X_train.columns.tolist()[:10]
                    
                    st.markdown("🎲 **Enter values for prediction (or use sliders for fun!):**")
                    
                    # Initialize random values in session state if not exists
                    if 'random_values' not in st.session_state:
                        st.session_state.random_values = {}
                        for feature in feature_names:
                            min_val = float(st.session_state.X_train[feature].min())
                            max_val = float(st.session_state.X_train[feature].max())
                            mean_val = float(st.session_state.X_train[feature].mean())
                            st.session_state.random_values[feature] = mean_val
                    
                    user_inputs = {}
                    
                    # Create input fields for each feature
                    for i, feature in enumerate(feature_names):
                        # Get min and max values for this feature
                        min_val = float(st.session_state.X_train[feature].min())
                        max_val = float(st.session_state.X_train[feature].max())
                        
                        # Use random value if available, otherwise use mean
                        default_val = st.session_state.random_values.get(feature, 
                                     float(st.session_state.X_train[feature].mean()))
                        
                        # Create a slider for each feature
                        user_inputs[feature] = st.slider(
                            f"🔢 {feature}",
                            min_value=min_val,
                            max_value=max_val,
                            value=default_val,
                            key=f"slider_{feature}_{i}"
                        )
                    
                    # Random button for fun
                    col_random, col_predict = st.columns(2)
                    
                    with col_random:
                        if st.button("🎰 Generate Random Values"):
                            # Generate new random values and store them
                            for feature in feature_names:
                                min_val = float(st.session_state.X_train[feature].min())
                                max_val = float(st.session_state.X_train[feature].max())
                                random_val = np.random.uniform(min_val, max_val)
                                st.session_state.random_values[feature] = random_val
                            
                            # Show success message
                            st.success("🎲 Random values generated! Please refresh sliders by moving them slightly.")
                            st.info("💡 Tip: Move any slider slightly to see the new random values take effect!")
                            st.rerun()
                    
                    with col_predict:
                        if st.button("🚀 Predict My Data!", type="primary"):
                            # Prepare user data
                            user_data = []
                            
                            # Add user inputs
                            for feature in feature_names:
                                user_data.append(user_inputs[feature])
                            
                            # Fill remaining features with mean values
                            all_features = st.session_state.X_train.columns.tolist()
                            while len(user_data) < len(all_features):
                                remaining_feature = all_features[len(user_data)]
                                mean_val = st.session_state.X_train[remaining_feature].mean()
                                user_data.append(mean_val)
                            
                            # Create DataFrame
                            user_df = pd.DataFrame([user_data], columns=all_features)
                            
                            # Make prediction
                            model = st.session_state.models[user_model]
                            needs_scaling = st.session_state.results[user_model]['needs_scaling']
                            
                            if needs_scaling:
                                scaler = StandardScaler()
                                scaler.fit(st.session_state.X_train)
                                user_data_processed = scaler.transform(user_df)
                            else:
                                user_data_processed = user_df
                            
                            prediction = model.predict(user_data_processed)[0]
                            
                            # Generate funny response
                            class_names = ['Low', 'Medium', 'High']
                            predicted_class = class_names[prediction]
                            
                            funny_responses = {
                                'Low': [
                                    "🐌 Your result is 'Low'! Like a turtle in a marathon - slow and steady wins the race!",
                                    "🍃 'Low' it is! You're like a zen master - keeping things chill and minimal!",
                                    "🎯 'Low' prediction! You're the human equivalent of energy-saving mode!",
                                    "🌱 'Low' category! Like a seed waiting to sprout into something amazing!"
                                ],
                                'Medium': [
                                    "🌊 'Medium' is the verdict! You're like the perfect cup of coffee - just right!",
                                    "⚖️ 'Medium' prediction! Perfectly balanced, as all things should be!",
                                    "🎪 'Medium' category! You're the Goldilocks of data - not too hot, not too cold!",
                                    "🎯 'Medium' it is! You've achieved the mathematical equivalent of 'meh' - and that's beautiful!"
                                ],
                                'High': [
                                    "🚀 'High' prediction! You're like a rocket ship headed to Mars!",
                                    "⚡ 'High' category! Your data is more energetic than a toddler on sugar!",
                                    "🎆 'High' result! Fireworks are going off in the algorithm's brain!",
                                    "🌟 'High' prediction! You've made the AI do a happy dance!"
                                ]
                            }
                            
                            # Model-specific comments
                            model_comments = {
                                'KNN': "🏠 KNN whispers: 'I consulted my 5 closest data neighbors...'",
                                'Random Forest': "🌳 Random Forest declares: 'The wisdom of 100 trees has spoken...'",
                                'Neural Network': "🧠 Neural Network buzzes: 'My digital brain neurons are firing...'"
                            }
                            
                            # Display results with entertainment
                            st.markdown("---")
                            st.markdown("### 🎭 THE AI ORACLE HAS SPOKEN! 🔮")
                            
                            # Show funny response
                            selected_response = np.random.choice(funny_responses[predicted_class])
                            st.success(selected_response)
                            
                            # Show model comment
                            model_comment = model_comments.get(user_model, "🤖 The AI says:")
                            st.info(model_comment)
                            
                            # Technical details - using simple layout instead of nested columns
                            st.markdown("**📊 Prediction Results:**")
                            confidence = np.random.randint(75, 99)
                            
                            result_text = f"""
                            - 🎯 **Prediction**: Class {prediction}
                            - 📊 **Category**: {predicted_class}
                            - 📈 **Confidence**: {confidence}%*
                            """
                            st.markdown(result_text)
                            st.caption("*Confidence is randomly generated for entertainment purposes!")
                            
                            # Fortune cookie
                            fortune_cookies = [
                                "🥠 Fortune cookie says: Your future is as bright as your screen right now!",
                                "🥠 Ancient wisdom: The best predictions are the ones that make you smile!",
                                "🥠 Data prophecy: You will soon encounter more numbers in your life!",
                                "🥠 Silicon valley saying: May your algorithms be swift and your data be clean!"
                            ]
                            
                            st.info(np.random.choice(fortune_cookies))
                            
                            # Show input summary
                            with st.expander("📋 Your Input Summary"):
                                input_summary = pd.DataFrame({
                                    'Feature': feature_names,
                                    'Your Value': [user_inputs[f] for f in feature_names]
                                })
                                st.dataframe(input_summary)
            
            else:
                st.info("Train some models to make predictions!")
    
    else:
        st.info("👆 Click 'Load Data' in the sidebar to get started!")
        
        # Instructions
        st.markdown("""
        ## 📋 Instructions
        
        1. **Load Data**: Click the "Load Data" button in the sidebar
        2. **Prepare ML Data**: Process the data for machine learning
        3. **Train Models**: Train KNN, Random Forest, or Neural Network models
        4. **Compare Results**: View model performance in the tabs above
        5. **Analyze**: Get detailed analysis of your best models
        6. **Predict**: Make predictions on new data
        
        ## 📁 Required Files
        Make sure these CSV files are in the same directory:
        - Global_Cybersecurity_Threats_2015-2024-Emon,3k.csv
        - digital_habits_vs_mental_health-alamin,10k.csv
        - climate_change_impact_on_agriculture_2024-Emran,10k.csv
        - digital_marketing_campaign_dataset-Muntasir,8k.csv
        - mental_health_and_technology_usage_2024-shihab,10k.csv
        """)


if __name__ == "__main__":
    main()
