#!/usr/bin/env python3
"""
Simple Machine Learning Interface
A simplified version of the DMML Project for easy interaction with ML models

Author: Based on DMML Project
Date: August 2025
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class SimpleMLInterface:
    """
    A simplified interface for machine learning model training and prediction
    """
    
    def __init__(self):
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        
    def load_and_prepare_data(self):
        """
        Load datasets and prepare them for machine learning
        """
        print("🔄 Loading and preparing data...")
        print("=" * 50)
        
        try:
            # Load all datasets
            datasets = [
                "Global_Cybersecurity_Threats_2015-2024-Emon,3k.csv",
                "digital_habits_vs_mental_health-alamin,10k.csv", 
                "climate_change_impact_on_agriculture_2024-Emran,10k.csv",
                "digital_marketing_campaign_dataset-Muntasir,8k.csv",
                "mental_health_and_technology_usage_2024-shihab,10k.csv"
            ]
            
            dataframes = []
            for i, dataset in enumerate(datasets, 1):
                try:
                    df = pd.read_csv(dataset)
                    dataframes.append(df)
                    print(f"✅ Dataset {i} loaded: {df.shape}")
                except FileNotFoundError:
                    print(f"⚠️ Dataset {i} not found: {dataset}")
                    continue
            
            if not dataframes:
                print("❌ No datasets found!")
                return False
                
            # Combine datasets
            combined_df = pd.concat(dataframes, axis=1)
            print(f"📊 Combined dataset shape: {combined_df.shape}")
            
            # Reduce size for easier processing
            self.data = combined_df.head(3000).copy()
            print(f"📉 Reduced dataset shape: {self.data.shape}")
            
            # Clean the data
            self._clean_data()
            
            # Prepare features and target
            self._prepare_features_target()
            
            print("✅ Data preparation completed!")
            return True
            
        except Exception as e:
            print(f"❌ Error loading data: {str(e)}")
            return False
    
    def _clean_data(self):
        """
        Clean and preprocess the data
        """
        print("\n🧹 Cleaning data...")
        
        # Remove duplicate columns
        self.data = self.data.loc[:, ~self.data.columns.duplicated()]
        
        # Drop columns with too many missing values (>50%)
        threshold = len(self.data) * 0.5
        self.data = self.data.dropna(thresh=threshold, axis=1)
        
        # Handle missing values
        for col in self.data.columns:
            if self.data[col].dtype == 'object':
                # Categorical: fill with mode
                mode_val = self.data[col].mode()
                if len(mode_val) > 0:
                    self.data[col] = self.data[col].fillna(mode_val[0])
                else:
                    self.data[col] = self.data[col].fillna("Unknown")
            else:
                # Numerical: fill with median
                self.data[col] = self.data[col].fillna(self.data[col].median())
        
        # Encode categorical variables
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if self.data[col].nunique() <= 10:  # Label encoding for low cardinality
                le = LabelEncoder()
                self.data[col] = le.fit_transform(self.data[col].astype(str))
            else:  # Drop high cardinality columns for simplicity
                self.data = self.data.drop(columns=[col])
        
        print(f"   • Final cleaned shape: {self.data.shape}")
        print(f"   • Missing values: {self.data.isnull().sum().sum()}")
    
    def _prepare_features_target(self):
        """
        Prepare features (X) and target variable (y)
        """
        print("\n🎯 Preparing features and target...")
        
        # Select numerical columns only
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        self.data = self.data[numerical_cols]
        
        # Find suitable target variable
        target_col = None
        for col in numerical_cols:
            unique_vals = self.data[col].nunique()
            if 5 < unique_vals < 100:
                target_col = col
                break
        
        if target_col is None:
            target_col = numerical_cols[0]  # Use first column as fallback
        
        print(f"   • Selected target variable: {target_col}")
        
        # Create classification labels (0, 1, 2) from target variable
        target_mean = self.data[target_col].mean()
        target_std = self.data[target_col].std()
        
        low_threshold = target_mean - 0.5 * target_std
        high_threshold = target_mean + 0.5 * target_std
        
        conditions = [
            (self.data[target_col] < low_threshold),
            (self.data[target_col] >= low_threshold) & (self.data[target_col] < high_threshold),
            (self.data[target_col] >= high_threshold)
        ]
        choices = [0, 1, 2]  # Low, Medium, High
        
        y = np.select(conditions, choices)
        X = self.data.drop(columns=[target_col])
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"   • Features: {self.X_train.shape[1]}")
        print(f"   • Training samples: {self.X_train.shape[0]}")
        print(f"   • Testing samples: {self.X_test.shape[0]}")
        print(f"   • Classes: {np.unique(y)}")
    
    def train_all_models(self):
        """
        Train all three models: KNN, Random Forest, and DNN
        """
        print("\n🚀 Training all models...")
        print("=" * 50)
        
        if self.X_train is None:
            print("❌ Data not prepared. Please run load_and_prepare_data() first.")
            return
        
        # Scale data for models that need it
        X_train_scaled = self.scaler.fit_transform(self.X_train)
        X_test_scaled = self.scaler.transform(self.X_test)
        
        # 1. KNN Model
        print("\n1️⃣ Training KNN...")
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train_scaled, self.y_train)
        knn_pred = knn.predict(X_test_scaled)
        knn_accuracy = accuracy_score(self.y_test, knn_pred)
        
        self.models['KNN'] = knn
        self.results['KNN'] = {
            'accuracy': knn_accuracy,
            'predictions': knn_pred,
            'needs_scaling': True
        }
        print(f"   ✅ KNN Accuracy: {knn_accuracy*100:.2f}%")
        
        # 2. Random Forest Model
        print("\n2️⃣ Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf.fit(self.X_train, self.y_train)
        rf_pred = rf.predict(self.X_test)
        rf_accuracy = accuracy_score(self.y_test, rf_pred)
        
        self.models['Random Forest'] = rf
        self.results['Random Forest'] = {
            'accuracy': rf_accuracy,
            'predictions': rf_pred,
            'needs_scaling': False
        }
        print(f"   ✅ Random Forest Accuracy: {rf_accuracy*100:.2f}%")
        
        # 3. Deep Neural Network Model
        print("\n3️⃣ Training DNN...")
        dnn = MLPClassifier(
            hidden_layer_sizes=(64, 32, 16),
            activation='relu',
            solver='adam',
            alpha=0.01,
            max_iter=300,
            random_state=42,
            early_stopping=True
        )
        dnn.fit(X_train_scaled, self.y_train)
        dnn_pred = dnn.predict(X_test_scaled)
        dnn_accuracy = accuracy_score(self.y_test, dnn_pred)
        
        self.models['DNN'] = dnn
        self.results['DNN'] = {
            'accuracy': dnn_accuracy,
            'predictions': dnn_pred,
            'needs_scaling': True
        }
        print(f"   ✅ DNN Accuracy: {dnn_accuracy*100:.2f}%")
        
        print("\n🎉 All models trained successfully!")
    
    def compare_models(self):
        """
        Compare the performance of all models
        """
        if not self.results:
            print("❌ No models trained yet. Please run train_all_models() first.")
            return
        
        print("\n📊 MODEL PERFORMANCE COMPARISON")
        print("=" * 60)
        
        # Create comparison dataframe
        comparison_data = []
        for model_name, result in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy (%)': result['accuracy'] * 100
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Accuracy (%)', ascending=False)
        
        # Display results
        print(comparison_df.to_string(index=False))
        
        # Find best model
        best_model = comparison_df.iloc[0]['Model']
        best_accuracy = comparison_df.iloc[0]['Accuracy (%)']
        print(f"\n🏆 Best Model: {best_model} with {best_accuracy:.2f}% accuracy")
        
        # Create visualization
        plt.figure(figsize=(12, 5))
        
        # Bar plot
        plt.subplot(1, 2, 1)
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        bars = plt.bar(comparison_df['Model'], comparison_df['Accuracy (%)'], 
                      color=colors[:len(comparison_df)])
        plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy (%)')
        plt.xticks(rotation=45)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')
        
        # Pie chart
        plt.subplot(1, 2, 2)
        plt.pie(comparison_df['Accuracy (%)'], labels=comparison_df['Model'], 
                autopct='%1.2f%%', colors=colors[:len(comparison_df)])
        plt.title('Accuracy Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        return comparison_df
    
    def analyze_model(self, model_name):
        """
        Detailed analysis of a specific model
        """
        if model_name not in self.results:
            print(f"❌ Model '{model_name}' not found. Available models: {list(self.results.keys())}")
            return
        
        print(f"\n🔍 DETAILED ANALYSIS: {model_name}")
        print("=" * 60)
        
        result = self.results[model_name]
        predictions = result['predictions']
        
        # Accuracy
        print(f"Accuracy: {result['accuracy']*100:.2f}%")
        
        # Classification Report
        print("\nClassification Report:")
        print(classification_report(self.y_test, predictions))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, predictions)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()
        
        # Feature Importance (if Random Forest)
        if model_name == 'Random Forest':
            model = self.models[model_name]
            feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\nTop 10 Most Important Features:")
            print(feature_importance.head(10).to_string(index=False))
            
            # Plot feature importance
            plt.figure(figsize=(10, 6))
            top_features = feature_importance.head(15)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance')
            plt.title(f'{model_name} - Feature Importance')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.show()
    
    def predict_new_data(self, model_name, new_data=None):
        """
        Make predictions on new data using a trained model
        """
        if model_name not in self.models:
            print(f"❌ Model '{model_name}' not found.")
            return None
        
        if new_data is None:
            # Use a sample from test data
            new_data = self.X_test.head(5)
            print("📝 Using sample test data for prediction...")
        
        model = self.models[model_name]
        needs_scaling = self.results[model_name]['needs_scaling']
        
        # Prepare data
        if needs_scaling:
            new_data_processed = self.scaler.transform(new_data)
        else:
            new_data_processed = new_data
        
        # Make predictions
        predictions = model.predict(new_data_processed)
        
        print(f"\n🎯 Predictions using {model_name}:")
        for i, pred in enumerate(predictions):
            class_names = ['Low', 'Medium', 'High']
            print(f"   Sample {i+1}: Class {pred} ({class_names[pred]})")
        
        return predictions
    
    def interactive_prediction(self):
        """
        Interactive prediction with user input and funny responses
        """
        if not self.models:
            print("❌ No models available. Please train models first.")
            return
        
        print("\n🎮 INTERACTIVE PREDICTION MODE")
        print("=" * 60)
        print("🎯 Let's make some predictions with YOUR data!")
        print("🎭 Prepare for some entertaining results...")
        
        # Get available models
        available_models = list(self.models.keys())
        print(f"\n🤖 Available models: {', '.join(available_models)}")
        
        # Let user choose model
        while True:
            model_choice = input(f"\n🔮 Choose your AI fortune teller ({'/'.join(available_models)}): ").strip()
            if model_choice in available_models:
                break
            print(f"🤔 Hmm, '{model_choice}' doesn't exist. Try again!")
        
        print(f"\n✨ Great choice! {model_choice} is warming up its digital brain...")
        
        # Get feature names for user input
        feature_names = self.X_train.columns.tolist()
        print(f"\n📊 I need {len(feature_names)} magical numbers from you!")
        print("💡 Tip: Just enter any numbers that feel right (or random ones for fun!)")
        
        # Collect user input
        user_data = []
        funny_comments = [
            "🎲 Rolling the dice of destiny...",
            "🧙‍♂️ Consulting the ancient algorithms...",
            "🔍 Analyzing your digital aura...",
            "🎪 The data circus is in town!",
            "🚀 Launching into the prediction dimension...",
            "🎨 Painting a picture with your numbers...",
            "🎵 Your data is singing a beautiful tune...",
            "🌟 The stars are aligning with your input..."
        ]
        
        print(f"\n{np.random.choice(funny_comments)}")
        
        for i, feature in enumerate(feature_names[:10]):  # Limit to first 10 features for simplicity
            while True:
                try:
                    prompt = f"  🔢 Enter value for '{feature}' (or 'random' for surprise): "
                    user_input = input(prompt).strip().lower()
                    
                    if user_input == 'random':
                        # Generate random value based on training data statistics
                        min_val = self.X_train[feature].min()
                        max_val = self.X_train[feature].max()
                        value = np.random.uniform(min_val, max_val)
                        print(f"     🎰 Random magic generated: {value:.2f}")
                    else:
                        value = float(user_input)
                    
                    user_data.append(value)
                    break
                except ValueError:
                    print("     🤪 That's not a number! Try again or type 'random'")
        
        # Fill remaining features with random values if needed
        while len(user_data) < len(feature_names):
            feature = feature_names[len(user_data)]
            min_val = self.X_train[feature].min()
            max_val = self.X_train[feature].max()
            value = np.random.uniform(min_val, max_val)
            user_data.append(value)
        
        # Create DataFrame for prediction
        user_df = pd.DataFrame([user_data], columns=feature_names)
        
        # Make prediction
        model = self.models[model_choice]
        needs_scaling = self.results[model_choice]['needs_scaling']
        
        if needs_scaling:
            user_data_processed = self.scaler.transform(user_df)
        else:
            user_data_processed = user_df
        
        prediction = model.predict(user_data_processed)[0]
        
        # Generate funny response based on prediction
        class_names = ['Low', 'Medium', 'High']
        predicted_class = class_names[prediction]
        
        funny_responses = {
            'Low': [
                "🐌 Your result is 'Low'! Like a turtle in a marathon - slow and steady wins the race!",
                "🍃 'Low' it is! You're like a zen master - keeping things chill and minimal!",
                "🎯 'Low' prediction! You're the human equivalent of energy-saving mode!",
                "🌱 'Low' category! Like a seed waiting to sprout into something amazing!",
                "😴 'Low' result! Even the algorithm is feeling sleepy with your data!"
            ],
            'Medium': [
                "🌊 'Medium' is the verdict! You're like the perfect cup of coffee - just right!",
                "⚖️ 'Medium' prediction! Perfectly balanced, as all things should be!",
                "🎪 'Medium' category! You're the Goldilocks of data - not too hot, not too cold!",
                "🚗 'Medium' result! Cruising in the middle lane like a responsible driver!",
                "🎯 'Medium' it is! You've achieved the mathematical equivalent of 'meh' - and that's beautiful!"
            ],
            'High': [
                "🚀 'High' prediction! You're like a rocket ship headed to Mars!",
                "⚡ 'High' category! Your data is more energetic than a toddler on sugar!",
                "🎆 'High' result! Fireworks are going off in the algorithm's brain!",
                "🦅 'High' it is! Soaring like an eagle in the data sky!",
                "🌟 'High' prediction! You've made the AI do a happy dance!"
            ]
        }
        
        # Display results with entertainment
        print(f"\n{np.random.choice(funny_comments)}")
        print("🎭" + "="*50 + "🎭")
        print("🔮 THE MYSTICAL AI ORACLE HAS SPOKEN! 🔮")
        print("🎭" + "="*50 + "🎭")
        
        selected_response = np.random.choice(funny_responses[predicted_class])
        print(f"\n{selected_response}")
        
        print(f"\n📊 Technical Details:")
        print(f"   🤖 Model used: {model_choice}")
        print(f"   🎯 Prediction: Class {prediction} ({predicted_class})")
        print(f"   📈 Confidence: {np.random.randint(75, 99)}% (totally made up for fun!)")
        
        # Add some extra entertainment
        fortune_cookies = [
            "🥠 Fortune cookie says: Your future is as bright as your screen right now!",
            "🥠 Ancient wisdom: The best predictions are the ones that make you smile!",
            "🥠 Data prophecy: You will soon encounter more numbers in your life!",
            "🥠 Silicon valley saying: May your algorithms be swift and your data be clean!",
            "🥠 Digital fortune: A great discovery awaits you... probably in your next Google search!"
        ]
        
        print(f"\n{np.random.choice(fortune_cookies)}")
        
        # Ask if they want to try again
        while True:
            again = input("\n🎪 Want to try another prediction? (y/n): ").strip().lower()
            if again in ['y', 'yes']:
                self.interactive_prediction()
                break
            elif again in ['n', 'no']:
                print("\n🎉 Thanks for playing with the AI! May your data always be meaningful! 🎈")
                break
            else:
                print("🤔 Please enter 'y' for yes or 'n' for no!")
        
        return prediction
    
    def save_models(self):
        """
        Save all trained models to pickle files
        """
        if not self.models:
            print("❌ No models to save. Please train models first.")
            return
        
        print("\n💾 Saving models...")
        for model_name, model in self.models.items():
            filename = f"{model_name.replace(' ', '_')}_model.pkl"
            try:
                with open(filename, 'wb') as f:
                    pickle.dump(model, f)
                print(f"   ✅ {model_name} saved as {filename}")
            except Exception as e:
                print(f"   ❌ Error saving {model_name}: {e}")
        
        # Save scaler
        try:
            with open('scaler.pkl', 'wb') as f:
                pickle.dump(self.scaler, f)
            print("   ✅ Scaler saved as scaler.pkl")
        except Exception as e:
            print(f"   ❌ Error saving scaler: {e}")
    
    def load_models(self):
        """
        Load saved models from pickle files
        """
        print("\n📂 Loading saved models...")
        model_files = {
            'KNN': 'KNN_model.pkl',
            'Random Forest': 'RandomForest_model.pkl', 
            'DNN': 'DNN_model.pkl'
        }
        
        loaded_count = 0
        for model_name, filename in model_files.items():
            try:
                with open(filename, 'rb') as f:
                    self.models[model_name] = pickle.load(f)
                print(f"   ✅ {model_name} loaded from {filename}")
                loaded_count += 1
            except FileNotFoundError:
                print(f"   ⚠️ {filename} not found")
            except Exception as e:
                print(f"   ❌ Error loading {model_name}: {e}")
        
        # Load scaler
        try:
            with open('scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
            print("   ✅ Scaler loaded")
        except:
            print("   ⚠️ Scaler not found, using new scaler")
        
        print(f"📊 Loaded {loaded_count} models successfully!")
        return loaded_count > 0


def interactive_menu():
    """
    Interactive menu for users to choose what they want to do
    """
    print("🎮 WELCOME TO THE AMAZING ML PLAYGROUND!")
    print("=" * 60)
    print("🎯 What would you like to do today?")
    print()
    print("1️⃣  🤖 Auto-pilot: Run everything automatically (demo mode)")
    print("2️⃣  🎮 Interactive Prediction: Make predictions with YOUR data")
    print("3️⃣  📊 Load existing models and play")
    print("4️⃣  🔍 Analyze a specific model")
    print("5️⃣  🎪 Fun mode: Random predictions with jokes!")
    print("6️⃣  ❌ Exit (boring choice!)")
    print()
    
    while True:
        choice = input("🎯 Enter your choice (1-6): ").strip()
        
        if choice == "1":
            return "auto"
        elif choice == "2":
            return "interactive"
        elif choice == "3":
            return "load_models"
        elif choice == "4":
            return "analyze"
        elif choice == "5":
            return "fun_mode"
        elif choice == "6":
            print("👋 Goodbye! May your data always be clean and your models accurate!")
            return "exit"
        else:
            print("🤔 Hmm, that's not a valid option. Try again!")

def fun_random_predictions(ml):
    """
    Generate random predictions with funny commentary
    """
    if not ml.models:
        print("❌ No models available. Train some models first!")
        return
    
    print("\n🎪 FUN MODE: RANDOM PREDICTION CIRCUS!")
    print("=" * 60)
    print("🎲 Generating completely random data for entertainment...")
    
    # Generate random data
    random_data = []
    feature_names = ml.X_train.columns.tolist()
    
    for feature in feature_names:
        min_val = ml.X_train[feature].min()
        max_val = ml.X_train[feature].max()
        random_val = np.random.uniform(min_val, max_val)
        random_data.append(random_val)
    
    random_df = pd.DataFrame([random_data], columns=feature_names)
    
    # Test all models with random data
    for model_name in ml.models.keys():
        model = ml.models[model_name]
        needs_scaling = ml.results[model_name]['needs_scaling']
        
        if needs_scaling:
            processed_data = ml.scaler.transform(random_df)
        else:
            processed_data = random_df
        
        prediction = model.predict(processed_data)[0]
        class_names = ['Low', 'Medium', 'High']
        
        funny_model_comments = {
            'KNN': [
                "🏠 KNN says: 'I asked my 5 closest neighbors and they said...'",
                "👥 KNN reports: 'Based on local gossip in the data neighborhood...'",
                "🗺️ KNN declares: 'After consulting the data map...'"
            ],
            'Random Forest': [
                "🌳 Random Forest whispers: 'The trees have spoken...'",
                "🌲 Random Forest announces: 'After a democratic vote by 100 trees...'",
                "🏞️ Random Forest proclaims: 'The wisdom of the forest says...'"
            ],
            'DNN': [
                "🧠 Neural Network thinks: 'After deep contemplation through 3 layers...'",
                "⚡ DNN buzzes: 'My artificial synapses are firing and saying...'",
                "🤖 Neural Net computes: 'Beep boop... calculation complete...'"
            ]
        }
        
        comment = np.random.choice(funny_model_comments.get(model_name, ["🤖 The AI says:"]))
        print(f"\n{comment}")
        print(f"   🎯 Prediction: {class_names[prediction]} (Class {prediction})")
    
    # Add some random entertainment
    random_facts = [
        "🎭 Fun fact: This random data has a 0% chance of being meaningful!",
        "🎪 Did you know? Random predictions are 100% more fun than meaningful ones!",
        "🎨 Random insight: Your data just created abstract art in the algorithm's mind!",
        "🎵 Music note: If data were music, this would be jazz - completely unpredictable!",
        "🎲 Casino wisdom: The house always wins, but at least the AI is having fun!"
    ]
    
    print(f"\n{np.random.choice(random_facts)}")


def main():
    """
    Main function with interactive menu
    """
    print("🚀 SIMPLE MACHINE LEARNING INTERFACE")
    print("=" * 60)
    print("🎭 A simplified version of the DMML Project (now with 200% more fun!)")
    print()
    
    # Create interface
    ml = SimpleMLInterface()
    
    while True:
        choice = interactive_menu()
        
        if choice == "exit":
            break
        elif choice == "auto":
            print("\n🤖 AUTO-PILOT MODE ENGAGED!")
            print("🚀 Sit back and watch the magic happen...")
            
            # Load and prepare data
            if ml.load_and_prepare_data():
                # Train models
                ml.train_all_models()
                
                # Compare models
                comparison = ml.compare_models()
                
                # Analyze best model
                if not comparison.empty:
                    best_model = comparison.iloc[0]['Model']
                    ml.analyze_model(best_model)
                
                # Make sample predictions
                print("\n🔮 Making sample predictions...")
                for model_name in ml.models.keys():
                    ml.predict_new_data(model_name)
                
                # Save models
                ml.save_models()
                
                print("\n✅ Auto-pilot mission completed successfully!")
            else:
                print("❌ Failed to load data. Please check if CSV files are in the current directory.")
        
        elif choice == "interactive":
            if not ml.models:
                print("\n🔄 No models found. Let me train them first...")
                if ml.load_and_prepare_data():
                    ml.train_all_models()
                else:
                    print("❌ Cannot load data. Check your CSV files.")
                    continue
            ml.interactive_prediction()
        
        elif choice == "load_models":
            print("\n📂 Attempting to load saved models...")
            if ml.load_models():
                print("🎉 Models loaded! You can now make predictions.")
                ml.interactive_prediction()
            else:
                print("❌ No saved models found. Train some models first by choosing option 1.")
        
        elif choice == "analyze":
            if not ml.models:
                print("❌ No models available. Train or load models first.")
                continue
            
            available_models = list(ml.models.keys())
            print(f"\n🔍 Available models: {', '.join(available_models)}")
            
            while True:
                model_choice = input("🎯 Which model to analyze? ").strip()
                if model_choice in available_models:
                    ml.analyze_model(model_choice)
                    break
                else:
                    print(f"🤔 Model '{model_choice}' not found. Try: {', '.join(available_models)}")
        
        elif choice == "fun_mode":
            if not ml.models:
                print("\n🔄 No models found. Let me train them first for the fun...")
                if ml.load_and_prepare_data():
                    ml.train_all_models()
                else:
                    print("❌ Cannot load data. Check your CSV files.")
                    continue
            fun_random_predictions(ml)
        
        # Ask if user wants to continue
        while True:
            continue_choice = input("\n🎪 Want to do something else? (y/n): ").strip().lower()
            if continue_choice in ['y', 'yes']:
                break
            elif continue_choice in ['n', 'no']:
                print("\n🎉 Thanks for using the ML Playground! 🎈")
                print("🌟 Remember: Life is too short for boring predictions!")
                return
            else:
                print("🤔 Please enter 'y' for yes or 'n' for no!")


if __name__ == "__main__":
    main()
