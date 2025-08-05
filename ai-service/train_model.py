import json
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from detector import AIDetector

def load_data(filepath):
    """Load data from JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data

def extract_features_from_samples(samples, detector):
    """Extract features from text samples."""
    features = []
    labels = []
    
    for sample in samples:
        text_features = detector.extract_features(sample['text'])
        features.append(text_features)
        labels.append(sample['label'])
    
    return np.array(features), np.array(labels)

def train_model():
    """Train the AI detection model."""
    print("Training AI detection model...")
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Initialize detector for feature extraction
    detector = AIDetector()
    
    # Load training data
    train_data = load_data('data/train_data.json')
    test_data = load_data('data/test_data.json')
    
    print(f"Loaded {len(train_data)} training samples")
    print(f"Loaded {len(test_data)} test samples")
    
    # Extract features
    print("Extracting features...")
    X_train, y_train = extract_features_from_samples(train_data, detector)
    X_test, y_test = extract_features_from_samples(test_data, detector)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest model
    print("\nTraining Random Forest classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    rf_model.fit(X_train_scaled, y_train)
    
    # Evaluate Random Forest
    rf_predictions = rf_model.predict(X_test_scaled)
    rf_accuracy = accuracy_score(y_test, rf_predictions)
    print(f"Random Forest Accuracy: {rf_accuracy:.3f}")
    
    # Train Logistic Regression model
    print("\nTraining Logistic Regression classifier...")
    lr_model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    lr_model.fit(X_train_scaled, y_train)
    
    # Evaluate Logistic Regression
    lr_predictions = lr_model.predict(X_test_scaled)
    lr_accuracy = accuracy_score(y_test, lr_predictions)
    print(f"Logistic Regression Accuracy: {lr_accuracy:.3f}")
    
    # Choose the best model
    if rf_accuracy >= lr_accuracy:
        best_model = rf_model
        best_model_name = "Random Forest"
        best_accuracy = rf_accuracy
        best_predictions = rf_predictions
    else:
        best_model = lr_model
        best_model_name = "Logistic Regression"
        best_accuracy = lr_accuracy
        best_predictions = lr_predictions
    
    print(f"\n{'='*50}")
    print(f"Best Model: {best_model_name} (Accuracy: {best_accuracy:.3f})")
    print(f"{'='*50}")
    
    # Print detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, best_predictions, 
                              target_names=['Human', 'AI-Generated']))
    
    # Print confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, best_predictions)
    print(f"True Negatives (Human correctly classified): {cm[0][0]}")
    print(f"False Positives (Human classified as AI): {cm[0][1]}")
    print(f"False Negatives (AI classified as Human): {cm[1][0]}")
    print(f"True Positives (AI correctly classified): {cm[1][1]}")
    
    # Save the best model and scaler
    print("\nSaving model and scaler...")
    joblib.dump(best_model, 'models/ai_detector_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # Save model info
    model_info = {
        'model_type': best_model_name,
        'accuracy': float(best_accuracy),
        'features': [
            'avg_sentence_length',
            'punctuation_ratio',
            'unique_word_ratio',
            'avg_word_length',
            'sentence_variance',
            'question_ratio',
            'first_person_ratio',
            'complex_word_ratio',
            'comma_density',
            'exclamation_ratio'
        ]
    }
    
    with open('models/model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("Model training complete!")
    print("Models saved to models/ directory")

if __name__ == "__main__":
    # Check if data exists
    if not os.path.exists('data/train_data.json'):
        print("Training data not found. Please run generate_training_data.py first.")
        exit(1)
    
    train_model()