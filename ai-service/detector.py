import nltk
import numpy as np
import joblib
import re
from typing import Dict, List, Tuple
import os

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class AIDetector:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model and scaler."""
        model_path = 'models/ai_detector_model.pkl'
        scaler_path = 'models/scaler.pkl'
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
        else:
            print("Warning: Model not found. Please train the model first.")
    
    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None and self.scaler is not None
    
    def extract_features(self, text: str) -> np.ndarray:
        """Extract stylometric features from text."""
        # Basic preprocessing
        sentences = nltk.sent_tokenize(text)
        words = nltk.word_tokenize(text.lower())
        
        # Feature 1: Average sentence length
        avg_sentence_length = np.mean([len(nltk.word_tokenize(sent)) for sent in sentences]) if sentences else 0
        
        # Feature 2: Punctuation ratio
        punctuation_count = len([char for char in text if char in '.,;:!?"\''])
        punctuation_ratio = punctuation_count / len(text) if len(text) > 0 else 0
        
        # Feature 3: Unique word ratio
        unique_words = set(words)
        unique_word_ratio = len(unique_words) / len(words) if words else 0
        
        # Feature 4: Average word length
        avg_word_length = np.mean([len(word) for word in words]) if words else 0
        
        # Feature 5: Sentence variance
        sentence_lengths = [len(nltk.word_tokenize(sent)) for sent in sentences]
        sentence_variance = np.var(sentence_lengths) if sentence_lengths else 0
        
        # Feature 6: Question mark ratio
        question_marks = text.count('?')
        question_ratio = question_marks / len(sentences) if sentences else 0
        
        # Feature 7: First person pronoun ratio
        first_person_pronouns = ['i', 'me', 'my', 'mine', 'we', 'us', 'our', 'ours']
        first_person_count = sum(1 for word in words if word in first_person_pronouns)
        first_person_ratio = first_person_count / len(words) if words else 0
        
        # Feature 8: Complex word ratio (words > 6 characters)
        complex_words = [word for word in words if len(word) > 6]
        complex_word_ratio = len(complex_words) / len(words) if words else 0
        
        # Feature 9: Comma density
        comma_count = text.count(',')
        comma_density = comma_count / len(sentences) if sentences else 0
        
        # Feature 10: Exclamation ratio
        exclamation_count = text.count('!')
        exclamation_ratio = exclamation_count / len(sentences) if sentences else 0
        
        features = np.array([
            avg_sentence_length,
            punctuation_ratio,
            unique_word_ratio,
            avg_word_length,
            sentence_variance,
            question_ratio,
            first_person_ratio,
            complex_word_ratio,
            comma_density,
            exclamation_ratio
        ])
        
        return features
    
    def detect(self, text: str) -> Dict[str, any]:
        """Detect if text is AI-generated."""
        if not self.is_model_loaded():
            # Fallback to rule-based detection
            return self._rule_based_detection(text)
        
        # Extract features
        features = self.extract_features(text).reshape(1, -1)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Get prediction and probability
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0]
        
        # Get confidence (probability of the predicted class)
        confidence = float(max(probability))
        is_ai_generated = bool(prediction == 1)
        
        # Generate explanation
        explanation = self._generate_explanation(features[0], is_ai_generated, confidence)
        
        return {
            "is_ai_generated": is_ai_generated,
            "confidence": round(confidence, 3),
            "explanation": explanation
        }
    
    def _rule_based_detection(self, text: str) -> Dict[str, any]:
        """Fallback rule-based detection when model is not available."""
        features = self.extract_features(text)
        
        # Simple heuristics
        avg_sentence_length = features[0]
        punctuation_ratio = features[1]
        unique_word_ratio = features[2]
        
        score = 0
        reasons = []
        
        # AI-generated text tends to have consistent sentence lengths
        if 15 < avg_sentence_length < 25:
            score += 0.3
            reasons.append("consistent sentence length")
        
        # AI text often has moderate punctuation
        if 0.08 < punctuation_ratio < 0.15:
            score += 0.2
            reasons.append("moderate punctuation usage")
        
        # AI text tends to have higher vocabulary diversity
        if unique_word_ratio > 0.65:
            score += 0.3
            reasons.append("high vocabulary diversity")
        
        is_ai_generated = score > 0.5
        confidence = min(score, 0.8)  # Cap confidence for rule-based
        
        explanation = f"Based on {', '.join(reasons)}" if reasons else "Text appears to have human-like characteristics"
        
        return {
            "is_ai_generated": is_ai_generated,
            "confidence": round(confidence, 3),
            "explanation": explanation
        }
    
    def _generate_explanation(self, features: np.ndarray, is_ai_generated: bool, confidence: float) -> str:
        """Generate human-readable explanation."""
        avg_sentence_length = features[0]
        unique_word_ratio = features[2]
        sentence_variance = features[4]
        
        if is_ai_generated:
            reasons = []
            if 15 < avg_sentence_length < 25:
                reasons.append("consistent sentence structure")
            if unique_word_ratio > 0.65:
                reasons.append("high vocabulary diversity")
            if sentence_variance < 50:
                reasons.append("uniform writing style")
            
            explanation = f"The text shows characteristics typical of AI-generated content: {', '.join(reasons) if reasons else 'structured and consistent patterns'}."
        else:
            reasons = []
            if avg_sentence_length < 15 or avg_sentence_length > 25:
                reasons.append("varied sentence lengths")
            if unique_word_ratio < 0.65:
                reasons.append("natural word repetition")
            if sentence_variance > 50:
                reasons.append("diverse writing style")
            
            explanation = f"The text exhibits human writing patterns: {', '.join(reasons) if reasons else 'natural variations and inconsistencies'}."
        
        return explanation