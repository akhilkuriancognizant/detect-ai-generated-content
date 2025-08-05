import React, { useState } from 'react';
import axios from 'axios';
import './App.css';

interface DetectionResult {
  is_ai_generated: boolean;
  confidence: number;
  explanation: string;
}

function App() {
  const [text, setText] = useState('');
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleCheck = async () => {
    if (!text.trim()) {
      setError('Please enter some text to analyze.');
      return;
    }

    if (text.trim().length < 10) {
      setError('Text is too short for analysis. Please enter at least 10 characters.');
      return;
    }

    setError('');
    setLoading(true);
    setResult(null);

    try {
      const response = await axios.post<DetectionResult>(
        'http://localhost:8000/detect',
        { text }
      );
      setResult(response.data);
    } catch (err: any) {
      setError(
        err.response?.data?.detail || 
        'Failed to analyze text. Please make sure the backend server is running.'
      );
    } finally {
      setLoading(false);
    }
  };

  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.8) return '#22c55e';
    if (confidence >= 0.6) return '#f59e0b';
    return '#ef4444';
  };

  const getResultColor = (isAI: boolean) => {
    return isAI ? '#dc2626' : '#16a34a';
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>AI Content Detector</h1>
        <p className="subtitle">Detect whether text is AI-generated using stylometric analysis</p>
      </header>

      <main className="main-content">
        <div className="input-section">
          <label htmlFor="text-input">Enter text to analyze:</label>
          <textarea
            id="text-input"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste or type your text here..."
            rows={8}
            className="text-input"
          />
          
          <button 
            onClick={handleCheck} 
            disabled={loading || !text.trim()}
            className="check-button"
          >
            {loading ? 'Analyzing...' : 'Check Text'}
          </button>
        </div>

        {error && (
          <div className="error-message">
            {error}
          </div>
        )}

        {result && (
          <div className="result-section">
            <h2>Analysis Result</h2>
            
            <div className="result-card">
              <div className="result-header">
                <span className="result-label">Detection:</span>
                <span 
                  className="result-value"
                  style={{ color: getResultColor(result.is_ai_generated) }}
                >
                  {result.is_ai_generated ? 'AI-Generated' : 'Human-Written'}
                </span>
              </div>

              <div className="confidence-section">
                <span className="confidence-label">Confidence:</span>
                <div className="confidence-bar-container">
                  <div 
                    className="confidence-bar"
                    style={{ 
                      width: `${result.confidence * 100}%`,
                      backgroundColor: getConfidenceColor(result.confidence)
                    }}
                  />
                </div>
                <span 
                  className="confidence-value"
                  style={{ color: getConfidenceColor(result.confidence) }}
                >
                  {(result.confidence * 100).toFixed(1)}%
                </span>
              </div>

              <div className="explanation-section">
                <h3>Explanation</h3>
                <p className="explanation-text">{result.explanation}</p>
              </div>
            </div>
          </div>
        )}
      </main>

      <footer className="footer">
        <p>Built with React, FastAPI, and Machine Learning</p>
      </footer>
    </div>
  );
}

export default App;
