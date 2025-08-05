# AI-Generated Content Detector

A full-stack web application to detect whether a given text is AI-generated using stylometric features and machine learning.

## Features

- React TypeScript frontend with a clean, modern UI
- FastAPI Python backend with AI detection logic
- Machine learning classifier using stylometric features
- Real-time detection with confidence scores
- Beautiful gradient design with responsive layout

## Technology Stack

- **Frontend**: React, TypeScript, Axios
- **Backend**: FastAPI, Python
- **ML Libraries**: scikit-learn, NLTK
- **Features**: Stylometric analysis (sentence length, punctuation ratio, word diversity, and more)

## Quick Start

### Prerequisites

- Node.js (v14+)
- Python 3.8+
- npm or yarn

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd detect-ai-generated-content
   ```

2. **Set up the backend**
   ```bash
   cd ai-service
   
   # Create virtual environment
   python -m venv venv
   
   # Activate virtual environment
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   
   # Install dependencies
   pip install -r requirements.txt
   
   # Download NLTK data (if needed)
   python -c "import nltk; nltk.download('punkt')"
   
   # Generate synthetic training data
   python generate_training_data.py
   
   # Train the classifier
   python train_model.py
   
   # Start the backend server
   python -m uvicorn main:app --reload --port 8000
   ```

3. **Set up the frontend** (in a new terminal)
   ```bash
   cd frontend
   npm install
   npm start
   ```

4. **Access the application**
   - Frontend: http://localhost:3000
   - Backend API: http://localhost:8000
   - API Documentation: http://localhost:8000/docs

## How It Works

### AI Detection Features

The application analyzes text using 10 stylometric features:

1. **Average Sentence Length**: AI text often has consistent sentence lengths
2. **Punctuation Ratio**: Measures punctuation density in the text
3. **Unique Word Ratio**: AI text tends to have higher vocabulary diversity
4. **Average Word Length**: Complexity indicator
5. **Sentence Variance**: Human writing shows more variation
6. **Question Mark Ratio**: Writing style indicator
7. **First Person Pronoun Ratio**: Personal vs. impersonal writing
8. **Complex Word Ratio**: Words with more than 6 characters
9. **Comma Density**: Sentence structure complexity
10. **Exclamation Ratio**: Emotional expression indicator

### Model Training

The application includes synthetic data generation for training:
- Human-like text: Informal, personal narratives with natural variations
- AI-like text: Structured, informative content with consistent patterns

You can retrain the model with your own data by modifying `generate_training_data.py`.

## API Endpoints

### POST `/detect`
Detects if text is AI-generated.

**Request:**
```json
{
  "text": "Your text to analyze..."
}
```

**Response:**
```json
{
  "is_ai_generated": true,
  "confidence": 0.875,
  "explanation": "The text shows characteristics typical of AI-generated content: consistent sentence structure, high vocabulary diversity."
}
```

## Project Structure

```
.
├── frontend/               # React TypeScript application
│   ├── src/
│   │   ├── App.tsx        # Main application component
│   │   └── App.css        # Styling
│   └── package.json
│
├── ai-service/            # FastAPI backend
│   ├── main.py           # FastAPI application
│   ├── detector.py       # AI detection logic
│   ├── generate_training_data.py  # Training data generator
│   ├── train_model.py    # Model training script
│   ├── requirements.txt  # Python dependencies
│   ├── data/            # Training data (generated)
│   └── models/          # Trained models (generated)
│
└── README.md             # This file
```

## Development

### Adding New Features

To add new stylometric features:
1. Update the `extract_features()` method in `detector.py`
2. Regenerate training data and retrain the model
3. Update the feature list in `train_model.py`

### Improving the Model

1. Add more diverse training data in `generate_training_data.py`
2. Experiment with different classifiers in `train_model.py`
3. Tune hyperparameters for better accuracy

## Troubleshooting

### Backend Issues

- **ModuleNotFoundError**: Make sure virtual environment is activated and all requirements are installed
- **Model not found**: Run `python generate_training_data.py` and `python train_model.py` first
- **CORS errors**: Ensure the backend is running on port 8000

### Frontend Issues

- **Cannot connect to backend**: Check that the backend is running on http://localhost:8000
- **Build errors**: Delete `node_modules` and run `npm install` again

## License

MIT License - feel free to use this project for learning and development!