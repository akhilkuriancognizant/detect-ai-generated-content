from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os
from detector import AIDetector

app = FastAPI(title="AI Content Detector API", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize detector
detector = AIDetector()

# Request/Response models
class TextRequest(BaseModel):
    text: str

class DetectionResponse(BaseModel):
    is_ai_generated: bool
    confidence: float
    explanation: str

@app.get("/")
def read_root():
    return {"message": "AI Content Detector API is running!"}

@app.post("/detect", response_model=DetectionResponse)
async def detect_ai_content(request: TextRequest):
    """
    Detect if the given text is AI-generated.
    """
    try:
        if not request.text or len(request.text.strip()) < 10:
            raise HTTPException(status_code=400, detail="Text too short for analysis")
        
        result = detector.detect(request.text)
        return DetectionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": detector.is_model_loaded()}