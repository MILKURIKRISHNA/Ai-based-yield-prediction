"""
app.py

ATOMIC ARCHITECTURE ENTRYPOINT
Redirects to the resilient, consolidated core_pipeline.py implementations.
"""
import uvicorn
from app_atomic import app

if __name__ == "__main__":
    print("===================================================")
    print("🌾 Starting Atomic Crop Yield Prediction System API")
    print("===================================================")
    uvicorn.run("app_atomic:app", host="0.0.0.0", port=8000, reload=True)
