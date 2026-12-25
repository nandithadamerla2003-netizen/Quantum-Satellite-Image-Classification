
import os
import uuid
import shutil
import warnings
import csv
import uvicorn

warnings.filterwarnings("ignore")

import evaluation
from prediction import predict_all_images, predict_satellite_image

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# DATABASE IMPORT
from database import create_tables

# AUTHENTICATION IMPORT
from routes.auth_routes import router as auth_routes


# PROJECT DIRECTORIES
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "results")
MODEL_FOLDER = os.path.join(BASE_DIR, "models")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)


# DATABASE INITIALIZATION
create_tables()


# PROJECT TITLE
print("QUANTUM SATELLITE IMAGE CLASSIFIER")


# MODEL EVALUATION
print("\nMODEL EVALUATION")

try:
    evaluation.evaluate_models()
except Exception as error:
    print("Model evaluation error:", error)


# PREDICTION RESULTS
print("\nPREDICTION RESULTS")

try:
    predict_all_images()
except Exception as error:
    print("Prediction error:", error)


# READ PREDICTION CSV
PREDICTION_CSV = os.path.join(
    RESULT_FOLDER,
    "predictions.csv"
)

if os.path.exists(PREDICTION_CSV):

    with open(PREDICTION_CSV, "r", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            print(row)


# FASTAPI APPLICATION
app = FastAPI(
    title="QUANTUM SATELLITE IMAGE CLASSIFIER",
    description="Satellite image classification using Classical SVM and Quantum SVM.",
    version="1.0.0"
)


# CORS CONFIGURATION
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# CONNECT AUTHENTICATION ROUTER
app.include_router(auth_routes)


# HOME API
@app.get("/")
def home():

    return {
        "status": "success",
        "message": "Quantum Satellite Image Classifier Backend is Running"
    }


# HEALTH API
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "Backend is working successfully"
    }


# IMAGE PREDICTION API
@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):

    allowed_extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".tif",
        ".tiff"
    ]

    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format"
        )

    unique_filename = f"{uuid.uuid4().hex}{extension}"

    image_path = os.path.join(
        UPLOAD_FOLDER,
        unique_filename
    )

    try:

        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # VALIDATE IMAGE
        try:
            with Image.open(image_path) as image:
                image.verify()

        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is not a valid image"
            )

        # CLASSICAL SVM PREDICTION
        classical_prediction = predict_satellite_image(
            image_path,
            model_type="classical"
        )

        # QUANTUM SVM PREDICTION
        quantum_prediction = predict_satellite_image(
            image_path,
            model_type="quantum"
        )

        return {
            "status": "success",
            "image_name": file.filename,
            "actual_class": "Not available for uploaded image",
            "classical_svm_prediction": classical_prediction,
            "quantum_svm_prediction": quantum_prediction
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    finally:

        file.file.close()

        if os.path.exists(image_path):
            os.remove(image_path)


# RUN BACKEND
if __name__ == "__main__":

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
