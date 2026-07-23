from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os

from predict import predict_image


app = FastAPI(
    title="Bangladeshi Taka Note Detection API"
)


@app.get("/")
def home():

    return {
        "message": "Taka Detection API Running"
    }



@app.post("/predict")
async def predict(file: UploadFile = File(...)):


    if file.content_type not in [
        "image/jpeg",
        "image/png"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images allowed"
        )


    image_path = "uploads/" + file.filename


    with open(image_path, "wb") as buffer:

        shutil.copyfileobj(
            file.file,
            buffer
        )


    result = predict_image(image_path)


    os.remove(image_path)


    return {
        "detections": result
    }
