from ultralytics import YOLO


MODEL_PATH = "model/best.pt"

model = YOLO(MODEL_PATH)


def predict_image(image_path):

    results = model(image_path)

    detections = []

    for result in results:

        boxes = result.boxes

        for box in boxes:

            cls_id = int(box.cls[0])

            confidence = float(box.conf[0])

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            class_name = model.names[cls_id]


            detections.append({

                "class": class_name,

                "confidence": round(confidence, 3),

                "bbox": [
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2)
                ]

            })


    return detections