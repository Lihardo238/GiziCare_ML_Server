from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import uvicorn
import cv2
import numpy as np
from PIL import Image
import io
import base64

app = FastAPI()

# Allow Laravel + NextJS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLO model
model = YOLO("28_cls_n.pt")

# --------------------------------------
# CLASS NAME MAPPING (sync with food_items table)
# --------------------------------------
CLASS_NAME_MAP = {
    0: "ayam bakar",
    1: "ayam goreng",
    2: "bakso",
    3: "bakwan",
    4: "bihun",
    5: "capcay",
    6: "gado gado",
    7: "ikan goreng",
    8: "kangkung",
    9: "kerupuk",
    10: "martabak telor",
    11: "mie",
    12: "nasi goreng",
    13: "nasi putih",
    14: "nugget",
    15: "opor",
    16: "pempek",
    17: "rendang",
    18: "roti",
    19: "sate",
    20: "sosis",
    21: "soto",
    22: "telor mata sapi",
    23: "tempe",
    24: "udang",
    25: "bebek_betutu",
    26: "gudeg",
    27: "rawon",
}


# --------------------------------------
# 1. IMAGE DETECTION
# --------------------------------------
CONFIDENCE_THRESHOLD = 0.592
# CONFIDENCE_THRESHOLD = 0

@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    results = model.predict(img)

    detections = []
    for r in results:
        for box in r.boxes:
            confidence = float(box.conf)

            # Only keep detections above threshold
            if confidence < CONFIDENCE_THRESHOLD:
                continue

            cls_id = int(box.cls)

            # Convert YOLO label to your food_items label
            clean_label = CLASS_NAME_MAP.get(cls_id, "Unknown")

            detections.append({
                "class_id": cls_id,
                "label": clean_label,
                "confidence": confidence,
                "box": box.xyxy.tolist()
            })

    return {"detections": detections}


# --------------------------------------
# 2. FRAME DETECTION (REALTIME STREAM)
# --------------------------------------
# @app.post("/detect/frame")
# async def detect_frame(payload: dict):

#     base64_image = payload.get("image")

#     if base64_image is None:
#         return {"error": "No image provided"}

#     try:
#         img_data = base64.b64decode(base64_image)
#         img = Image.open(io.BytesIO(img_data)).convert("RGB")
#     except:
#         return {"error": "Invalid image format"}

#     frame = np.array(img)
#     results = model.predict(frame, stream=False)

#     detections = []
#     for r in results:
#         for box in r.boxes:
#             cls_id = int(box.cls)
#             confidence = float(box.conf)

#             clean_label = CLASS_NAME_MAP.get(cls_id, "Unknown")

#             detections.append({
#                 "class_id": cls_id,
#                 "label": clean_label,      # <-- changed here
#                 "confidence": confidence,
#                 "box": box.xyxy.tolist()
#             })

#     return {"detections": detections}


# --------------------------------------
# RUN SERVER
# --------------------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5001)

# command run : uvicorn main:app --host 0.0.0.0 --port 5001 --reload