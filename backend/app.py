import io
import numpy as np
import torch
import cv2

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from transformers import DetrImageProcessor, DetrForObjectDetection


app = FastAPI(title="SafeVision API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")

# Object detection model
processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
object_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
object_model.to(device)
object_model.eval()

# Depth estimation model
depth_model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
depth_model.to(device)
depth_model.eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
depth_transform = midas_transforms.small_transform


@app.get("/")
def root():
    return {
        "message": "SafeVision backend is running",
        "device": device,
    }


def get_depth_map(image: Image.Image) -> np.ndarray:
    image_rgb = np.array(image.convert("RGB"))

    input_batch = depth_transform(image_rgb).to(device)

    with torch.no_grad():
        prediction = depth_model(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth = prediction.cpu().numpy()

    depth_min = depth.min()
    depth_max = depth.max()

    normalized_depth = (depth - depth_min) / (depth_max - depth_min + 1e-8)

    return normalized_depth


def get_box_depth(depth_map: np.ndarray, box: list[float]) -> float | None:
    x1, y1, x2, y2 = map(int, box)

    height, width = depth_map.shape

    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))

    if x2 <= x1 or y2 <= y1:
        return None

    region = depth_map[y1:y2, x1:x2]

    if region.size == 0:
        return None

    return float(np.median(region))


@app.post("/analyze")
async def analyze_frame(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    depth_map = get_depth_map(image)

    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = object_model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]]).to(device)

    results = processor.post_process_object_detection(
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=0.75,
    )[0]

    detections = []

    for score, label, box in zip(
        results["scores"],
        results["labels"],
        results["boxes"],
    ):
        box_values = [float(value) for value in box.tolist()]
        relative_depth = get_box_depth(depth_map, box_values)

        detections.append(
            {
                "label": object_model.config.id2label[int(label)],
                "score": float(score),
                "box": box_values,
                "relative_depth": relative_depth,
            }
        )

    return {
        "detections": detections,
    }