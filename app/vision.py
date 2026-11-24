"""
PPE detection on site photos, and the rules that turn detections into violations.

The bundled model (models/ppe.pt) detects these classes:
    glove, goggles, helmet, mask, shoes            -> PPE that is present
    no_glove, no_goggles, no_helmet, no_mask, no_shoes -> PPE that is missing
Any YOLO detection model can be swapped in with YOLO_MODEL_PATH. If it also has a `person`
class, people without a REQUIRED_PPE item inside their box are flagged too.
"""
import os
from functools import lru_cache

from PIL import Image, ImageDraw

from app import config

NEGATIVE_PREFIXES = ("no_", "no-", "no ")
# Items every person must wear. Only used when the model has a `person` class.
REQUIRED_PPE = [item.strip().lower() for item in os.getenv("REQUIRED_PPE", "helmet").split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_model():
    """Load the YOLO weights once. Fails loudly instead of silently using a model without PPE classes."""
    path = config.YOLO_MODEL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"PPE model not found at {path}. Put trained weights there or set YOLO_MODEL_PATH.")
    from ultralytics import YOLO

    return YOLO(str(path), task="detect")


def detect(image, confidence: float = config.DETECTION_CONFIDENCE) -> list[dict]:
    """Run the detector on one image (a file path or a PIL image)."""
    result = get_model().predict(image, conf=confidence, verbose=False)[0]
    return [
        {
            "label": result.names[int(box.cls)],
            "confidence": round(float(box.conf), 3),
            "box": [round(value, 1) for value in box.xyxy[0].tolist()],
        }
        for box in result.boxes
    ]


def is_missing_item(label: str) -> bool:
    """True for classes that mean 'PPE missing', such as no_helmet."""
    return label.lower().startswith(NEGATIVE_PREFIXES)


def item_name(label: str) -> str:
    """'no_helmet' -> 'helmet'"""
    label = label.lower()
    for prefix in NEGATIVE_PREFIXES:
        if label.startswith(prefix):
            return label[len(prefix):]
    return label


def _center_inside(box: list[float], outer: list[float]) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def find_violations(detections: list[dict], required: list[str] | None = None) -> list[dict]:
    """
    Turn detections into violations.

    1. Every 'no_<item>' detection is a violation. It is linked to the person box that contains it,
       if the model detects people; otherwise `person` is None.
    2. If the model detects people, each person without a required item inside their box is a violation.
    """
    required = REQUIRED_PPE if required is None else required
    people = [d for d in detections if d["label"].lower() == "person"]
    violations, flagged = [], set()

    for det in detections:
        if not is_missing_item(det["label"]):
            continue
        item = item_name(det["label"])
        person = next((i for i, p in enumerate(people) if _center_inside(det["box"], p["box"])), None)
        if person is not None and (person, item) in flagged:
            continue  # same item already reported for this person
        violations.append({"person": person, "missing": item, "box": det["box"], "confidence": det["confidence"]})
        if person is not None:
            flagged.add((person, item))

    for i, person in enumerate(people):
        for item in required:
            if (i, item) in flagged:
                continue
            wearing = any(d["label"].lower() == item and _center_inside(d["box"], person["box"]) for d in detections)
            if not wearing:
                violations.append({"person": i, "missing": item, "box": person["box"],
                                   "confidence": person["confidence"]})
                flagged.add((i, item))
    return violations


def inspect_image(image) -> dict:
    """Detect PPE in one image and return the detections and the violations found."""
    detections = detect(image)
    return {"detections": detections, "violations": find_violations(detections)}


def draw_detections(image: Image.Image, detections: list[dict]) -> Image.Image:
    """Return a copy of the image with boxes: red for missing PPE, green for PPE present."""
    canvas = image.convert("RGB").copy()
    pen = ImageDraw.Draw(canvas)
    for det in detections:
        colour = (220, 38, 38) if is_missing_item(det["label"]) else (22, 163, 74)
        pen.rectangle(det["box"], outline=colour, width=3)
        pen.text((det["box"][0] + 3, det["box"][1] + 2), f"{det['label']} {det['confidence']:.2f}", fill=colour)
    return canvas
