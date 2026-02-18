

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

# Import your RAG
from part3_rag.rag_pipeline import SimpleRAG


# -----------------------------
# CONFIG
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "part2_ml/saved_models/mobilenetv2_warehouse.pth"
CLASS_NAMES = ["fragile", "heavy", "hazardous"]

OUTPUT_DIR = "part4_integration/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------
# 1) Load ML Model
# -----------------------------
def load_classifier():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 3)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


# -----------------------------
# 2) Predict class for a cropped object
# -----------------------------
def classify_crop(crop_bgr, model):
    tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # OpenCV BGR -> PIL RGB
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)

    x = tf(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(x)
        pred = torch.argmax(out, dim=1).item()

    return CLASS_NAMES[pred]


# -----------------------------
# 3) Detect objects (your OpenCV logic)
# -----------------------------
def detect_objects(frame):
    """
    Simple contour based detection (your Part 1 concept).
    Returns list of bounding boxes.
    """

    img = frame.copy()
    img = cv2.resize(img, (700, 500))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 1)

    # sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)

    edges = cv2.Canny(sharp, 100, 200)

    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area < 250:  # ignore noise
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        if w < 30 or h < 30:
            continue

        boxes.append((x, y, w, h))

    # sort by area (largest first)
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)

    return img, boxes


# -----------------------------
# 4) Main Integration Demo
# -----------------------------
def main():
    print("✅ Loading classifier...")
    clf_model = load_classifier()

    print("✅ Loading RAG...")
    rag = SimpleRAG(docs_path="part3_rag/docs", chunk_size=350, overlap=50)
    rag.build_knowledge_base()

    # -----------------------------
    # Input image
    # -----------------------------
    image_path = "part4_integration/img2.png"  # put your image here
    frame = cv2.imread(image_path)

    if frame is None:
        print("❌ Could not read image:", image_path)
        return

    annotated, boxes = detect_objects(frame)

    if len(boxes) == 0:
        print("❌ No objects detected")
        return

    print(f"✅ Detected {len(boxes)} objects")

    # We'll classify only the biggest detected object for demo
    x, y, w, h = boxes[0]
    crop = annotated[y:y+h, x:x+w]

    predicted_class = classify_crop(crop, clf_model)
    print("✅ ML Predicted class:", predicted_class)

    # Draw bbox + class label
    cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(annotated, f"Class: {predicted_class}", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Save output image
    out_img_path = os.path.join(OUTPUT_DIR, "integration_output.jpg")
    cv2.imwrite(out_img_path, annotated)
    print("✅ Saved output image:", out_img_path)

    # -----------------------------
    # Ask question to RAG
    # -----------------------------
    user_question = input("\nAsk a question (example: How should this be handled?):\n> ")

    # We add predicted class to query (important trick)
    final_query = f"{user_question} This item is classified as {predicted_class}."

    result = rag.ask(final_query, top_k=2)

    print("\n" + "=" * 80)
    print("FINAL RAG ANSWER:\n")
    print(result["final_answer"])
    print("=" * 80)

    # Save RAG output
    out_txt_path = os.path.join(OUTPUT_DIR, "integration_answer.txt")
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write("INTEGRATION DEMO OUTPUT\n")
        f.write("=" * 80 + "\n\n")
        f.write("Predicted Class: " + predicted_class + "\n\n")
        f.write("User Question: " + user_question + "\n\n")
        f.write("Final Query Sent to RAG:\n" + final_query + "\n\n")
        f.write("FINAL ANSWER:\n" + result["final_answer"] + "\n\n")

    print("✅ Saved RAG answer:", out_txt_path)

    # Show image
    cv2.imshow("Integration Output", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
