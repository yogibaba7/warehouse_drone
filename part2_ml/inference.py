
import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageDraw, ImageFont

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = ["fragile","hazardous","heavy"]

MODEL_PATH = "part2_ml/saved_models/mobilenetv2_warehouse.pth"


def load_model():
    model = models.mobilenet_v2(weights=None)

    # classifier for 3 classes
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 3)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def predict(image_path, model):
    tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(x)
        pred = torch.argmax(out, dim=1).item()

    return CLASS_NAMES[pred]


def save_labeled_image(input_path, predicted_label, output_path):
    """
    Loads original image (not resized), writes label on top,
    and saves output image.
    """
    img = Image.open(input_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    text = f"Predicted: {predicted_label}"

    # background rectangle for text
    draw.rectangle([(0, 0), (img.size[0], 40)], fill=(0, 0, 0))

    # write text
    draw.text((10, 10), text, fill=(255, 255, 0))

    img.save(output_path)
    print("✅ Output image saved:", output_path)


if __name__ == "__main__":
    os.makedirs("part2_ml/results", exist_ok=True)

    model = load_model()

    test_img = "part2_ml/results/hazardous_test.jpg"  # input image
    pred = predict(test_img, model)

    print("✅ Prediction:", pred)

    out_path = "part2_ml/results/hazardous_test_output.jpg"
    save_labeled_image(test_img, pred, out_path)
