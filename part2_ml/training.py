
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = "part2_ml/dataset"
MODEL_SAVE_PATH = "part2_ml/saved_models/mobilenetv2_warehouse.pth"
RESULTS_DIR = "part2_ml/results"

BATCH_SIZE = 32
EPOCHS = 20
LR = 0.0005
NUM_WORKERS = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def save_confusion_matrix(cm, class_names, save_path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.xticks(range(len(class_names)), class_names)
    plt.yticks(range(len(class_names)), class_names)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    os.makedirs("part2_ml/saved_models", exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("✅ Device:", DEVICE)

    # -----------------------------
    # Transforms (FASTER input size)
    # -----------------------------
    IMG_SIZE = 128  # faster than 224

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # -----------------------------
    # Datasets
    # -----------------------------
    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_tf)

    class_names = train_ds.classes
    print("✅ Classes:", class_names)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # -----------------------------
    # Model: MobileNetV2 Transfer Learning (FAST)
    # -----------------------------
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    # Replace classifier last layer
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))

    # -----------------------------
    # FREEZE ALL LAYERS FIRST
    # -----------------------------
    for param in model.parameters():
        param.requires_grad = False

    # -----------------------------
    # UNFREEZE LAST 3 FEATURE BLOCKS
    # -----------------------------
    # MobileNetV2 has 19 feature blocks (0 to 18)
    # We will unfreeze blocks: 16, 17, 18
    for i in [15, 16, 17, 18]:
        for param in model.features[i].parameters():
            param.requires_grad = True

    # -----------------------------
    # ALSO UNFREEZE CLASSIFIER
    # -----------------------------
    for param in model.classifier.parameters():
        param.requires_grad = True

    model = model.to(DEVICE)

    # Optimizer ONLY trains trainable params
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)

    criterion = nn.CrossEntropyLoss()


    # -----------------------------
    # Training Loop
    # -----------------------------
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.4f}")

    # -----------------------------
    # Evaluation
    # -----------------------------
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(DEVICE)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    # Report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\n✅ Performance Report:\n")
    print(report)

    with open(os.path.join(RESULTS_DIR, "performance_report.txt"), "w") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrixmn20.png")
    save_confusion_matrix(cm, class_names, cm_path)
    print("✅ Confusion matrix saved:", cm_path)

    # Save model
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print("✅ Model saved:", MODEL_SAVE_PATH)


if __name__ == "__main__":
    main()
