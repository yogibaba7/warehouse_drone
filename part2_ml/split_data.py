
import os
import random
import shutil

SOURCE_DIR = "part2_ml/data"
OUTPUT_DIR = "part2_ml/dataset"

TRAIN_RATIO = 0.8
CLASSES = ["fragile", "heavy", "hazardous"]

random.seed(42)

def main():
    # Create folders
    for split in ["train", "val"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

    for cls in CLASSES:
        cls_path = os.path.join(SOURCE_DIR, cls)
        images = [f for f in os.listdir(cls_path) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        random.shuffle(images)

        split_idx = int(len(images) * TRAIN_RATIO)
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        for img_name in train_imgs:
            src = os.path.join(cls_path, img_name)
            dst = os.path.join(OUTPUT_DIR, "train", cls, img_name)
            shutil.copy(src, dst)

        for img_name in val_imgs:
            src = os.path.join(cls_path, img_name)
            dst = os.path.join(OUTPUT_DIR, "val", cls, img_name)
            shutil.copy(src, dst)

        print(f"✅ {cls}: train={len(train_imgs)}, val={len(val_imgs)}")

    print("\n✅ Split complete!")
    print("📂 Output:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
