import os
import shutil
import random

def split_data(source_dir='dataset', output_dir='split_data', train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    classes = os.listdir(source_dir)
    for cls in classes:
        class_dir = os.path.join(source_dir, cls)
        if not os.path.isdir(class_dir):
            continue

        images = os.listdir(class_dir)
        random.shuffle(images)

        total = len(images)
        train_end = int(total * train_ratio)
        val_end = int(total * (train_ratio + val_ratio))

        splits = {
            'train': images[:train_end],
            'validation': images[train_end:val_end],
            'test': images[val_end:]
        }

        for split, files in splits.items():
            for file in files:
                src_path = os.path.join(class_dir, file)
                dst_dir = os.path.join(output_dir, split, cls)
                dst_path = os.path.join(dst_dir, file)

                # ✅ Create directory if not exists
                os.makedirs(dst_dir, exist_ok=True)

                # Copy file safely
                shutil.copy(src_path, dst_path)

    print("✅ Data successfully split into train, validation, and test sets!")

if __name__ == "__main__":
    split_data()
