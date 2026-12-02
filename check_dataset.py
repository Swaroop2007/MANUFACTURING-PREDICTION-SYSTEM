from pathlib import Path

DATASET_DIR = Path("data/bottle")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def count_images(folder: Path) -> int:
    return sum(
        1 for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

if __name__ == "__main__":
    for split in ("train", "test", "ground_truth"):
        split_dir = DATASET_DIR / split
        print(f"\n{split}/")

        if not split_dir.exists():
            print("  Folder not found")
            continue

        categories = sorted(path for path in split_dir.iterdir() if path.is_dir())
        if categories:
            for category in categories:
                print(f"  {category.name}: {count_images(category)} images")
        else:
            print(f"  Images: {count_images(split_dir)}")