from pathlib import Path  # Build paths to dataset folders.

DATASET_DIR = Path("data/bottle")  # Root folder that contains the Bottle images.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}  # File types counted as images.

def count_images(folder: Path) -> int:
    """Return the number of supported image files inside a folder tree."""
    # Count supported image files in this folder and every folder below it.
    return sum(
        1 for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

if __name__ == "__main__":
    # Check each supplied split: training, labeled test, and defect masks.
    for split in ("train", "test", "ground_truth"):
        split_dir = DATASET_DIR / split  # Build the path to the current split.
        print(f"\n{split}/")  # Print a heading for this split.

        if not split_dir.exists():
            print("  Folder not found")  # Report a missing folder clearly.
            continue  # Move on to check the next split.

        # Find category subfolders, such as good or broken_large.
        categories = sorted(path for path in split_dir.iterdir() if path.is_dir())
        if categories:
            for category in categories:
                # Print the image count for each category.
                print(f"  {category.name}: {count_images(category)} images")
        else:
            print(f"  Images: {count_images(split_dir)}")  # Count files if there are no categories.
