from pathlib import Path

TRAIN_ROOT = Path("datasets/raw/asl_alphabet_train")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

if not TRAIN_ROOT.exists():
    print("Folder not found:", TRAIN_ROOT)
else:
    print("Looking inside:", TRAIN_ROOT)
    print()

    # Find every folder that directly contains image files
    results = []
    for folder in sorted(TRAIN_ROOT.rglob("*")):
        if folder.is_dir():
            count = sum(1 for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
            if count > 0:
                results.append((folder, count))

    if not results:
        print("No images found. Showing what is inside the folder instead:")
        for item in list(TRAIN_ROOT.iterdir())[:20]:
            print("  ", item.name)
    else:
        total = 0
        for folder, count in results:
            relative = folder.relative_to(TRAIN_ROOT)
            print(f"{str(relative):>25}: {count} images")
            total += count
        print()
        print("Total classes (folders with images):", len(results))
        print("Total images:", total)