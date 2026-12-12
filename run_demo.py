import argparse
from pathlib import Path
from PIL import Image
from src.compare import preprocess_image, save_comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")

    after, metrics, pipeline = preprocess_image(image)

    output_path = Path("outputs") / (
        Path(args.image).stem + "_comparison.jpg"
    )

    save_comparison(image, after, output_path)

    print("Image analysis:", metrics)
    print("Recommended pipeline:", pipeline)
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
