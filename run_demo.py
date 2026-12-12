import argparse
from pathlib import Path
from PIL import Image
from src.compare import compare_detection
from src.detector import detect_objects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")

    output_path = Path("outputs") / (
        Path(args.image).stem + "_comparison.jpg"
    )

    before, after, metrics, pipeline = compare_detection(
        image, detect_objects, output_path
    )

    print("Image analysis:", metrics)
    print("Recommended pipeline:", pipeline)

    print("\n[Before]")
    print("Object count:", before["count"])
    print(f"Mean confidence: {before['mean_score']:.2%}")

    print("\n[After]")
    print("Object count:", after["count"])
    print(f"Mean confidence: {after['mean_score']:.2%}")

    print("\n[Difference]")
    print("Object count:", after["count"] - before["count"])
    print(f"Confidence: {(after['mean_score'] - before['mean_score']) * 100:+.2f} %p")

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
