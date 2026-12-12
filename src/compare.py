from PIL import Image
from team05 import (
    analyze_image,
    recommend_pipeline,
    adjust_gamma,
    apply_clahe,
    denoise_bilateral,
    dehaze_dark_channel,
)


def preprocess_image(image):
    metrics = analyze_image(image)
    pipeline = recommend_pipeline(image)

    functions = {
        "adjust_gamma": adjust_gamma,
        "apply_clahe": apply_clahe,
        "denoise_bilateral": denoise_bilateral,
        "dehaze_dark_channel": dehaze_dark_channel,
    }

    result = image.copy()

    for step in pipeline:
        result = functions[step["func"]](
            result, **step["params"]
        )

    return result, metrics, pipeline


def save_comparison(before, after, output_path):
    from pathlib import Path
    from PIL import ImageDraw

    width, height = before.size

    comparison = Image.new(
        "RGB", (width * 2, height + 30), "white"
    )

    comparison.paste(before, (0, 30))
    comparison.paste(after, (width, 30))

    draw = ImageDraw.Draw(comparison)
    draw.text((10, 8), "Before", fill="black")
    draw.text((width + 10, 8), "After", fill="black")

    Path(output_path).parent.mkdir(
        parents=True, exist_ok=True
    )

    comparison.save(output_path)


def compare_detection(image, detect_objects, output_path):
    after, metrics, pipeline = preprocess_image(image)

    before_result = detect_objects(image.copy())
    after_result = detect_objects(after)

    save_comparison(
        before_result["image"],
        after_result["image"],
        output_path
    )

    return before_result, after_result, metrics, pipeline
