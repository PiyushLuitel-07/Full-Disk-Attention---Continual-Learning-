"""Read-only check that joint-training JPGs retain values around the midpoint."""

import argparse
import random

import numpy as np
import pandas as pd
from PIL import Image

from config import IMAGE_DIR, JOINT_TRAIN_CSV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=256)
    args = parser.parse_args()
    labels = pd.read_csv(JOINT_TRAIN_CSV)["label"].tolist()
    selected = random.Random(42).sample(labels, min(args.samples, len(labels)))
    pixels = []
    both_sides = 0
    for label in selected:
        with Image.open(IMAGE_DIR / label) as image:
            values = np.asarray(image.convert("L"), dtype=np.uint8)
        pixels.append(values[::8, ::8].ravel())
        both_sides += int(values.min() < 127 < values.max())
    values = np.concatenate(pixels)
    print(f"Images checked: {len(selected)}")
    print(f"Pixel percentiles [0, 1, 5, 50, 95, 99, 100]: {np.percentile(values, [0, 1, 5, 50, 95, 99, 100]).round(2).tolist()}")
    print(f"Pixels <127: {(values < 127).mean():.2%} | =127: {(values == 127).mean():.2%} | >127: {(values > 127).mean():.2%}")
    print(f"Images with values on both sides of 127: {both_sides}/{len(selected)}")
    print("This checks pixel variation, not physical calibration or JPG versus JP2 fidelity.")


if __name__ == "__main__":
    main()
