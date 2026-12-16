"""Create artificial five-marker frames for a pipeline smoke test."""
import csv
import sys
from pathlib import Path
import cv2
import numpy as np
from dataset import FIELDS


def generate(folder):
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / 'labels.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for i, split in enumerate(['train', 'validation', 'test']):
            for j in range(2):
                frame = np.full((360, 640, 3), 180 + i*10, np.uint8)
                points = np.array([[80,140],[160,160],[320,205],[475,200],[530,245]]) + [i*6, j*8]
                for point in points:
                    cv2.circle(frame, tuple(point), 8, (10,10,10), -1)
                name = f'frame_{i}_{j}.png'
                if not cv2.imwrite(str(folder / name), frame):
                    raise OSError('Could not write synthetic image')
                writer.writerow([name, f'group_{i}', split, *points.ravel()])


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
