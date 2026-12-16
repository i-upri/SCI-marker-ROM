"""Read five-point annotations and validate recording-level splits."""
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
from model import SIZE
from tracking import PARTS

XY = [f'{part}_{axis}' for part in PARTS for axis in 'xy']
FIELDS = ['image', 'group', 'split', *XY]


def read_data(manifest):
    root = Path(manifest).resolve().parent
    groups, hashes = {}, {}
    samples = {'train': [], 'validation': [], 'test': []}
    with Path(manifest).open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream)
        if not set(FIELDS).issubset(rows.fieldnames or []):
            raise ValueError('Required columns: ' + ','.join(FIELDS))
        for number, row in enumerate(rows, 2):
            prefix = f'CSV row {number}: '
            split, group = row['split'], (row['group'] or '').strip()
            if split not in samples or not group:
                raise ValueError(prefix + 'invalid split or missing group')
            if groups.setdefault(group, split) != split:
                raise ValueError(prefix + 'recording group crosses splits')
            path = Path(row['image'])
            if path.is_absolute() or not (root / path).resolve().is_relative_to(root):
                raise ValueError(prefix + 'image must be inside the dataset directory')
            image = cv2.imread(str(root / path))
            if image is None:
                raise ValueError(prefix + 'unreadable image')
            points = np.array([row[k] for k in XY], dtype=float).reshape(5, 2)
            size = np.array(image.shape[1::-1])
            if not ((points >= 0) & (points < size)).all():
                raise ValueError(prefix + 'all five points must be finite and inside the image')
            image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
            key = hashlib.sha256(image).digest()
            if hashes.setdefault(key, split) != split:
                raise ValueError(prefix + 'duplicate image across splits')
            scale = size / SIZE
            samples[split].append((image, (points + .5) / scale - .5, scale))
    if not samples['train'] or not samples['validation']:
        raise ValueError('Both train and validation rows are required')
    return samples


def augment(image, points):
    w, h = SIZE
    if np.random.rand() < .8:
        matrix = cv2.getRotationMatrix2D((w/2, h/2), np.random.uniform(-6, 6), np.random.uniform(.91, 1.08))
        matrix[:, 2] += np.random.uniform(-10, 10, 2)
        shifted = points @ matrix[:, :2].T + matrix[:, 2]
        if (shifted >= 4).all() and (shifted < [w-4, h-4]).all():
            return cv2.warpAffine(image, matrix, SIZE, borderMode=cv2.BORDER_REPLICATE), shifted
    return image, points
