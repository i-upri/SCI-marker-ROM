"""Dataset checks with generated images and no external files."""
import csv
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from dataset import read_data
from demo_data import generate


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / 'data'
        generate(self.folder)
        self.csv = self.folder / 'labels.csv'

    def test_splits(self):
        samples = read_data(self.csv)
        self.assertEqual([len(x) for x in samples.values()], [2, 2, 2])
        self.assertEqual(samples['train'][0][0].shape, (256, 448, 3))

    def test_duplicate(self):
        shutil.copyfile(self.folder/'frame_0_0.png', self.folder/'frame_1_0.png')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            read_data(self.csv)

    def test_group_overlap(self):
        text = self.csv.read_text().replace('group_1', 'group_0')
        self.csv.write_text(text)
        with self.assertRaisesRegex(ValueError, 'group crosses splits'):
            read_data(self.csv)

    def test_invalid_point(self):
        with self.csv.open() as stream:
            rows = list(csv.reader(stream))
        rows[1][3] = 'nan'
        with self.csv.open('w', newline='') as stream:
            csv.writer(stream).writerows(rows)
        with self.assertRaisesRegex(ValueError, 'finite'):
            read_data(self.csv)
