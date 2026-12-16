[← SCI-marker-ROM](../README.md)

# Training on your own data

Training is optional. The distributed detector is ready for inference. The public training example generates synthetic images locally. No original recordings, labels or experiment logs are included.

## Verify the training pipeline

Run these commands from the project directory with the environment activated. Use new output folders.

```bash
python demo_data.py ../demo-data
python train.py ../demo-data/labels.csv --out ../demo-run --epochs 2 --batch-size 2
python train.py ../demo-data/labels.csv --evaluate --weights ../demo-run/weights --out ../demo-test
```

The example draws six artificial frames containing five circles each. It tests the software only. Its scores have no scientific interpretation. Keep these trial weights separate from the bundled weights.

## Prepare a private dataset

Place a UTF-8 CSV and its images in a separate directory outside the repository. Use one row per annotated frame. A synthetic example follows.

```csv
image,group,split,trunk_ref_x,trunk_ref_y,hip_x,hip_y,knee_x,knee_y,ankle_x,ankle_y,forefoot_x,forefoot_y
frame_0_0.png,group_0,train,80,140,160,160,320,205,475,200,530,245
frame_1_0.png,group_1,validation,86,140,166,160,326,205,481,200,536,245
frame_2_0.png,group_2,test,92,140,172,160,332,205,487,200,542,245
```

- Use relative image paths under the CSV directory and anonymous group IDs. Supply all five visible marker centers in **the pixel coordinates of the saved image**. The loader resizes each image and scales the coordinates together. If you already resized a frame, adjust the annotations to that size first.
- Use the centroid of the visible target consistently. Exclude ambiguous frames. Training takes labeled images and a CSV. Video annotations must be converted to this format first.
- Assign whole source recordings, related cuts and repetitions to one split before sampling frames. For an unseen-subject evaluation, keep each participant entirely within one split. The loader rejects group overlap and exact duplicate resized images across splits. It cannot infer whether two differently named recordings are related.
- Include both `train` and `validation`. Add `test` for final evaluation. All splits are checked and held in memory. Only training data receives augmentation and gradient updates. Validation selects the checkpoint. Reserve test metrics for the final model.

## Fit and use a detector

```bash
python train.py ../data/labels.csv --out ../run01 --epochs 35 --batch-size 12
python train.py ../data/labels.csv --evaluate --weights ../run01/weights --out ../test01
python track_video.py ../clip.mp4 --weights ../run01/weights --out ../predictions01 --overlay
```

The default starting point is the bundled model. Pass `--weights ../previous-run/weights` to fine-tune another compatible checkpoint. This starts a new optimizer. To reproduce the original initialization strategy, use `--imagenet` instead. It builds new prediction heads and may download the ImageNet backbone on first use. Both scripts accept `--device cpu`, `--device cuda` or `--device mps`.

The recipe updates ResNet layer 4 and the prediction heads using AdamW at initial learning rates 0.00015 and 0.001, respectively. A cosine schedule decays to 0.00001. The default seed is 741. Training uses random rotations, scaling and translations. The original data and split assignments remain private, so running this recipe on other data will produce different weights.

| File | Purpose |
| --- | --- |
| `architecture.json` | DeepLabCut model configuration shared by training and inference |
| `model.py` | Constructs the network via DeepLabCut, normalizes inputs and verifies or exports weights |
| `dataset.py` | Validates grouped splits and pixel coordinates, resizes images and augments training frames |
| `train.py` | Fine-tuning, validation and separate test evaluation |
| `track_video.py` and `tracking.py` | Video inference, marker centering, NCC and joint measurements |

Each training run writes `run.json`, `history.csv`, `best.json`, and a `weights/` directory containing SafeTensors and a SHA-256 checksum. The lowest validation loss wins. Existing run folders are never overwritten. Evaluation writes `test.json` with detector loss, mean Euclidean point error in original pixels and PCK10 (fraction of points within 10 pixels). These scores measure the detector before centering and tracking. They do not measure joint angles or ROM.

Keep training and prediction outputs private. The scripts do not anonymize input images. A model trained on sensitive material may retain information about its training examples. Review it before distributing new weights.
