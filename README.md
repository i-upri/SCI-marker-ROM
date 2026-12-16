# SCI-marker-ROM

**Python 3.12** · DeepLabCut 3 · PyTorch · OpenCV · Weights included

[Quick start](#quick-start) · [Results](#reading-the-results) · [Method](#tracking-method) · [Training](docs/training.md) · [Limitations](#model-and-limitations)

**SCI-marker-ROM** measures lower-limb range of motion (ROM) from a side-view video of one leg. Developed for spinal cord injury (SCI) research, it tracks five physical markers and exports hip, knee and ankle angles for each frame.

The included detector locates the markers. Local image analysis finds their visible centers, and normalized cross-correlation (NCC) follows them through the recording. Processing runs locally without manual point placement.

## Quick start

Use Python 3.12. Clone the repository or [download the ZIP](https://github.com/i-upri/SCI-marker-ROM/archive/refs/heads/main.zip) and extract it. The model weights are included.

```bash
git clone https://github.com/i-upri/SCI-marker-ROM.git
cd SCI-marker-ROM
```

**1. Install the dependencies** from the project directory on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

On Windows, use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell.

**2. Process a side-view recording** with all five markers visible. Replace the example path with your video and choose a new output directory.

```bash
python track_video.py /path/to/clip.mp4 --out ../results/run01 --overlay
```

CPU is the default. Add `--device mps` on a compatible Mac or `--device cuda` on a compatible NVIDIA system. Omit `--overlay` to skip video export.

## Reading the results

| File | Contents |
| --- | --- |
| `frames.csv` | Zero-based frame index, time in seconds, five sets of tracking fields and three angles in degrees |
| `rom.csv` | Frame counts, fraction of valid frames and ROM for each joint |
| `overlay.mp4` | Optional silent video with accepted positions in green |

Coordinates are in original pixels. The origin is at the top left, with x increasing rightwards and y downwards. Time is the frame index divided by nominal fps. Each point has a state, a DeepLabCut score and an NCC value when a match was attempted. NCC describes appearance similarity. A strong match can still follow the wrong object.

| State | Meaning |
| --- | --- |
| `center` | Initial centroid confirmed across the starting window |
| `track` | Template matched |
| `refresh` | Match accepted and template refreshed |
| `reacquired` | A new physical target was found near the network proposal |
| `missing`, `collision` | No accepted center or a conflicting assignment |

The hip angle uses trunk–hip–knee, the knee angle uses hip–knee–ankle, and the ankle angle uses knee–ankle–forefoot. For vectors **u** and **v** pointing from the joint to its two neighboring markers, the internal angle is `atan2(abs(cross(u,v)), dot(u,v))` in degrees, between 0 and 180. A straight knee gives 180°. Each ROM is the maximum minus the minimum valid angle over the entire clip. Missing points and zero-length segments yield NaN. ROM requires at least two valid frames. Check coverage, gaps, extreme values and the overlay before interpreting any result.

## Recording setup

- Use a stationary camera facing the side of one leg. Keep all five markers in view and separated from other high-contrast objects. The expected order is trunk reference, hip, knee, ankle and forefoot.
- Use dark targets on a lighter background or yellow targets on dark backing. Aim for compact, clearly separated shapes. The target is the visible high-contrast region within a marker, excluding its backing.
- The model was developed for landscape 1920 × 1080 recordings at 30 fps. Use at least nine readable frames and a constant frame rate. Keep the markers away from image edges. Detection and search windows are measured in original pixels, so different resolutions and camera distances can change performance.
- Check marker placement before recording. The software measures the geometry defined by the markers. Their positions determine how closely the measurements represent anatomical joint angles.

## Tracking method

1. A ResNet-50 GN DeepLabCut model predicts five coarse positions on RGB frames resized to 448 × 256. Coordinates are mapped back to the original resolution.
2. Initialization uses exactly **nine frames**. NCC compensates for motion relative to frame zero. The initial proposal is the median of accepted positions in that coordinate system.
3. Connected components are evaluated by contrast, geometry, color and distance. The geometric center is the arithmetic mean of the pixels in a selected component. At least six motion-compensated centers must agree within 2.5 pixels of their median. Marker detection does not use manual reference coordinates.
4. A 41 × 41 grayscale template is searched within a 105 × 105 region. A parabolic fit refines the peak. Matches below 0.60, boundary peaks and large disagreements with trusted network predictions trigger a new search. Accepted matches below 0.80 refresh the template.
5. A failed search leaves a gap. The next frame can reacquire a target using a network proposal with score at least 0.5. Network coordinates alone never count as a confirmed physical marker. Between detections, the tracker follows the template rather than recomputing the centroid in every frame.

## Training

[Fine-tune the detector on your own images](docs/training.md) or try the synthetic training example. The guide covers the CSV format, recording-level splits, checkpoint selection and evaluation.

## Model and limitations

The bundled epoch-33 checkpoint was selected by minimum validation loss. The detector was fine-tuned from ImageNet initialization on a small private collection. The data split held out groups of recordings with the same participants represented across splits. Generalization to unseen individuals, other marker designs and different camera setups remains unverified. This release adds strict missing-center handling. Earlier experiments using network fallback do not directly measure this version.

Occlusion, glare, clothing texture, adjacent targets, camera motion and out-of-plane motion can introduce bias or drift. A geometric centroid may differ from a manually chosen landmark. This is a research tool. Independent validation is needed before clinical use.

## Files and privacy

`weights/model.safetensors` contains model tensors. The loader verifies its SHA-256 digest against `weights/SHA256SUMS`. The project includes synthetic tests only. Source recordings, annotations, individual results and training logs are excluded. The code performs inference locally. Treat your own inputs, generated measurements and overlays as sensitive. Keep them outside the release folder. The Git ignore file allows only distribution files by default.

## Acknowledgments

Built with [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut), [PyTorch](https://pytorch.org/) and [OpenCV](https://opencv.org/). See also [Mathis et al., Nature Neuroscience (2018)](https://doi.org/10.1038/s41593-018-0209-y). Dependencies retain their respective licenses.
