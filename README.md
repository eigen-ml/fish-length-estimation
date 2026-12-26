# fish-length-estimation

[![tests](https://github.com/eigen-ml/fish-length-estimation/actions/workflows/tests.yml/badge.svg)](https://github.com/eigen-ml/fish-length-estimation/actions/workflows/tests.yml)

Estimating the length and weight of fish from camera images, aimed at trout farms where fish are still weighed by hand in small samples. Work in progress: the measurement part is written and tested, the detector is trained only on a public dataset of reef fish, and nothing has been checked against measured trout yet.

![Detector output on test images](docs/img/predictions.jpg)

## How it works

1. Detect each fish with a YOLO model (bounding box, or a mask with a segmentation model).
2. Measure its length in pixels. With a mask, the outline is projected on its principal axis and the extent is the length, which does not depend on how the fish is rotated in the image. With only a box, the longer side is used, which is correct only for fish lying parallel to the image edges.
3. Scale pixels to centimetres with an object of known length in the same plane as the fish (a ruler or a marker on the tank wall).
4. Estimate weight from length with W = a·L^b. The default a = 0.01, b = 3 corresponds to Fulton's condition factor K = 1.0; `fit_length_weight` fits a and b to fish that were actually measured and weighed.

<img src="docs/img/measurement.png" width="380" alt="Length measured along the principal axis of a mask">

```python
from fishsize import mask_length_px, scale_cm_per_px, weight_from_length

cm_per_px = scale_cm_per_px(reference_length_px=412, reference_length_cm=20)
length_cm = mask_length_px(mask) * cm_per_px
weight_g = weight_from_length(length_cm)
```

## Status

| Part | State |
| --- | --- |
| Length from mask / box, scale, length–weight relation | done, unit tests on synthetic fish shapes (length within 2% at any rotation) |
| Dataset preparation (Roboflow export → single "fish" class, duplicate removal) | done, tested |
| Detector | YOLOv8n trained on a public reef-fish dataset, see below |
| Segmentation model | not yet (needs mask labels) |
| Trout images with a reference object, weighed fish for calibration | not yet |

## Detector baseline

Dataset: [Roboflow "Fish" v1](https://universe.roboflow.com/roboflow-gw7yv/fish-yzfml/dataset/1) (public domain), 680 underwater images of reef fish at 416×416. The export labels 13 fish families under two naming schemes and contains every image twice; `scripts/prepare_dataset.py` merges all classes into one "fish" class and keeps one copy of each image, which leaves 476 / 136 / 68 images for train / validation / test.

YOLOv8n (COCO-pretrained, 3.0 M parameters) fine-tuned for 40 epochs at 416 px on a laptop CPU (Intel i5-13420H, about 40 minutes), seed 0:

| Split | Images | Boxes | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| Validation (best epoch) | 136 | 330 | 0.813 | 0.831 | 0.882 | 0.618 |
| Test | 68 | 207 | 0.803 | 0.768 | 0.832 | 0.539 |

The image at the top shows six test images: most single fish are found with tight boxes, while in crowded scenes (bottom right) some fish are missed and some boxes cover only part of a fish. Inference took about 20 ms per image on the same CPU. The weights are not in the repository; `train_detector.py` reproduces them.

These are reef fish photographed by divers, not trout in a tank or raceway, so this number says little about performance on a farm. It is a starting point to fine-tune from once trout images are labelled.

## Usage

```bash
pip install ".[detect]"

python scripts/prepare_dataset.py Fish.v1-416x416.yolov8.zip datasets/fish
python scripts/train_detector.py datasets/fish/data.yaml --epochs 40
python scripts/make_figures.py --model runs/detect/fish/weights/best.pt --data datasets/fish
python scripts/measure.py tank.mp4 --model runs/detect/fish/weights/best.pt \
       --ref-px 412 --ref-cm 20 --out measurements.csv
```

`measure.py` writes one row per detection: frame, confidence, method (mask or box), length in pixels and cm, and estimated weight.

## Next steps

- Collect trout images with a ruler or marker in view, label masks, and train a segmentation model.
- Measure and weigh a sample of fish to fit a and b and to check the length error.
- Track fish across video frames so each fish is counted once.

## Tests

```bash
pip install ".[test]"
pytest
```

The tests cover the geometry and the dataset conversion; they do not need Ultralytics or a GPU.

## Authors

This project was developed jointly by:

- Ata Berk Öztürk
- Kutay Dolunay

## License

MIT for the code. The dataset and pretrained weights have their own licenses (Roboflow dataset: public domain; Ultralytics YOLO: AGPL-3.0).
