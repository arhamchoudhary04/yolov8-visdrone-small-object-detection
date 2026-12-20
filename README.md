# Small object detection with YOLOv8 on VisDrone

Assignment 2 for AI 375 Computer Vision. The question is whether fine-tuning a COCO-pretrained YOLOv8n on drone images makes it better at finding small objects, and by how much.

Short version: it does, by a lot. On the VisDrone test-dev images, mAP@0.5 goes from 0.062 for the pretrained model to 0.261 after fine-tuning, and the speed stays the same.

## Results

Everything below is measured on the 1,610 test-dev images at 640 px input, on a Tesla T4. The test images were not used for training or for choosing the checkpoint.

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | ms per image | FPS |
|---|---|---|---|---|---|---|
| Baseline (raw) | 0.024 | 0.133 | 0.011 | 0.005 | 8.4 | 119 |
| Baseline (class mapped) | 0.210 | 0.085 | 0.062 | 0.033 | 8.4 | 119 |
| Fine-tuned | 0.386 | 0.289 | 0.261 | 0.145 | 8.4 | 119 |

The pretrained model predicts the 80 COCO classes, while VisDrone has 10 classes numbered differently (COCO id 1 is bicycle, VisDrone id 1 is people). Scoring it directly, the "raw" row, punishes it for that mismatch. The "class mapped" row converts the VisDrone labels to COCO classes first (pedestrian and people become person, van becomes car, motor becomes motorcycle) and leaves out tricycle and awning-tricycle, which have no COCO match. I treat the mapped row as the fair baseline and use it for the comparisons below. The time per image includes preprocessing and non-max suppression but not reading the file.

### Object size

About 68% of the training boxes are under 16 px at 640 px input, and another 22% are between 16 and 32 px, so most of this dataset is small objects. The table shows recall at confidence 0.25 on 100 test images spread across the test set (4,569 objects). The baseline is scored against the class-mapped labels, so its object count is a little lower than the number shown.

| Object size | Objects | Baseline recall | Fine-tuned recall |
|---|---|---|---|
| tiny (below 16 px) | 3187 | 0.014 | 0.234 |
| small (16 to 32 px) | 1042 | 0.173 | 0.681 |
| medium or larger | 340 | 0.336 | 0.785 |

### Sparse and crowded images

The test images were split at the median object count (36 objects per image) and both models were scored on each half.

| Subset | Model | Images | Recall | mAP@0.5 |
|---|---|---|---|---|
| sparse | Baseline (class mapped) | 795 | 0.093 | 0.072 |
| sparse | Fine-tuned | 795 | 0.304 | 0.294 |
| crowded | Baseline (class mapped) | 815 | 0.080 | 0.059 |
| crowded | Fine-tuned | 815 | 0.286 | 0.247 |

Both models do a little worse on crowded images, but the gain from fine-tuning is about the same in both halves.

### False positives

On the same 100 images at confidence 0.25, the baseline makes 1.5 false positives per image and the fine-tuned model makes 8.7. The share of detections that are correct is about the same (0.685 against 0.664), because the fine-tuned model also finds many more real objects (recall 0.074 against 0.377). This pooled precision differs from the table above because Ultralytics averages precision over classes at its own best threshold.

### Classes

Best classes after fine-tuning (mAP@0.5): car (0.656), bus (0.488), truck (0.306). Weakest: bicycle (0.061), people (0.108), awning-tricycle (0.138).

## Training

| Setting | Value |
|---|---|
| Base weights | yolov8n.pt (COCO) |
| Data | VisDrone2019-DET through Ultralytics: 6,471 train, 548 val, 1,610 test-dev |
| Epochs | 50 (best checkpoint at epoch 50) |
| Batch size, image size | 16, 640 |
| Optimizer | AdamW, lr0 0.001, lrf 0.01 |
| Early stopping patience | 20 |
| Seed | 42 |
| Training time | about 45 minutes on a Tesla T4 |

The full list of arguments is in `results/training/training_args.yaml`.

## Running it

Install the requirements with `pip install -r requirements.txt`.

The notebook was run on Kaggle with the GPU and internet turned on. It downloads VisDrone itself through Ultralytics, so there is nothing to prepare. The paths in it (`/kaggle/temp` for the data and an input folder for the demo video) are Kaggle paths. Set `DEMO_VIDEO = None` to skip the video step, or point it at your own file.

To run the model on a video:

```
python demo_video.py --weights models/best.pt --source your_video.mp4 --out demo.mp4 --seconds 18
```

Add `--show` for a live preview window, or use `--source 0` for a webcam. Each frame shows boxes, class names, confidence, the FPS and the object count.

## Demo video

`demo/demo_video_output.mp4` is about 16 seconds of the fine-tuned model running on a drone clip, "Flying over an expansive highway" from Mixkit (free license). `results/figures/demo_frames.png` has a few frames from it.

## Files

```
README.txt                                     dataset, preprocessing, environment, seed and reproduction steps
yolov8_visdrone_small_object_detection.ipynb   full notebook with outputs
demo_video.py                                  script for running the model on a video
models/best.pt                                 fine-tuned weights
demo/                                          demo video
results/tables/                                comparison, per class, size, crowded and false positive tables
results/training/                              per-epoch results and training settings
results/figures/                               curves, charts and detection examples
```

## Limitations

- This is a single training run with one seed. GPU runs can vary a little, so a difference of a point or two in mAP should not be read into.
- YOLOv8n is the smallest model, and at 640 px a tiny object is only a few pixels wide. A larger input size, tiled inference or a bigger model would probably help.
- Bicycle, people and the tricycle classes are still weak. They have few examples and are very small.
- The size and false positive numbers come from 100 test images, not the whole test set.
- The demo shows behaviour on one clip and is not a measurement.

## Data and credits

VisDrone is from Zhu et al., "Vision Meets Drones: A Challenge" (2018). The data is not included here. YOLOv8 and the training code are from [Ultralytics](https://github.com/ultralytics/ultralytics).
