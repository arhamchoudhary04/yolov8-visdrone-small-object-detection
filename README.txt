README.txt
Small object detection with YOLOv8 on VisDrone
AI 375 Computer Vision, Assignment 2

DATASET
  VisDrone2019-DET (images taken from drones), downloaded through Ultralytics using
  VisDrone.yaml. Ten classes: pedestrian, people, bicycle, car, van, truck, tricycle,
  awning-tricycle, bus, motor.

  The full official splits were used. No subsets.
    train      6,471 images   343,205 objects
    val          548 images    38,759 objects
    test-dev   1,610 images    75,102 objects   (called "test" in the notebook)

  The three splits do not overlap. The test images were never used for training. The
  best checkpoint (best.pt) was picked on the validation split. Both models were scored
  on the same 1,610 test images.

PREPROCESSING
  - The Ultralytics download script converts the VisDrone annotations (left, top, width,
    height, score, category, ...) to YOLO format: class, x center, y center, width and
    height, all normalised to the image size. Regions marked as ignored (score 0) are
    skipped and the class numbers are shifted from 1-10 to 0-9.
  - Images are resized so the long side is 640 px, with padding to keep the aspect ratio.
    The baseline and the fine-tuned model use the same 640 px setting.
  - Fine-tuning used the default Ultralytics augmentations (mosaic, flips, colour and
    scale changes). Mosaic is switched off for the last 10 epochs.
  - Nothing is applied to the test images except the resize.

EXECUTION ENVIRONMENT
  Kaggle notebook, Tesla T4 GPU
  Python 3.13.16, ultralytics 8.4.250, torch 2.11.0+cu130

REQUIRED LIBRARIES
  ultralytics (brings in torch and torchvision), opencv-python, numpy, pandas, matplotlib,
  pillow. Install with: pip install -r requirements.txt

RANDOM SEED
  42. It is set for python's random, numpy and torch, and passed to Ultralytics as seed=42.
  GPU runs are not bit-for-bit repeatable, so expect small differences if you run it again.

TRAINING CONFIGURATION
  Base weights yolov8n.pt (COCO), 50 epochs, batch size 16, image size 640, optimizer
  AdamW with lr0 0.001 and lrf 0.01, early stopping patience 20, 4 data workers, images
  cached in RAM. The full list of arguments is in results/training/training_args.yaml.
  Training took about 45 minutes.

HOW TO REPRODUCE
  1. Open yolov8_visdrone_small_object_detection.ipynb on Kaggle, or on any machine with
     a GPU. On Kaggle, turn on the GPU and internet in the session options.
  2. Run all cells from top to bottom. The notebook installs the libraries, downloads
     VisDrone, runs the baseline, fine-tunes, evaluates both models and makes the tables,
     figures and the saved weights. Allow about an hour on a T4.
  3. The settings (epochs, batch size, image size, and so on) are in the configuration
     cell near the top.
  4. To make a demo video from your own clip:
       python demo_video.py --weights models/best.pt --source your_video.mp4 --out demo.mp4 --seconds 18
     The notebook has a DEMO_VIDEO setting for this. Leave it as None to skip.

MAIN RESULT (test split, 1,610 images)
  Pretrained model, class mapped to VisDrone:  mAP@0.5 0.062   mAP@0.5:0.95 0.033
  Fine-tuned model:                            mAP@0.5 0.261   mAP@0.5:0.95 0.145
  Precision, recall, speed and the other tables are in results/tables and in README.md.

FILES
  yolov8_visdrone_small_object_detection.ipynb   notebook with all outputs
  demo_video.py                                  script for running the model on a video
  models/best.pt                                 fine-tuned weights
  demo/demo_video_output.mp4                     demo video
  results/tables/                                evaluation and comparison tables (csv)
  results/training/                              per-epoch results and training settings
  results/figures/                               curves, charts and detection examples
