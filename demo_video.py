'''
Run the fine-tuned YOLOv8 model on a video file (or webcam) and save the annotated result.

Example:
    python demo_video.py --weights best.pt --source drone.mp4 --out demo.mp4 --seconds 18
    python demo_video.py --weights best.pt --source 0 --out demo.mp4 --show      (webcam)

Each frame shows boxes, class labels, confidence scores, the live FPS and the object count.
'''
import argparse, os, shutil, subprocess, time
import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="best.pt")
ap.add_argument("--source", required=True, help="video file path, or 0 for the webcam")
ap.add_argument("--out", default="demo.mp4")
ap.add_argument("--seconds", type=float, default=18, help="maximum length of the demo (the assignment asks for 15 to 20 s)")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--show", action="store_true", help="also open a live preview window (press Esc to stop)")
a = ap.parse_args()

model = YOLO(a.weights)
src = 0 if a.source == "0" else a.source
cap = cv2.VideoCapture(src)
assert cap.isOpened(), f"cannot open {a.source}"
fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
if fps_in < 1 or fps_in > 120:
    fps_in = 25
w, h = int(cap.get(3)), int(cap.get(4))
max_frames = int(a.seconds * fps_in)
tmp = a.out + ".tmp.mp4"
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

n, fps_hist, ema = 0, [], None
while cap.isOpened() and n < max_frames:
    ok, frame = cap.read()
    if not ok:
        break
    t0 = time.time()
    r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, max_det=500, verbose=False)[0]
    fps = 1.0 / max(time.time() - t0, 1e-6)
    ema = fps if ema is None else 0.9 * ema + 0.1 * fps      # smoothed FPS so the number is readable
    fps_hist.append(fps)
    out = r.plot()
    thick = max(2, int(h / 540))
    cv2.rectangle(out, (0, 0), (int(w * 0.34), int(h * 0.07)), (0, 0, 0), -1)
    cv2.putText(out, f"FPS: {ema:4.1f} | objects: {len(r.boxes)}", (10, int(h * 0.05)),
                cv2.FONT_HERSHEY_SIMPLEX, h / 900, (0, 255, 0), thick)
    vw.write(out); n += 1
    if a.show:
        cv2.imshow("YOLOv8 demo", out)
        if cv2.waitKey(1) == 27:
            break
cap.release(); vw.release(); cv2.destroyAllWindows()

if shutil.which("ffmpeg"):                                    # re-encode so the video plays everywhere
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", a.out], check=True)
    os.remove(tmp)
else:
    os.replace(tmp, a.out)
print(f"saved {a.out}: {n} frames, {n / fps_in:.1f} s of video, mean inference FPS = {sum(fps_hist) / len(fps_hist):.1f}")
