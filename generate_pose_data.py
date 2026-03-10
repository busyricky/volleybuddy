import cv2
from ultralytics import YOLO
from metrics import angle_3pts
import json
import argparse

parser = argparse.ArgumentParser(description="Generate pose data from volleyball video using YOLOv8 pose estimation.")
parser.add_argument("--video", default="spike.mov", help="Path to original video file")
parser.add_argument("--output", default="frames_data.json", help="Output JSON file path")
args = parser.parse_args()

VIDEO_PATH = args.video
OUTPUT_PATH = args.output

# COCO keypoint indices
KP = {
    "right_shoulder": 6,
    "right_elbow": 8,
    "right_wrist": 10,
    "right_hip": 12,
    "right_knee": 14,
    "right_ankle": 16,
}

model = YOLO("yolov8m-pose.pt")

def main(show_debug = False):
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Opened video: {VIDEO_PATH}, fps={fps}")

    frames_data = []

    results = model(VIDEO_PATH, stream=True, verbose=False)

    for frame_idx, result in enumerate(results):
        # if (frame_idx<40): continue

        # skip if no people detected
        if result.keypoints is None or len(result.boxes) == 0:
            continue

        # Pick the most confident person
        best_idx = result.boxes.conf.argmax()
        kps = result.keypoints[best_idx].xy[0].cpu().numpy()
        conf = result.keypoints[best_idx].conf[0].cpu().numpy()

        shoulder = kps[KP["right_shoulder"]]
        elbow = kps[KP["right_elbow"]]
        wrist = kps[KP["right_wrist"]]

        shoulder_conf = conf[KP["right_shoulder"]]
        elbow_conf = conf[KP["right_elbow"]]
        wrist_conf = conf[KP["right_wrist"]]
        avg_conf = round(float((shoulder_conf + elbow_conf + wrist_conf) / 3), 2)

        ang = angle_3pts(shoulder, elbow, wrist)

        frames_data.append({
            "frame": frame_idx,
            "time_ms": round(frame_idx * (1000 / fps), 1),
            "elbow_angle": round(ang, 1),
            "elbow_conf": round(float(elbow_conf), 2),
            "keypoints": {
                "shoulder": [round(float(shoulder[0]), 1), round(float(shoulder[1]), 1)],
                "elbow":    [round(float(elbow[0]), 1),    round(float(elbow[1]), 1)],
                "wrist":    [round(float(wrist[0]), 1),    round(float(wrist[1]), 1)],
            },
        })

        print(f"frame={frame_idx} time_ms={frames_data[-1]['time_ms']} elbow_angle={ang:.1f} angle_conf={avg_conf:.2f}")

        # debug visualization
        if show_debug:
            frame = result.orig_img

            h, w, _ = frame.shape

            shoulder_pt = (int(shoulder[0]), int(shoulder[1]))
            elbow_pt = (int(elbow[0]), int(elbow[1]))
            wrist_pt = (int(wrist[0]), int(wrist[1]))

            cv2.circle(frame, shoulder_pt, 8, (255, 0, 0), -1)  # blue
            cv2.circle(frame, elbow_pt,    8, (0, 255, 0), -1)  # green
            cv2.circle(frame, wrist_pt,    8, (0, 0, 255), -1)  # red

            cv2.putText(frame,
                        f"Frame: {frame_idx}  Angle: {ang:.1f}",
                        (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2)
            cv2.putText(frame,
                        f"ElbowConf: {elbow_conf:.2f} ShoulderConf: {shoulder_conf:.2f} WristConf: {wrist_conf:.2f}",
                        (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2) 
            
            cv2.imshow("Debug", frame)

            key = cv2.waitKey(0)
            if key == ord('q'): # end all processing on 'q' key
                break

    cap.release()

    with open(OUTPUT_PATH,"w") as f:
        json.dump(frames_data, f, indent=2)

    print(f"Done. Processed {len(frames_data)} frames with pose data. Output saved to {OUTPUT_PATH}")

if __name__ == "__main__":    
    main(show_debug = False)
