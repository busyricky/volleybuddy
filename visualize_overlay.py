import cv2
import json
import argparse

### Parse params from CLI
parser = argparse.ArgumentParser(description="Render pose overlay onto volleyball video.")
parser.add_argument("--video", required=True, help="Path to original video file")
parser.add_argument("--data", default="frames_data.json", help="Path to JSON frame data")
parser.add_argument("--output", default="annotated.mp4", help="Output video file path")
args = parser.parse_args()

### Load pose data from json file
with open(args.data) as f:
    frames_data = json.load(f)

frame_lookup = {entry["frame"]: entry for entry in frames_data}

### Open video and prepare output (set size, etc)
cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {args.video}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) ## total amount of frames

out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

### Set some constants for visualization
FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.65
THICKNESS  = 2
PAD        = 10

JOINT_COLOR = (0, 255, 255)   # yellow — joints
BONE_COLOR  = (255, 255, 255) # white  — limb lines
TEXT_GRAY   = (220, 220, 220) # gray   - text

def conf_color(conf):
    """ Color of confidence score: green - high, yellow - ok, red - unreliable"""
    if conf > 0.99: return (0, 200, 0)
    if conf > 0.95: return (0, 200, 255)
    return (0, 0, 220)

def pt(coords):
    """ Convert [x,y] to integer tuple (x,y) for OpenCV functions """
    return (int(coords[0]), int(coords[1]))

### Loop through video frame by frame, draw pose and show metrics
def draw_frame(frame, frame_idx, record):
    h, w = frame.shape[:2]

    # Put the frame number in the top left
    cv2.putText(frame, f"Frame: {frame_idx}", (PAD, PAD + 20),
                FONT, FONT_SCALE, TEXT_GRAY, THICKNESS, cv2.LINE_AA)
    
    if record is None:
        return
    
    angle = record.get("elbow_angle")
    conf = record.get("elbow_conf")
    kps = record.get("keypoints")
    color = conf_color(conf)

    # Draw the skeleton (lines) and joints (circles on top)
    if kps:
        shoulder = pt(kps["shoulder"])
        elbow = pt(kps["elbow"])
        wrist = pt(kps["wrist"])

        cv2.line(frame, shoulder, elbow, BONE_COLOR, 2, cv2.LINE_AA)
        cv2.line(frame, elbow, wrist, BONE_COLOR, 2, cv2.LINE_AA)

        cv2.circle(frame, shoulder, 6, JOINT_COLOR, -1)
        cv2.circle(frame, elbow, 6, JOINT_COLOR, -1)
        cv2.circle(frame, wrist, 6, JOINT_COLOR, -1)

        # Add the angle text near the elbow
        if angle is not None:
            cv2.putText(frame, f"{angle:.1f}°",
                        (elbow[0] + 10, elbow[1] - 10),
                        FONT, FONT_SCALE, color, THICKNESS, cv2.LINE_AA)
            
    # Elbow angle + confidence — top right
    angle_text = f"Elbow: {angle:.1f}°" if angle is not None else "Elbow: --"
    conf_text  = f"Conf:  {conf:.2f}"   if conf  is not None else "Conf:  --"

    for i, text in enumerate([angle_text, conf_text]):
        (tw, th), _ = cv2.getTextSize(text, FONT, FONT_SCALE, THICKNESS)
        cv2.putText(frame, text, (w - tw - PAD, PAD + 20 + i * (th + 8)),
                    FONT, FONT_SCALE, color, THICKNESS, cv2.LINE_AA)       
        
### Main loop - read each frame, call draw_frame function which will directly edit the frame, then add the edited frame to the output video file
print(f"Processing video with {total} frames at {fps:.2f} FPS...")
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    record = frame_lookup.get(frame_idx)
    draw_frame(frame, frame_idx, record)
    out.write(frame)

    if frame_idx % 30 == 0:
        print(f"  {frame_idx}/{total}")

    frame_idx += 1

cap.release()
out.release()
print(f"Done. Output video file was saved to {args.output}")