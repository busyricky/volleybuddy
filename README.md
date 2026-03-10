# VolleyBuddy 🏐

AI-powered volleyball spike analysis using computer vision and LLM coaching feedback.

Upload a spike video → get frame-by-frame biomechanical data → receive specific, data-driven coaching suggestions.

---

## How It Works

1. **Pose Estimation** (`generate_pose_data.py`) — runs YOLOv8-pose on your video to extract joint positions and compute elbow angles for every frame, saving results to `frames_data.json`
2. **AI Coaching** (`analyze_pose_data.py`) — sends the full frame-by-frame data to Google Gemini, which returns 3–5 specific coaching suggestions referencing actual timestamps and angles
3. **Annotated Video** (`visualize_overlay.py`) — renders the skeleton overlay, joint angles, and confidence scores onto the original video

## Demo

![annotated spike video](demo.gif) <!-- TODO: add gif of demo -->

---

## Tech Stack

- [YOLOv8-pose](https://docs.ultralytics.com/tasks/pose/) (Ultralytics) — pose estimation
- [OpenCV](https://opencv.org/) — video processing and visualization
- [Google Gemini](https://ai.google.dev/) (`gemini-2.5-flash`) — LLM coaching feedback
- Python, NumPy

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/busyricky/volleybuddy.git
cd volleybuddy
```

### 2. Install dependencies

```bash
pip install ultralytics opencv-python google-generativeai numpy
```

YOLOv8 model weights (`yolov8m-pose.pt`) will be downloaded automatically on first run.

### 3. Set your Gemini API key

```bash
export GEMINI_API_KEY=your_api_key_here
```

Get a free API key at [aistudio.google.com](https://aistudio.google.com).

---

## Usage

### Step 1 — Generate pose data

```bash
python generate_pose_data.py --video spike.mov
```

Output: `frames_data.json`

### Step 2 — Get AI coaching feedback

```bash
python analyze_pose_data.py
```

Output: coaching suggestions printed to terminal

### Step 3 — Generate annotated video (optional)

```bash
python visualize_overlay.py --video spike.mov --output annotated.mp4
```

---

## Example Output

```
As an expert volleyball coach analyzing this biomechanical data, here are my observations and specific coaching suggestions for the athlete's spike:

1.  **Excellent Deep Cocking (Loading Phase):**
    The athlete demonstrates a superb "bow and arrow" position, achieving an impressively deep elbow flexion of just **1.6 degrees at 532.2 ms (Frame 32)**. This deep cocking is fundamental for generating significant power and arm speed, indicating strong preparation and shoulder rotation capabilities. This is a significant strength to maintain and build upon.

2.  **Incomplete Elbow Extension at Contact:**
    Despite the excellent cocking, the data suggests the athlete is not achieving optimal elbow extension at the critical point of contact with the ball. After the deep flexion, the elbow only extends to a maximum of **127.1 degrees at 665.3 ms (Frame 40)** before the angle begins to decrease again. A fully effective "arm whip" in spiking aims for an elbow angle closer to **180 degrees (straight arm)** directly through the moment of contact. This incomplete extension means the athlete is likely leaving significant power and ball velocity on the table.

3.  **Focus on Driving Through the Ball for Full Whip:**
    The immediate re-flexion of the elbow after reaching 127.1 degrees (dropping to 73.0 degrees by 748.4 ms, Frame 45) suggests that the athlete might be decelerating the arm too early or not fully driving their hand *through* the ball. To correct this, work on drills that emphasize reaching high and extending the arm completely through the intended contact point, allowing the natural momentum to create the full "whip" action. Imagine striking *through* the ball rather than *at* it, ensuring the elbow straightens closer to 180 degrees at impact to maximize power transfer and hand-speed deceleration *after* contact.
```

---

## Known Limitations

- **Wrist occlusion at contact** — at the moment of spike contact, the wrist is often occluded by the ball or body from a standard 2D camera angle, causing lower confidence scores on wrist keypoints. This is a fundamental constraint of single-camera 2D pose estimation.
- **Single athlete** — the pipeline selects the most confident detection per frame, which works well for solo drills but may behave unexpectedly in multi-player footage.
- **Right arm only** — currently tracks the right hitting arm. Left-handed hitters would need the keypoint indices updated.

---

## Project Structure

```
volleybuddy/
├── generate_pose_data.py   # YOLOv8 pose extraction → frames_data.json
├── analyze_pose_data.py    # Gemini LLM coaching analysis
├── visualize_overlay.py    # Annotated video rendering
├── metrics.py              # Angle calculation utilities
└── README.md
```

---

## Roadmap

- [ ] Streamlit web UI (upload video in browser, see results without CLI)
- [ ] Additional joints: shoulder rotation, hip-shoulder kinetic chain
- [ ] Spike phase detection (approach → jump → wind-up → contact → follow-through)