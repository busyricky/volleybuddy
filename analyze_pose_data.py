import json
from google import genai
import os

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

with open("frames_data.json") as f:
    frames_data = json.load(f)

# Summarize — don't send every frame, just the key stats
elbow_angles = [f["elbow_angle"] for f in frames_data]

summary = {
    "total_frames": len(frames_data),
    "elbow_angle_min": min(elbow_angles),
    "elbow_angle_max": max(elbow_angles),
    "elbow_angle_avg": round(sum(elbow_angles) / len(elbow_angles), 1),
}

# prompt = f"""You are an expert volleyball coach analyzing biomechanical data from a spike attempt.

# Here is the analysis:
# {json.dumps(summary, indent=2)}

# Provide 3-5 specific coaching suggestions based on this data. Reference the actual numbers."""

prompt = f"""You are an expert volleyball coach analyzing biomechanical data from a spike.

The data is frame-by-frame with timestamps. Each frame has:
- time_ms: the time in milliseconds from the start of the video
- elbow_angle: the angle of the right elbow in degrees (straight arm is 180, fully bent is 0)
- elbow_conf/shoulder_conf/wrist_conf: the confidence score (0 to 1) of the elbow/shoulder/wrist measurement

Here is the full data:
{json.dumps(frames_data, indent=2)}
 
Provide 3-5 specific coaching suggestions based on this data. Reference the actual numbers."""

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt
)
print(response.text)