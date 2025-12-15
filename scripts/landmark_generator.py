import os
import csv
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

# MediaPipe setup
mp_pose = mp.solutions.pose
POSE_LANDMARKS = mp_pose.PoseLandmark
NUM_LANDMARKS = 33

# Landmark names (ordered 0-32)
LANDMARK_NAMES = [name.name for name in POSE_LANDMARKS]

OUTPUT_CSV = os.path.join('data', 'normalized_landmarks.csv')


def get_video_id(video_path: str) -> str:
    base = os.path.basename(video_path)
    return os.path.splitext(base)[0]


def get_processed_video_ids() -> set:
    if not os.path.exists(OUTPUT_CSV):
        return set()
    
    processed = set()
    try:
        with open(OUTPUT_CSV, 'r', newline='') as f:
            reader = csv.reader(f)
            next(reader, None)  # Skip header
            for row in reader:
                if row:
                    processed.add(row[0])  # video_id is first column
    except Exception as e:
        print(f"Couldn't read {OUTPUT_CSV}: {e}")
    
    return processed


def ensure_output_csv():
    os.makedirs('data', exist_ok=True)
    
    if not os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            # Header: video_id, frame_number, then landmark columns with velocity
            header = ['video_id', 'frame_number']
            for name in LANDMARK_NAMES:
                header.extend([f'{name}_x', f'{name}_y', f'{name}_z', f'{name}_visibility', f'{name}_velocity'])
            writer.writerow(header)


def normalize_landmarks_hip_centered(landmarks_list, h, w):
    result = np.zeros((NUM_LANDMARKS, 4))
    
    if landmarks_list is None:
        return result
    
    # Extract raw coordinates and visibility
    coords = np.zeros((NUM_LANDMARKS, 4))
    for i, lm in enumerate(landmarks_list.landmark):
        coords[i] = [lm.x, lm.y, lm.z, lm.visibility if hasattr(lm, 'visibility') else 1.0]
    
    # Compute hip midpoint (indices 23=LEFT_HIP, 24=RIGHT_HIP)
    left_hip = coords[23]
    right_hip = coords[24]
    hip_mid = (left_hip + right_hip) / 2
    
    # Compute torso length (shoulder to hip distance)
    # Indices 11=LEFT_SHOULDER, 12=RIGHT_SHOULDER
    left_shoulder = coords[11]
    right_shoulder = coords[12]
    shoulder_mid = (left_shoulder + right_shoulder) / 2
    
    torso_length = np.linalg.norm(shoulder_mid[:3] - hip_mid[:3])
    
    # Fallback to image height if torso is too small
    if torso_length < 1e-6:
        torso_length = h / 2
    
    # Normalize: subtract hip_mid, scale by torso_length
    for i in range(NUM_LANDMARKS):
        normalized = coords[i].copy()
        # Subtract hip center (only x, y, z, not visibility)
        normalized[:3] -= hip_mid[:3]
        # Scale by torso length
        normalized[:3] /= torso_length
        result[i] = normalized
    
    return result


def process_video(video_path: str) -> int:

    video_id = get_video_id(video_path)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open {video_path}")
        return 0
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    print(f"Processing {video_id}: {total_frames} frames @ {fps:.1f} fps")
    
    rows = []
    frame_idx = 0
    prev_normalized = None
    
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect pose
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Normalize landmarks
            normalized = normalize_landmarks_hip_centered(results.pose_landmarks, h, w)
            
            # Compute velocities (frame-to-frame displacement)
            velocities = np.zeros(NUM_LANDMARKS)
            if prev_normalized is not None:
                for i in range(NUM_LANDMARKS):
                    # Velocity is L2 distance in normalized coordinate space
                    dist = np.linalg.norm(normalized[i, :3] - prev_normalized[i, :3])
                    velocities[i] = dist
            
            # Build row: video_id, frame_number, then flattened landmarks with velocities
            row = [video_id, frame_idx]
            for i in range(NUM_LANDMARKS):
                row.extend([normalized[i, 0], normalized[i, 1], normalized[i, 2], normalized[i, 3], velocities[i]])
            rows.append(row)
            
            prev_normalized = normalized.copy()
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"    → Frame {frame_idx}/{total_frames}")
    
    cap.release()
    
    # Write to CSV
    if rows:
        ensure_output_csv()
        with open(OUTPUT_CSV, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(rows)
    
    print(f"  ✓ Saved {len(rows)} frames for {video_id}")
    return len(rows)


def list_videos_in_dir(directory: str) -> list:
    processed = get_processed_video_ids()
    vids = []
    
    for name in sorted(os.listdir(directory)):
        if name.lower().endswith(('.mp4', '.mov', '.avi', '.mkv')):
            video_id = os.path.splitext(name)[0]
            if video_id not in processed:
                vids.append(os.path.join(directory, name))
    
    return vids


def main():
    print("=== Landmark Generator ===")
    print("Extracting and normalizing all 33 MediaPipe landmarks...")
    
    video_dir = os.path.join('data', 'raw_videos')
    if not os.path.exists(video_dir):
        print(f"Error: {video_dir} not found")
        return
    
    videos = list_videos_in_dir(video_dir)
    
    if not videos:
        print("No new videos to process (all already in normalized_landmarks.csv)")
        return
    
    print(f"\nFound {len(videos)} new video(s) to process\n")
    
    total_frames = 0
    for vp in videos:
        frames = process_video(vp)
        total_frames += frames
    
    print(f"\n Done. Total frames extracted: {total_frames}")
    print(f"  Output: {OUTPUT_CSV}")


if __name__ == '__main__':
    main()
