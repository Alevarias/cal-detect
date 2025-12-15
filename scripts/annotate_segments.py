# Wish I could say this was all my work, but this is purely a chatGPT creation to make annotating easier. 

import os
import cv2
import csv
import time
from typing import List, Tuple, Optional

OUTPUT_CSV = os.path.join('data', 'cal_rep_annotated.csv')
WINDOW_NAME = 'Calisthenics Segment Annotator'


def get_annotated_video_ids() -> set:
    if not os.path.exists(OUTPUT_CSV):
        return set()
    
    annotated = set()
    try:
        with open(OUTPUT_CSV, 'r', newline='') as f:
            reader = csv.reader(f)
            next(reader, None)  # Skip header
            for row in reader:
                if row:  # Non-empty row
                    annotated.add(row[0])  # video_id is first column
    except Exception as e:
        print(f"Warning: could not read {OUTPUT_CSV}: {e}")
    
    return annotated


def ensure_output_csv():
    os.makedirs('data', exist_ok=True)
    # Create file with header if not exists
    if not os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['video_id', 'exercise', 'validity', 'start_frame', 'end_frame'])


def get_video_id(video_path: str) -> str:
    # Use filename without extension as video_id
    base = os.path.basename(video_path)
    vid = os.path.splitext(base)[0]
    return vid


def parse_video_metadata(video_path: str) -> Tuple[str, str, str]:

    video_id = get_video_id(video_path)
    parts = video_id.lower().split('_')
    
    exercise = 'unknown'
    validity = 'unknown'
    
    if len(parts) >= 2:
        # First part = exercise
        if parts[0] in ['pushup', 'squat', 'lunge']:
            exercise = parts[0]
        # Second part = validity
        if parts[1] in ['validrep', 'partialrep', 'badform']:
            validity = parts[1]
    
    return video_id, exercise, validity


def draw_hud(frame, frame_idx: int, total_frames: int, fps: float, playing: bool, marks: List[int], exercise: str, speed: float, video_name: str = "", video_ended: bool = False):
    h, w = frame.shape[:2]
    # Semi-transparent HUD box
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (w - 10, 130), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

    # Text info
    state = 'PLAY' if playing else 'PAUSE'
    if video_ended:
        state = 'END OF VIDEO'
    mark_state = 'await START' if len(marks) == 0 else ('await END' if len(marks) == 1 else 'await END or new START')
    seg_count = max(0, len(marks) - 1)  # Number of completed segments
    timecode = f"{frame_idx/fps:06.2f}s / {total_frames/fps:06.2f}s"

    lines = [
        f"{video_name} | {state} @ {speed:.2f}x | {exercise} | segments: {seg_count}",
        f"frame {frame_idx}/{total_frames} | t: {timecode}",
        f"space: mark | p: play/pause | ←/→: step | ↑: jump to last mark",
        f"r: undo+jump | c: clear | s: save | q: quit",
    ]
    
    if video_ended:
        lines.append("END OF VIDEO: Press 's' to SAVE segments, or ENTER to continue")

    y = 35
    for line in lines:
        cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 25

    # Draw marks timeline
    bar_y = h - 30
    cv2.line(frame, (20, bar_y), (w - 20, bar_y), (255, 255, 255), 2)
    # Map frame indices to bar positions
    for i, m in enumerate(marks):
        x = 20 + int((w - 40) * (m / max(1, total_frames)))
        
        # Color logic:
        # First mark (i==0): green (start only)
        # Last mark (i==len-1): red (end only)
        # Middle marks: yellow (both end+start)
        if len(marks) == 1:
            color = (0, 255, 0)  # Single mark = start
        elif i == 0:
            color = (0, 255, 0)  # Green = first start
        elif i == len(marks) - 1:
            color = (0, 0, 255)  # Red = final end
        else:
            color = (0, 255, 255)  # Yellow = middle marks (end+start)
        
        cv2.circle(frame, (x, bar_y), 5, color, -1)



def save_segments(video_path: str, marks: List[int]):

    rows = []
    vid, exercise, validity = parse_video_metadata(video_path)
    
    # Handle odd marks count (user ended without pairing last start)
    usable = marks
    
    # Need at least 2 marks for a segment
    if len(usable) < 2:
        return 0
    
    # First mark is always segment start
    segment_start = usable[0]
    
    for i in range(1, len(usable)):
        end_frame = usable[i]
        
        # Add segment [segment_start, end_frame]
        if end_frame > segment_start:
            rows.append([vid, exercise, validity, segment_start, end_frame])
        
        # If not the last mark, next mark begins a new segment
        if i < len(usable) - 1:
            segment_start = end_frame
        # else: last mark, stop here

    if not rows:
        return 0

    ensure_output_csv()
    with open(OUTPUT_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    return len(rows)


def annotate_video(video_path: str, speed: float) -> Optional[int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open {video_path}")
        return None

    # Parse metadata from filename
    video_id, exercise, validity = parse_video_metadata(video_path)
    print(f"Detected: exercise={exercise}, validity={validity}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Playback control
    playing = True
    frame_idx = 0
    marks: List[int] = []
    video_ended = False

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 960, 540)

    # Simple last-press cropping behavior:
    # First press = first start (cropping initial dead time)
    # Last press = final end (cropping trailing dead time)
    while True:
        if playing and not video_ended:
            ret, frame = cap.read()
            if not ret:
                # End of video: pause and wait for user to confirm
                playing = False
                video_ended = True
                frame_idx = max(0, total_frames - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    break
            # Pre-pause one second before end to allow save/enter
            if not video_ended and frame_idx >= (total_frames - int(max(1, fps))):
                playing = False
                video_ended = True
                frame_idx = max(0, total_frames - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
            draw_hud(frame, frame_idx, total_frames, fps, playing, marks, exercise, speed, video_id, video_ended)
            cv2.imshow(WINDOW_NAME, frame)
            base_ms = int(1000 / max(1e-3, fps))
            delay = max(1, int(base_ms / max(1e-3, speed)))
            key = cv2.waitKeyEx(delay)
            frame_idx += 1
        else:
            # Paused
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break
            draw_hud(frame, frame_idx, total_frames, fps, playing, marks, exercise, speed, video_id, video_ended)
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKeyEx(50)

        # Key handling
        if key == ord(' '):
            marks.append(frame_idx)
        elif key == ord('p'):
            if not video_ended:
                playing = not playing
        elif key == ord('r'):
            if marks:
                marks.pop()
                if marks:
                    playing = False
                    frame_idx = marks[-1]
        elif key == ord('c'):
            marks.clear()
        elif key == ord('s'):
            saved = save_segments(video_path, marks)
            print(f"Saved {saved} segments for {video_path}")
            break
        elif key == ord('q'):
            print("Quit without saving.")
            break
        elif key == 13 or key == ord('\r'):
            if video_ended:
                print("Confirmed end of video. Moving to next.")
                break
        elif key == 2424832:
            playing = False
            frame_idx = max(0, frame_idx - 1)
        elif key == 2555904:
            playing = False
            frame_idx = min(total_frames - 1, frame_idx + 1)
        elif key == 2490368:
            if marks:
                playing = False
                frame_idx = marks[-1]

    cap.release()
    cv2.destroyWindow(WINDOW_NAME)

    return len(marks) - 1 if len(marks) >= 2 else 0


def list_videos_in_dir(directory: str) -> List[str]:
    vids = []
    annotated = get_annotated_video_ids()
    
    for name in sorted(os.listdir(directory)):
        if name.lower().endswith(('.mp4', '.mov', '.avi', '.mkv')):
            video_id = os.path.splitext(name)[0]
            # Only include videos not already annotated
            if video_id not in annotated:
                vids.append(os.path.join(directory, name))
    
    return vids


def main():

    video = None 
    directory = os.path.join('data', 'raw_videos')
    speed = 2

    ensure_output_csv()

    videos: List[str] = []
    if video:
        videos = [video]
    elif directory:
        videos = list_videos_in_dir(directory)
    else:
        print('No video or directory specified.')
        return

    print(f"Annotating {len(videos)} video(s) at {speed}x speed (auto-parsing exercise/validity from filename)")

    total_segments = 0
    for vp in videos:
        print(f"\n=== {vp} ===")
        count = annotate_video(vp, speed)
        if count is not None:
            total_segments += count
    print(f"\nDone. Total segments annotated: {total_segments}")


if __name__ == '__main__':
    main()
