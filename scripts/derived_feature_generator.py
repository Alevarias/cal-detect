import os
import csv
import math
from collections import defaultdict

import numpy as np

# Paths
DATA_DIR = os.path.join('data')
NORM_CSV = os.path.join(DATA_DIR, 'normalized_landmarks.csv')
DERIVED_CSV = os.path.join(DATA_DIR, 'derived_dataset.csv')
COMBINED_CSV = os.path.join(DATA_DIR, 'combined_dataset.csv')

# Landmark index map for MediaPipe Pose
LM = {
    'NOSE': 0,
    'LEFT_EYE_INNER': 1, 'LEFT_EYE': 2, 'LEFT_EYE_OUTER': 3,
    'RIGHT_EYE_INNER': 4, 'RIGHT_EYE': 5, 'RIGHT_EYE_OUTER': 6,
    'LEFT_EAR': 7, 'RIGHT_EAR': 8,
    'MOUTH_LEFT': 9, 'MOUTH_RIGHT': 10,
    'LEFT_SHOULDER': 11, 'RIGHT_SHOULDER': 12,
    'LEFT_ELBOW': 13, 'RIGHT_ELBOW': 14,
    'LEFT_WRIST': 15, 'RIGHT_WRIST': 16,
    'LEFT_PINKY': 17, 'RIGHT_PINKY': 18,
    'LEFT_INDEX': 19, 'RIGHT_INDEX': 20,
    'LEFT_THUMB': 21, 'RIGHT_THUMB': 22,
    'LEFT_HIP': 23, 'RIGHT_HIP': 24,
    'LEFT_KNEE': 25, 'RIGHT_KNEE': 26,
    'LEFT_ANKLE': 27, 'RIGHT_ANKLE': 28,
    'LEFT_HEEL': 29, 'RIGHT_HEEL': 30,
    'LEFT_FOOT_INDEX': 31, 'RIGHT_FOOT_INDEX': 32,
}

DERIVED_HEADER = [
    'video_id', 'frame_number',
    'elbow_angle_left', 'elbow_angle_right', 'elbow_angle_mirrored',
    'knee_angle_left', 'knee_angle_right', 'knee_angle_mirrored',
    'hip_angle_deg', 'torso_angle_deg',
    'elbow_angle_left_velocity', 'elbow_angle_right_velocity',
    'knee_angle_left_velocity', 'knee_angle_right_velocity',
    'hip_angle_velocity', 'torso_angle_velocity',
]


def ensure_csv_header(path: str, header: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, 'w', newline='') as f:
            csv.writer(f).writerow(header)


def angle(a, b, c):
    a = np.array(a[:2])
    b = np.array(b[:2])
    c = np.array(c[:2])
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-6:
        return 0.0
    cosang = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return math.degrees(math.acos(cosang))


def torso_angle_to_horizontal(shoulder_mid, hip_mid):
    v = np.array(hip_mid[:2]) - np.array(shoulder_mid[:2])
    if np.linalg.norm(v) < 1e-6:
        return 0.0
    horiz = np.array([1.0, 0.0])
    denom = np.linalg.norm(v) * np.linalg.norm(horiz)
    cosang = float(np.clip(np.dot(v, horiz) / denom, -1.0, 1.0))
    ang = math.degrees(math.acos(cosang))
    return min(ang, 180.0 - ang)


def parse_norm_row(row, lm_names):
    video_id = row[0]
    frame_num = int(row[1])
    lm = {}
    # Each landmark has 5 fields: x,y,z,visibility,velocity
    # Start at column index 2
    idx = 2
    for name in lm_names:
        x = float(row[idx]); y = float(row[idx+1]); z = float(row[idx+2]); vis = float(row[idx+3])
        # velocity at idx+4, not used for angle calc here
        lm[name] = (x, y, z, vis)
        idx += 5
    return video_id, frame_num, lm


def compute_frame_features(lm):
    # Key points
    ls = lm['LEFT_SHOULDER']; rs = lm['RIGHT_SHOULDER']
    le = lm['LEFT_ELBOW']; re = lm['RIGHT_ELBOW']
    lw = lm['LEFT_WRIST']; rw = lm['RIGHT_WRIST']
    lh = lm['LEFT_HIP']; rh = lm['RIGHT_HIP']
    lk = lm['LEFT_KNEE']; rk = lm['RIGHT_KNEE']
    la = lm['LEFT_ANKLE']; ra = lm['RIGHT_ANKLE']

    shoulder_mid = ((ls[0]+rs[0])/2, (ls[1]+rs[1])/2, (ls[2]+rs[2])/2)
    hip_mid = ((lh[0]+rh[0])/2, (lh[1]+rh[1])/2, (lh[2]+rh[2])/2)
    knee_mid = ((lk[0]+rk[0])/2, (lk[1]+rk[1])/2, (lk[2]+rk[2])/2)

    elbow_l = angle(ls, le, lw)
    elbow_r = angle(rs, re, rw)
    # mirrored mean: if one is 0 (missing/degenerate), use the other; else mean
    if elbow_l == 0.0 and elbow_r != 0.0:
        elbow_m = elbow_r
    elif elbow_r == 0.0 and elbow_l != 0.0:
        elbow_m = elbow_l
    else:
        elbow_m = (elbow_l + elbow_r) / 2.0

    knee_l = angle(lh, lk, la)
    knee_r = angle(rh, rk, ra)
    if knee_l == 0.0 and knee_r != 0.0:
        knee_m = knee_r
    elif knee_r == 0.0 and knee_l != 0.0:
        knee_m = knee_l
    else:
        knee_m = (knee_l + knee_r) / 2.0

    hip_ang = angle(shoulder_mid, hip_mid, knee_mid)
    torso_ang = torso_angle_to_horizontal(shoulder_mid, hip_mid)

    return {
        'elbow_angle_left': elbow_l,
        'elbow_angle_right': elbow_r,
        'elbow_angle_mirrored': elbow_m,
        'knee_angle_left': knee_l,
        'knee_angle_right': knee_r,
        'knee_angle_mirrored': knee_m,
        'hip_angle_deg': hip_ang,
        'torso_angle_deg': torso_ang,
    }


def write_derived():
    ensure_csv_header(DERIVED_CSV, DERIVED_HEADER)

    # Read normalized landmarks grouped by video_id
    by_video = defaultdict(list)
    with open(NORM_CSV, 'r', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        # Infer landmark names order from header
        lm_names = []
        # After video_id, frame_number, the pattern repeats per landmark
        # Header entries look like LEFT_SHOULDER_x, LEFT_SHOULDER_y, ...
        i = 2
        while i < len(header):
            name = header[i].rsplit('_', 1)[0]  # remove _x
            lm_names.append(name)
            i += 5
        for row in reader:
            if not row:
                continue
            vid, frame_num, lm = parse_norm_row(row, lm_names)
            by_video[vid].append((frame_num, lm))

    # Sort frames per video
    for vid in by_video:
        by_video[vid].sort(key=lambda x: x[0])

    # Compute angles and velocities, write out
    with open(DERIVED_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        for vid, frames in by_video.items():
            prev = None
            for frame_num, lm in frames:
                feats = compute_frame_features(lm)
                # angle velocities
                if prev is None:
                    vel = {
                        'elbow_angle_left_velocity': 0.0,
                        'elbow_angle_right_velocity': 0.0,
                        'knee_angle_left_velocity': 0.0,
                        'knee_angle_right_velocity': 0.0,
                        'hip_angle_velocity': 0.0,
                        'torso_angle_velocity': 0.0,
                    }
                else:
                    vel = {
                        'elbow_angle_left_velocity': abs(feats['elbow_angle_left'] - prev['elbow_angle_left']),
                        'elbow_angle_right_velocity': abs(feats['elbow_angle_right'] - prev['elbow_angle_right']),
                        'knee_angle_left_velocity': abs(feats['knee_angle_left'] - prev['knee_angle_left']),
                        'knee_angle_right_velocity': abs(feats['knee_angle_right'] - prev['knee_angle_right']),
                        'hip_angle_velocity': abs(feats['hip_angle_deg'] - prev['hip_angle_deg']),
                        'torso_angle_velocity': abs(feats['torso_angle_deg'] - prev['torso_angle_deg']),
                    }
                row = [vid, frame_num,
                    feats['elbow_angle_left'], feats['elbow_angle_right'], feats['elbow_angle_mirrored'],
                    feats['knee_angle_left'], feats['knee_angle_right'], feats['knee_angle_mirrored'],
                    feats['hip_angle_deg'], feats['torso_angle_deg'],
                    vel['elbow_angle_left_velocity'], vel['elbow_angle_right_velocity'],
                    vel['knee_angle_left_velocity'], vel['knee_angle_right_velocity'],
                    vel['hip_angle_velocity'], vel['torso_angle_velocity']]
                writer.writerow(row)
                prev = feats


def write_combined():
    # Read normalized
    with open(NORM_CSV, 'r', newline='') as f_norm, open(DERIVED_CSV, 'r', newline='') as f_der, open(COMBINED_CSV, 'w', newline='') as f_out:
        norm_reader = csv.reader(f_norm); norm_header = next(norm_reader)
        der_reader = csv.reader(f_der); der_header = next(der_reader)
        out_writer = csv.writer(f_out)

        # Combined header: normalized header + derived header minus duplicated keys (video_id, frame_number)
        combined_header = norm_header + der_header[2:]
        out_writer.writerow(combined_header)

        # Build index of derived rows per (video_id, frame_number)
        der_map = defaultdict(list)
        for row in der_reader:
            if not row:
                continue
            key = (row[0], row[1])
            der_map[key] = row

        # Iterate normalized rows, append matching derived features
        for nrow in norm_reader:
            key = (nrow[0], nrow[1])
            drow = der_map.get(key)
            if drow is None:
                # If missing derived, still write normalized with zeros for derived section
                zeros = [0.0] * (len(der_header) - 2)
                out_writer.writerow(nrow + zeros)
            else:
                out_writer.writerow(nrow + drow[2:])


def main():
    print('Derived Feature Generator:')
    # Ensure derived header exists
    ensure_csv_header(DERIVED_CSV, DERIVED_HEADER)

    # Create/append derived features
    write_derived()
    print(f'Derived features written to {DERIVED_CSV}')

    # Combine normalized + derived
    write_combined()
    print(f'Combined dataset written to {COMBINED_CSV}')


if __name__ == '__main__':
    main()
