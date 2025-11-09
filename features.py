# features.py
import cv2
import numpy as np
from collections import deque

def find_largest_contour(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < 500:
        return None
    return largest

class SimpleTracker:
    def __init__(self, maxlen=2000):
        self.centroids = deque(maxlen=maxlen)
        self.timestamps = deque(maxlen=maxlen)

    def update(self, contour, timestamp, frame=None):
        if contour is None:
            return None
        x, y, w, h = cv2.boundingRect(contour)
        cx = x + w//2
        cy = y + h//2
        self.centroids.append((cx, cy))
        self.timestamps.append(timestamp)
        if frame is not None:
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.circle(frame, (cx, cy), 3, (0,0,255), -1)
        return (cx, cy)

def detect_step_events(centroids, timestamps, threshold_px=15):
    events = []
    if len(centroids) < 3:
        return events
    xs = [c[0] for c in centroids]
    for i in range(1, len(xs)-1):
        if xs[i] < xs[i-1] and xs[i] < xs[i+1] and abs(xs[i+1]-xs[i-1]) > threshold_px:
            events.append((i, timestamps[i], xs[i]))
    return events

def compute_gait_features(events, scale_cm_per_px=0.26):
    if len(events) < 2:
        return {}
    xs = [e[2] for e in events]
    times = [e[1] for e in events]
    step_lengths_px = [abs(xs[i+1] - xs[i]) for i in range(len(xs)-1)]
    step_lengths_cm = [s * scale_cm_per_px for s in step_lengths_px]
    stride_times = [times[i+1] - times[i] for i in range(len(times)-1)]
    feats = {
        'mean_step_length_cm': float(np.mean(step_lengths_cm)) if step_lengths_cm else 0.0,
        'std_step_length_cm': float(np.std(step_lengths_cm)) if step_lengths_cm else 0.0,
        'mean_stride_time_s': float(np.mean(stride_times)) if stride_times else 0.0,
        'cadence_spm': float((len(events) * 60) / (times[-1] - times[0])) if (times[-1]-times[0])>0 else 0.0
    }
    return feats
