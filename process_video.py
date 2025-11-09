# process_video.py
import cv2, os, time, csv
from preprocess import preprocess_frame, get_foreground_mask
from features import SimpleTracker, find_largest_contour, detect_step_events, compute_gait_features

def process_video_file(video_path, output_csv='../data/features_labels.csv', scale_cm_per_px=0.26, label='unknown'):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: cannot open video:", video_path)
        return
    bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False)
    tracker = SimpleTracker(maxlen=2000)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_proc, blur = preprocess_frame(frame, width=640)
        fg = get_foreground_mask(bg, blur)
        cont = find_largest_contour(fg)
        t = time.time()
        tracker.update(cont, t, frame=None)
    cap.release()
    events = detect_step_events(list(tracker.centroids), list(tracker.timestamps))
    feats = compute_gait_features(events, scale_cm_per_px=scale_cm_per_px)
    if feats:
        row = {
            'video': os.path.basename(video_path),
            'mean_step_length_cm': feats['mean_step_length_cm'],
            'std_step_length_cm': feats['std_step_length_cm'],
            'mean_stride_time_s': feats['mean_stride_time_s'],
            'cadence_spm': feats['cadence_spm'],
            'label': label
        }
        file_exists = os.path.exists(output_csv)
        with open(output_csv, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        print("Appended features to", output_csv)
    else:
        print("No features extracted. Try a different video or adjust parameters.")

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python process_video.py path_to_video [label]")
        sys.exit(0)
    video = sys.argv[1]
    lab = sys.argv[2] if len(sys.argv)>2 else 'unknown'
    process_video_file(video, label=lab)
