# infer.py
"""
Live inference / video inference for gait features using a saved model.

Usage (from project root):
  # use webcam
  python .\src\infer.py

  # or run on a video file
  python .\src\infer.py .\data\videos\walk1.mp4

Notes:
- Expects a trained model at ../output/gait_model.pkl (relative to this file).
- Uses functions from preprocess.py and features.py in the same src folder.
"""
import os
import sys
import time
import joblib
import cv2

# local imports (these are your other src files)
from preprocess import preprocess_frame, get_foreground_mask
from features import SimpleTracker, find_largest_contour, detect_step_events, compute_gait_features

# Paths (model expected at project_root/output/gait_model.pkl)
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'output', 'gait_model.pkl')

def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        print("Model not found at:", path)
        print("Train a model first by running: python .\\src\\train_model.py")
        return None
    model = joblib.load(path)
    print("Loaded model from:", path)
    return model

def run_inference(source=0, scale_cm_per_px=0.26):
    """
    source: camera index (0) or video file path (string)
    scale_cm_per_px: pixel-to-cm calibration factor (change if you calibrated differently)
    """
    model = load_model()
    if model is None:
        return

    # Video source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Error: cannot open video source:", source)
        return

    # Background subtractor and tracker
    bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False)
    tracker = SimpleTracker(maxlen=2000)

    print("Starting inference. Press 'q' in the video window to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            # end of video file or camera failure
            break

        frame_proc, blur = preprocess_frame(frame, width=640)
        fg = get_foreground_mask(bg, blur)
        cont = find_largest_contour(fg)
        t = time.time()
        tracker.update(cont, t, frame=frame_proc)

        # detect events & compute features from the collected centroids
        events = detect_step_events(list(tracker.centroids), list(tracker.timestamps))
        feats = compute_gait_features(events, scale_cm_per_px=scale_cm_per_px)

        # display features + model prediction if available
        if feats:
            feat_vec = [feats.get('mean_step_length_cm', 0.0),
                        feats.get('std_step_length_cm', 0.0),
                        feats.get('mean_stride_time_s', 0.0),
                        feats.get('cadence_spm', 0.0)]
            try:
                pred = model.predict([feat_vec])[0]
            except Exception as e:
                pred = f"model_error:{e}"
            # Render text summary
            txt = f"Pred: {pred} | StepLen:{feat_vec[0]:.1f}cm Cad:{feat_vec[3]:.1f}"
            cv2.putText(frame_proc, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        # show intermediate mask in smaller window (optional)
        # cv2.imshow('FG Mask', fg)

        cv2.imshow('Inference - press q to quit', frame_proc)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Inference finished.")

def print_usage():
    print("Usage:")
    print("  python .\\src\\infer.py            # webcam")
    print("  python .\\src\\infer.py path/to/video.mp4  # run on video file")

if __name__ == "__main__":
    # optional command-line argument: video file path
    if len(sys.argv) == 1:
        # no args -> webcam
        run_inference(source=0)
    elif len(sys.argv) == 2:
        src_arg = sys.argv[1]
        # if path exists, use it; otherwise try to parse as integer camera index
        if os.path.exists(src_arg):
            run_inference(source=src_arg)
        else:
            try:
                cam_idx = int(src_arg)
                run_inference(source=cam_idx)
            except ValueError:
                print("Error: argument must be a valid file path or camera index.")
                print_usage()
    else:
        print_usage()
