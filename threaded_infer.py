# threaded_infer.py
import threading, time, os, joblib, sys
import cv2
from preprocess import preprocess_frame, get_foreground_mask
from features import SimpleTracker, find_largest_contour, detect_step_events, compute_gait_features

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'output', 'gait_model.pkl')

class CameraReader:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.lock = threading.Lock()
        self.stopped = False
        self.frame = None
        self.ret = False
        t = threading.Thread(target=self.update, daemon=True)
        t.start()

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame
            if not ret:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ret, self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()

def load_model(p=MODEL_PATH):
    if not os.path.exists(p):
        print("Model not found:", p); return None
    return joblib.load(p)

def main(src=0, skip_frames=1, width=480, scale_cm_per_px=0.26):
    model = load_model()
    if model is None:
        return
    reader = CameraReader(src)
    bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
    tracker = SimpleTracker(maxlen=2000)
    frame_count = 0
    print("Press q in window to quit.")
    while True:
        ret, frame = reader.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue
        frame_count += 1
        # process only every skip_frames
        if (frame_count % skip_frames) != 0:
            # still show raw frame quickly
            cv2.imshow('Inference (fast)', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        frame_proc, blur = preprocess_frame(frame, width=width)
        fg = get_foreground_mask(bg, blur)
        cont = find_largest_contour(fg)
        t = time.time()
        tracker.update(cont, t, frame=frame_proc)
        events = detect_step_events(list(tracker.centroids), list(tracker.timestamps))
        feats = compute_gait_features(events, scale_cm_per_px=scale_cm_per_px)
        if feats:
            feat_vec = [feats.get('mean_step_length_cm',0),
                        feats.get('std_step_length_cm',0),
                        feats.get('mean_stride_time_s',0),
                        feats.get('cadence_spm',0)]
            try:
                pred = model.predict([feat_vec])[0]
            except Exception as e:
                pred = "err"
            txt = f"Pred:{pred} Step:{feat_vec[0]:.1f}cm Cad:{feat_vec[3]:.0f}"
            cv2.putText(frame_proc, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        cv2.imshow('Inference (fast)', frame_proc)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    reader.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    src = 0
    skip = 2   # process every 2nd frame
    w = 480
    main(src=src, skip_frames=skip, width=w)
