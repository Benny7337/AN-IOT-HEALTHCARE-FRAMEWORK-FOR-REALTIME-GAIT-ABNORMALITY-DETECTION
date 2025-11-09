# preprocess.py
import cv2

def preprocess_frame(frame, width=640):
    h, w = frame.shape[:2]
    scale = width / w
    frame_resized = cv2.resize(frame, (width, int(h*scale)))
    gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    return frame_resized, blur

def get_foreground_mask(bg_subtractor, gray_blur):
    fg = bg_subtractor.apply(gray_blur)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    _, fg = cv2.threshold(fg, 127, 255, cv2.THRESH_BINARY)
    return fg
