import cv2
import numpy as np
from collections import deque

# --------------------------- Helper functions ---------------------------

def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def gaussian_blur(img, kernel=5):
    return cv2.GaussianBlur(img, (kernel, kernel), 0)


def canny(img, low_threshold=50, high_threshold=150):
    return cv2.Canny(img, low_threshold, high_threshold)


def region_of_interest(img, vertices):
    mask = np.zeros_like(img)                    
    if len(img.shape) > 2:
        channel_count = img.shape[2]
        ignore_mask_color = (255,) * channel_count
    else:
        ignore_mask_color = 255
    cv2.fillPoly(mask, vertices, ignore_mask_color)
    masked = cv2.bitwise_and(img, mask)
    return masked


def draw_lines(img, lines, color=(0, 255, 0), thickness=10):
    if lines is None:
        return
    for line in lines:
        for x1, y1, x2, y2 in line:
            cv2.line(img, (x1, y1), (x2, y2), color, thickness)


def slope_intercept(line):
    x1, y1, x2, y2 = line
    if x2 - x1 == 0:
        return None
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return slope, intercept


def average_lane_lines(lines, img_height):
    left_slopes, left_intercepts = [], []
    right_slopes, right_intercepts = [], []

    for line in lines:
        for x1, y1, x2, y2 in line:
            res = slope_intercept((x1, y1, x2, y2))
            if res is None:
                continue
            slope, intercept = res
            if abs(slope) < 0.5:
                continue
            if slope < 0:
                left_slopes.append(slope)
                left_intercepts.append(intercept)
            else:
                right_slopes.append(slope)
                right_intercepts.append(intercept)

    lanes = []
    min_y = int(img_height * 0.6)
    max_y = img_height

    if left_slopes:
        left_slope = np.mean(left_slopes)
        left_intercept = np.mean(left_intercepts)
        x1 = int((min_y - left_intercept) / left_slope)
        x2 = int((max_y - left_intercept) / left_slope)
        lanes.append([[x1, min_y, x2, max_y]])

    if right_slopes:
        right_slope = np.mean(right_slopes)
        right_intercept = np.mean(right_intercepts)
        x1 = int((min_y - right_intercept) / right_slope)
        x2 = int((max_y - right_intercept) / right_slope)
        lanes.append([[x1, min_y, x2, max_y]])

    return lanes

# --------------------------- Lane Detector Class ---------------------------

class LaneDetector:
    def __init__(self, smooth_factor=8):
        self.left_lines = deque(maxlen=smooth_factor)
        self.right_lines = deque(maxlen=smooth_factor)

    def process(self, frame):
        h, w = frame.shape[:2]
        gray = grayscale(frame)
        blur = gaussian_blur(gray, kernel=5)
        edges = canny(blur, 50, 150)

        bottom_left = (int(w * 0.1), h)
        bottom_right = (int(w * 0.9), h)
        top_left = (int(w * 0.4), int(h * 0.6))
        top_right = (int(w * 0.6), int(h * 0.6))
        vertices = np.array([[bottom_left, top_left, top_right, bottom_right]], dtype=np.int32)
        masked = region_of_interest(edges, vertices)

        lines = cv2.HoughLinesP(masked, rho=1, theta=np.pi / 180, threshold=30,
                                minLineLength=40, maxLineGap=150)

        lane_lines = average_lane_lines(lines if lines is not None else [], h)

        if lane_lines:
            if len(lane_lines) == 1:
                x1, y1, x2, y2 = lane_lines[0][0]
                cx = (x1 + x2) / 2
                if cx < w / 2:
                    self.left_lines.append(lane_lines[0][0])
                else:
                    self.right_lines.append(lane_lines[0][0])
            else:
                for ln in lane_lines:
                    x1, y1, x2, y2 = ln[0]
                    cx = (x1 + x2) / 2
                    if cx < w / 2:
                        self.left_lines.append(ln[0])
                    else:
                        self.right_lines.append(ln[0])

        left_avg = self._average_deque(self.left_lines)
        right_avg = self._average_deque(self.right_lines)

        line_img = np.zeros_like(frame)
        if left_avg is not None:
            draw_lines(line_img, [[left_avg]])
        if right_avg is not None:
            draw_lines(line_img, [[right_avg]])

        overlay = cv2.addWeighted(frame, 0.8, line_img, 1.0, 0)
        guidance = self._draw_guidance(overlay, left_avg, right_avg)

        return guidance

    def _average_deque(self, dq):
        if not dq:
            return None
        x1s, y1s, x2s, y2s = zip(*dq)
        return [int(np.mean(x1s)), int(np.mean(y1s)), int(np.mean(x2s)), int(np.mean(y2s))]

    def _draw_guidance(self, img, left, right):
        h, w = img.shape[:2]
        center_x = w // 2
        if left is not None and right is not None:
            _, _, lx2, ly2 = left
            _, _, rx2, ry2 = right
            lane_center = int((lx2 + rx2) / 2)
            cv2.line(img, (lane_center, h), (lane_center, int(h * 0.6)), (255, 0, 0), 3)
            cv2.line(img, (center_x, h), (center_x, int(h * 0.6)), (0, 0, 255), 2)
            offset = center_x - lane_center
            text = f"Offset: {offset}px"
            cv2.putText(img, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        return img

# --------------------------- Main ---------------------------

if __name__ == '__main__':
    # 🔹 Change this path to your own video file
    video_path = input("Enter your video path: ")   # example: "C:/Users/You/Videos/test.mp4"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Error: cannot open video:", video_path)
        exit()

    detector = LaneDetector(smooth_factor=8)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        result = detector.process(frame)
        cv2.imshow("Lane Detection - FLAMER", result)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
