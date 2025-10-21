import cv2
import numpy as np
import math
import csv
import time
from datetime import datetime


class SimpleTracker:
    """Minimal centroid tracker with entry/exit timestamps."""
    def __init__(self, max_disappeared=40, max_distance=60):
        self.next_id = 0
        self.centroids = {}    # id -> (x,y)
        self.bboxes = {}       # id -> (x,y,w,h)
        self.disappeared = {}  # id -> frames disappeared
        self.entry_time = {}   # id -> datetime
        self.exit_time = {}    # id -> datetime
        self.total_time = {}   # id -> seconds
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, bbox):
        oid = self.next_id
        self.next_id += 1
        self.centroids[oid] = centroid
        self.bboxes[oid] = bbox
        self.disappeared[oid] = 0
        self.entry_time[oid] = datetime.now()
        return oid

    def deregister(self, oid):
        # record exit and total time
        self.exit_time[oid] = datetime.now()
        self.total_time[oid] = (self.exit_time[oid] - self.entry_time[oid]).total_seconds()
        del self.centroids[oid]
        del self.bboxes[oid]
        del self.disappeared[oid]

    def update(self, rects):
        # rects: list of (x,y,w,h)
        if len(rects) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.centroids, self.bboxes

        input_centroids = []
        for (x, y, w, h) in rects:
            input_centroids.append((int(x + w/2), int(y + h/2)))

        if len(self.centroids) == 0:
            for i, c in enumerate(input_centroids):
                self.register(c, rects[i])
            return self.centroids, self.bboxes

        object_ids = list(self.centroids.keys())
        object_centroids = list(self.centroids.values())

        D = np.zeros((len(object_centroids), len(input_centroids)), dtype=float)
        for i, oc in enumerate(object_centroids):
            for j, ic in enumerate(input_centroids):
                D[i, j] = math.hypot(oc[0]-ic[0], oc[1]-ic[1])

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()
        for (r, c) in zip(rows, cols):
            if r in used_rows or c in used_cols:
                continue
            if D[r, c] > self.max_distance:
                continue
            oid = object_ids[r]
            self.centroids[oid] = input_centroids[c]
            self.bboxes[oid] = rects[c]
            self.disappeared[oid] = 0
            used_rows.add(r)
            used_cols.add(c)

        unused_rows = set(range(0, D.shape[0])) - used_rows
        unused_cols = set(range(0, D.shape[1])) - used_cols

        for r in unused_rows:
            oid = object_ids[r]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self.deregister(oid)

        for c in unused_cols:
            self.register(input_centroids[c], rects[c])

        return self.centroids, self.bboxes


def save_log(tracker, path='people_log.csv'):
    ids = set(tracker.entry_time.keys()) | set(tracker.total_time.keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'entry', 'exit', 'total_seconds'])
        for oid in sorted(ids):
            entry = tracker.entry_time.get(oid)
            exit_ = tracker.exit_time.get(oid)
            total = tracker.total_time.get(oid, '')
            w.writerow([oid, entry.isoformat() if entry else '', exit_.isoformat() if exit_ else '', total])


def save_snapshot(tracker, path='people_log.csv'):
    """Write current state: for active IDs include current elapsed time (real-time snapshot)."""
    ids = set(tracker.entry_time.keys()) | set(tracker.total_time.keys())
    now = datetime.now()
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'entry', 'exit', 'total_seconds_snapshot'])
        for oid in sorted(ids):
            entry = tracker.entry_time.get(oid)
            exit_ = tracker.exit_time.get(oid)
            if oid in tracker.total_time:
                total = tracker.total_time.get(oid)
            elif entry:
                total = (now - entry).total_seconds()
            else:
                total = ''
            w.writerow([oid, entry.isoformat() if entry else '', exit_.isoformat() if exit_ else '', total])




def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("ไม่สามารถเปิดกล้องได้ (ตรวจสอบพอร์ต/ไดรเวอร์)")

    backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)
    tracker = SimpleTracker(max_disappeared=40, max_distance=60)
    SAVE_INTERVAL = 5.0  # seconds between periodic CSV snapshots
    last_save = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        fg = backSub.apply(frame)

        _, th = cv2.threshold(fg, 244, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rects = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 1500:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            rects.append((x, y, w, h))

        objs, bboxes = tracker.update(rects)

        for oid, bbox in bboxes.items():
            x, y, w, h = bbox
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 200, 0), 2)
            label = f"ID {oid}"
            if oid in tracker.entry_time and oid not in tracker.total_time:
                sec = int((datetime.now() - tracker.entry_time[oid]).total_seconds())
                label += f" {sec}s"
            elif oid in tracker.total_time:
                label += f" {int(tracker.total_time[oid])}s"
            cv2.putText(frame, label, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,0), 1)

        cv2.putText(frame, f"Count: {len(objs)}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
        cv2.imshow("People simple counter", frame)

        # periodic snapshot save
        now_ts = time.time()
        if now_ts - last_save >= SAVE_INTERVAL:
            try:
                save_snapshot(tracker)
                # optional console feedback
                print(f"Snapshot saved to people_log.csv ({datetime.now().isoformat()})")
            except Exception as e:
                print(f"Failed to save snapshot: {e}")
            last_save = now_ts

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    save_log(tracker)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()