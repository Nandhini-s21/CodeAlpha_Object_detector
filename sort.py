"""
SORT: Simple Online and Realtime Tracking
==========================================
Original paper: https://arxiv.org/abs/1602.00763
Author: Alex Bewley
Adapted: standalone free version (no filterpy dependency)

Algorithm:
- Kalman Filter predicts object position between frames
- Hungarian Algorithm matches detections to existing tracks
- Tracks are created/deleted based on hit/miss thresholds
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# ─────────────────────────────────────────────
# KALMAN FILTER (built-in, no filterpy needed)
# ─────────────────────────────────────────────
class KalmanBoxTracker:
    """
    Tracks a single bounding box using a Kalman Filter.
    State: [x_center, y_center, width, height, vx, vy, vw, vh]
    """
    count = 0

    def __init__(self, bbox):
        # State transition matrix (constant velocity model)
        self.F = np.array([
            [1,0,0,0,1,0,0,0],
            [0,1,0,0,0,1,0,0],
            [0,0,1,0,0,0,1,0],
            [0,0,0,1,0,0,0,1],
            [0,0,0,0,1,0,0,0],
            [0,0,0,0,0,1,0,0],
            [0,0,0,0,0,0,1,0],
            [0,0,0,0,0,0,0,1],
        ], dtype=float)

        # Measurement matrix (we only observe x,y,w,h)
        self.H = np.array([
            [1,0,0,0,0,0,0,0],
            [0,1,0,0,0,0,0,0],
            [0,0,1,0,0,0,0,0],
            [0,0,0,1,0,0,0,0],
        ], dtype=float)

        # Process noise covariance
        self.Q = np.eye(8, dtype=float)
        self.Q[4:, 4:] *= 0.01

        # Measurement noise covariance
        self.R = np.eye(4, dtype=float)
        self.R[2:, 2:] *= 10.0

        # State covariance
        self.P = np.eye(8, dtype=float)
        self.P[4:, 4:] *= 1000.0
        self.P *= 10.0

        # Initial state
        self.x = np.zeros((8, 1), dtype=float)
        self.x[:4] = self._bbox_to_state(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def _bbox_to_state(self, bbox):
        """Convert [x1,y1,x2,y2] to [cx,cy,w,h]"""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        cx = bbox[0] + w / 2
        cy = bbox[1] + h / 2
        return np.array([[cx], [cy], [w], [h]], dtype=float)

    def _state_to_bbox(self):
        """Convert [cx,cy,w,h] back to [x1,y1,x2,y2]"""
        cx, cy, w, h = self.x[:4].flatten()
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return np.array([x1, y1, x2, y2])

    def predict(self):
        """Kalman predict step"""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self._state_to_bbox())
        return self.history[-1]

    def update(self, bbox):
        """Kalman update step with new measurement"""
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1

        z = self._bbox_to_state(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def get_state(self):
        return self._state_to_bbox()


# ─────────────────────────────────────────────
# IOU HELPER
# ─────────────────────────────────────────────
def iou_batch(bb_test, bb_gt):
    """
    Compute IOU between two sets of boxes.
    bb_test: (N, 4), bb_gt: (M, 4)
    Returns: (N, M) IOU matrix
    """
    bb_gt = np.expand_dims(bb_gt, 0)   # (1, M, 4)
    bb_test = np.expand_dims(bb_test, 1)  # (N, 1, 4)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt   = (bb_gt[...,  2] - bb_gt[...,  0]) * (bb_gt[...,  3] - bb_gt[...,  1])

    iou = inter / (area_test + area_gt - inter + 1e-6)
    return iou


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Hungarian algorithm to match detections to existing trackers.
    Returns: (matches, unmatched_detections, unmatched_trackers)
    """
    if len(trackers) == 0:
        return (np.empty((0, 2), dtype=int),
                np.arange(len(detections)),
                np.empty((0,), dtype=int))

    iou_matrix = iou_batch(detections, trackers)
    if min(iou_matrix.shape) > 0:
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        matched_indices = np.column_stack([row_ind, col_ind])
    else:
        matched_indices = np.empty((0, 2), dtype=int)

    unmatched_detections = [d for d in range(len(detections))
                            if d not in matched_indices[:, 0]]
    unmatched_trackers   = [t for t in range(len(trackers))
                            if t not in matched_indices[:, 1]]

    # Filter low-IOU matches
    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    matches = np.concatenate(matches, axis=0) if matches else np.empty((0, 2), dtype=int)
    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


# ─────────────────────────────────────────────
# SORT TRACKER
# ─────────────────────────────────────────────
class Sort:
    """
    SORT: Simple Online and Realtime Tracking

    Parameters:
        max_age   : Max frames to keep a track without detection
        min_hits  : Min detections before a track is confirmed
        iou_threshold: IOU threshold for matching detections to tracks
    """
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0  # Reset IDs each session

    def update(self, dets=np.empty((0, 5))):
        """
        Update tracker with new detections.

        Input:  dets = [[x1,y1,x2,y2,score], ...]  (N x 5 numpy array)
        Output: [[x1,y1,x2,y2,track_id], ...]       (M x 5 numpy array)
        """
        self.frame_count += 1

        # Predict new locations for existing trackers
        trks = np.zeros((len(self.trackers), 4))
        to_del = []
        for i, trk in enumerate(self.trackers):
            pos = trk.predict()
            trks[i] = pos
            if np.any(np.isnan(pos)):
                to_del.append(i)

        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for i in reversed(to_del):
            self.trackers.pop(i)

        # Match detections to trackers
        det_boxes = dets[:, :4] if len(dets) > 0 else np.empty((0, 4))
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            det_boxes, trks, self.iou_threshold
        )

        # Update matched trackers
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :4])

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[i, :4]))

        # Collect results and remove dead tracks
        results = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            i -= 1
            d = trk.get_state()
            if (trk.time_since_update <= self.max_age and
                    (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits)):
                results.append(np.concatenate([d, [trk.id + 1]]).reshape(1, -1))
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        return np.concatenate(results, axis=0) if results else np.empty((0, 5))
