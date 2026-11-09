"""
Pose sequence utilities: bbox helpers + a greedy multi-object person tracker.

Mục đích:
    - Gộp các detection của *nhiều người* trong cùng frame thành các track
      có identity ổn định qua thời gian (IoU + centroid greedy association).
    - Chọn "main track" (người chính) một cách bền vững, KHÔNG theo kiểu
      "bbox lớn nhất" vì đó chính là nguyên nhân gây identity switch.

Units: tất cả bbox / keypoint đều dùng **pixel** (x1, y1, x2, y2).
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


__all__ = [
    "Track",
    "PersonTracker",
    "bbox_iou",
    "bbox_ios",
    "nms_detections",
    "bbox_centroid",
    "bbox_area",
    "bbox_from_keypoints",
    "detect_outliers",
    "interpolate_outliers",
    "fix_outliers",
]


# Kiểu alias cho bbox xyxy nhận được từ tuple, list hoặc np.ndarray
BBoxLike = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _as_bbox(bbox: BBoxLike) -> np.ndarray:
    """Chuẩn hóa input về np.ndarray float32 có shape (4,).

    Raises:
        ValueError: nếu không đủ đúng 4 giá trị.
    """
    arr = np.asarray(bbox, dtype=np.float32).reshape(-1)
    if arr.size != 4:
        raise ValueError(f"bbox must contain exactly 4 values (x1, y1, x2, y2), got {arr.size}")
    return arr


def _as_keypoints(keypoints: Optional[Any]) -> np.ndarray:
    """Chuẩn hóa keypoints về np.ndarray float32 shape (n_kp, 3) = [x, y, conf]."""
    if keypoints is None:
        return np.zeros((0, 3), dtype=np.float32)

    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"keypoints must be (n_kp, 3), got {arr.shape}")

    if arr.shape[1] == 2:
        # Thiếu cột confidence -> coi như toàn bộ điểm đều tin cậy
        arr = np.concatenate([arr, np.ones((arr.shape[0], 1), dtype=np.float32)], axis=1)
    elif arr.shape[1] > 3:
        # Bỏ các cột thừa (ví dụ z của MediaPipe), giữ [x, y, conf]
        arr = arr[:, :3]

    return arr


def bbox_area(bbox: BBoxLike) -> float:
    """Diện tích của bbox xyxy (kết quả luôn >= 0).

    Args:
        bbox: (x1, y1, x2, y2).
    Returns:
        float: diện tích, 0 nếu bbox suy biến (x2 <= x1 hoặc y2 <= y1).
    """
    b = _as_bbox(bbox)
    w = max(0.0, float(b[2]) - float(b[0]))
    h = max(0.0, float(b[3]) - float(b[1]))
    return w * h


def bbox_centroid(bbox: BBoxLike) -> np.ndarray:
    """Tâm của bbox xyxy.

    Args:
        bbox: (x1, y1, x2, y2).
    Returns:
        np.ndarray shape (2,) = [cx, cy].
    """
    b = _as_bbox(bbox)
    return np.array(
        [(float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0],
        dtype=np.float32,
    )


def bbox_iou(a: BBoxLike, b: BBoxLike) -> float:
    """Intersection over Union của 2 bbox xyxy.

    Args:
        a: bbox (x1, y1, x2, y2).
        b: bbox (x1, y1, x2, y2).
    Returns:
        float: IoU trong khoảng [0, 1]. Trả về 0.0 nếu một trong hai bbox
        có diện tích bằng 0 (không giao nhau theo diện tích).
    """
    ba = _as_bbox(a)
    bb = _as_bbox(b)

    area_a = bbox_area(ba)
    area_b = bbox_area(bb)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0

    # Vùng giao
    ix1 = max(float(ba[0]), float(bb[0]))
    iy1 = max(float(ba[1]), float(bb[1]))
    ix2 = min(float(ba[2]), float(bb[2]))
    iy2 = min(float(ba[3]), float(bb[3]))

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0

    return float(inter / union)


def bbox_ios(a: BBoxLike, b: BBoxLike) -> float:
    """Intersection over Smaller Area của 2 bbox xyxy.

    Dùng để phát hiện một bbox nằm lọt bên trong hoặc trùng phần lớn
    với bbox khác (ví dụ: phát hiện toàn thân và nửa thân cùng 1 người).
    """
    ba = _as_bbox(a)
    bb = _as_bbox(b)
    area_a = bbox_area(ba)
    area_b = bbox_area(bb)
    min_area = min(area_a, area_b)
    if min_area <= 0.0:
        return 0.0

    ix1 = max(float(ba[0]), float(bb[0]))
    iy1 = max(float(ba[1]), float(bb[1]))
    ix2 = min(float(ba[2]), float(bb[2]))
    iy2 = min(float(ba[3]), float(bb[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    return float((iw * ih) / min_area)


def nms_detections(
    dets: List[Dict[str, Any]],
    iou_thresh: float = 0.3,
    ios_thresh: float = 0.65,
    dist_thresh: float = 25.0,
) -> List[Dict[str, Any]]:
    """Non-Maximum Suppression đa tiêu chí (IoU, IoS, khoảng cách centroid).

    Dùng để loại bỏ các detection trùng lặp khi chạy đa góc xoay (Rotation TTA).
    """
    if not dets:
        return []

    sorted_dets = sorted(dets, key=lambda d: float(d.get("score", 0.0)), reverse=True)
    kept: List[Dict[str, Any]] = []

    for d in sorted_dets:
        box = _as_bbox(d["bbox"])
        cent = d.get("centroid")
        if cent is None:
            cent = bbox_centroid(box)
        else:
            cent = np.asarray(cent, dtype=np.float32)

        overlap = False
        for k in kept:
            k_box = _as_bbox(k["bbox"])
            k_cent = k.get("centroid")
            if k_cent is None:
                k_cent = bbox_centroid(k_box)
            else:
                k_cent = np.asarray(k_cent, dtype=np.float32)

            iou = bbox_iou(box, k_box)
            ios = bbox_ios(box, k_box)
            dist = float(np.linalg.norm(cent - k_cent))
            # Nếu cả 2 box đều là tư thế nằm sát sàn/đệm (cy > 175px, chiều cao box < 65px)
            # và cách nhau < 90px theo phương ngang -> 2 nửa cơ thể của cùng 1 người đang nằm ngang
            same_lying_body = (
                float(cent[1]) > 175.0
                and float(k_cent[1]) > 175.0
                and (float(box[3]) - float(box[1])) < 65.0
                and (float(k_box[3]) - float(k_box[1])) < 65.0
                and abs(float(cent[1]) - float(k_cent[1])) < 25.0
                and abs(float(cent[0]) - float(k_cent[0])) < 90.0
            )
            if iou >= iou_thresh or ios >= ios_thresh or dist < dist_thresh or same_lying_body:
                overlap = True
                break

        if not overlap:
            kept.append(d)

    return kept


def bbox_from_keypoints(kp: Any, conf_thresh: float = 0.3) -> np.ndarray:
    """Suy ra bbox xyxy từ mảng keypoints [x, y, conf].

    Chỉ dùng các điểm có `conf >= conf_thresh`. Nếu không có điểm nào đạt
    ngưỡng thì fallback sang bbox của **toàn bộ** điểm (thay vì trả về
    bbox rác), và nếu mảng rỗng thì trả về np.zeros(4).

    Args:
        kp: array shape (n_kp, 3) = [x, y, conf]. Cũng chấp nhận (n_kp, 2).
        conf_thresh: ngưỡng confidence tối thiểu để dùng điểm đó.
    Returns:
        np.ndarray shape (4,) = (x1, y1, x2, y2).
    """
    arr = _as_keypoints(kp)
    if arr.shape[0] == 0:
        return np.zeros(4, dtype=np.float32)

    xy = arr[:, :2]
    conf = arr[:, 2]
    valid = conf >= float(conf_thresh)

    pts = xy[valid]
    if pts.shape[0] == 0:
        # Không điểm nào đủ tin cậy -> dùng toàn bộ điểm làm fallback
        pts = xy

    x1 = float(np.min(pts[:, 0]))
    y1 = float(np.min(pts[:, 1]))
    x2 = float(np.max(pts[:, 0]))
    y2 = float(np.max(pts[:, 1]))

    return np.array([x1, y1, x2, y2], dtype=np.float32)


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """Một người được track qua các frame.

    Attributes:
        id: id duy nhất, tăng dần theo thời gian.
        bbox: (4,) xyxy.
        centroid: (2,) tâm bbox.
        keypoints: (n_kp, 3) = [x, y, conf] của frame gần nhất.
        hits: số frame liên tiếp (hoặc tổng) được match.
        misses: số frame liên tiếp bị mất detect.
        area: diện tích bbox hiện tại.
    """

    id: int
    bbox: np.ndarray        # (4,) xyxy
    centroid: np.ndarray    # (2,)
    keypoints: np.ndarray   # (n_kp, 3)
    hits: int = 1
    misses: int = 0
    area: float = 0.0
    matched_this_frame: bool = True  # True nếu track này được match với detection của frame hiện tại


# ---------------------------------------------------------------------------
# PersonTracker
# ---------------------------------------------------------------------------

class PersonTracker:
    """
    Greedy multi-object tracker cho pose keypoints (nhiều người trong 1 frame).

    State: list[Track], mỗi Track = {id, bbox, centroid, keypoints, hits, misses, area}.

    Nguyên tắc ghép track <-> detection:
        1. IoU(bbox_track, bbox_det) >= iou_thresh  -> ứng viên match.
        2. centroid distance <= centroid_thresh * frame_diag -> ứng viên match
           (dùng làm fallback khi bbox bị lệch mạnh, ví dụ người bị che).
        3. Ứng viên được sort theo match score giảm dần rồi ghép greedy 1-1
           (mỗi detection chỉ thuộc 1 track và ngược lại).

    Args:
        iou_thresh: ngưỡng IoU coi là cùng 1 người.
        centroid_thresh: ngưỡng khoảng cách centroid, tính theo % đường chéo frame.
        max_misses: số frame tối đa được giữ track khi không detect thấy.
        min_hits: số hits tối thiểu để một track được coi là "đủ tin cậy".
        frame_size: optional (w, h) của frame, dùng làm đường chéo tham chiếu.
    """

    def __init__(
        self,
        iou_thresh: float = 0.3,
        centroid_thresh: float = 0.25,
        max_misses: int = 30,
        min_hits: int = 2,
        frame_size: Optional[Tuple[float, float]] = None,
        exclusion_zones: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> None:
        self.iou_thresh = float(iou_thresh)
        self.centroid_thresh = float(centroid_thresh)
        self.max_misses = int(max_misses)
        self.min_hits = int(min_hits)
        self.frame_size = tuple(frame_size) if frame_size is not None else None
        self.exclusion_zones = list(exclusion_zones) if exclusion_zones is not None else None

        self._tracks: List[Track] = []
        self._next_id: int = 0
        # Ghi nhận các cặp track id từng xuất hiện đồng thời trong cùng frame
        self.coexisting_track_ids: Dict[int, Set[int]] = {}

    # -- properties ---------------------------------------------------------

    @property
    def tracks(self) -> List[Track]:
        """Danh sách track hiện tại (copy để tránh sửa ngoài ý muốn)."""
        return list(self._tracks)

    # -- helpers ------------------------------------------------------------

    def _resolve_frame_diag(self, frame_size: Optional[Tuple[float, float]]) -> Optional[float]:
        """Đường chéo frame = sqrt(w^2 + h^2), hoặc None nếu không biết kích thước."""
        fs = frame_size if frame_size is not None else self.frame_size
        if fs is None:
            return None
        w = float(fs[0])
        h = float(fs[1])
        diag = math.hypot(w, h)
        return diag if diag > 0 else None

    @staticmethod
    def _bbox_diag(bbox: np.ndarray) -> float:
        """Đường chéo của bbox (dùng làm thang đo fallback khi không biết frame size)."""
        w = max(0.0, float(bbox[2]) - float(bbox[0]))
        h = max(0.0, float(bbox[3]) - float(bbox[1]))
        return math.hypot(w, h)

    @staticmethod
    def _make_track(track_id: int, bbox: np.ndarray, keypoints: np.ndarray) -> Track:
        """Tạo Track mới từ bbox + keypoints."""
        area = bbox_area(bbox)
        return Track(
            id=track_id,
            bbox=bbox,
            centroid=bbox_centroid(bbox),
            keypoints=keypoints,
            hits=1,
            misses=0,
            area=area,
        )

    def _is_excluded(self, centroid: np.ndarray, frame_size: Optional[Tuple[float, float]] = None) -> bool:
        """Kiểm tra tâm detection có nằm trong vùng loại trừ (exclusion zone) không.
        
        exclusion_zones là danh sách tuple (x1, y1, x2, y2).
        Hỗ trợ cả toạ độ chuẩn hoá [0.0, 1.0] hoặc toạ độ pixel tuyệt đối.
        """
        if not self.exclusion_zones:
            return False
        cx, cy = float(centroid[0]), float(centroid[1])
        fs = frame_size if frame_size is not None else self.frame_size
        for zone in self.exclusion_zones:
            z_x1, z_y1, z_x2, z_y2 = zone
            # Nếu zone ở toạ độ chuẩn hoá [0, 1] và biết frame_size
            if max(z_x1, z_x2, z_y1, z_y2) <= 1.0 and fs is not None and fs[0] > 0 and fs[1] > 0:
                norm_cx = cx / float(fs[0])
                norm_cy = cy / float(fs[1])
                if z_x1 <= norm_cx <= z_x2 and z_y1 <= norm_cy <= z_y2:
                    return True
            else:
                # Toạ độ pixel
                if z_x1 <= cx <= z_x2 and z_y1 <= cy <= z_y2:
                    return True
        return False

    def can_relink(self, target_id: Optional[int], candidate_id: int) -> bool:
        """Kiểm tra xem candidate_id có thể re-link thành target_id được không.

        Nguyên lý: Hai track đã từng đồng thời xuất hiện (co-existed) trong cùng một frame
        chắc chắn là hai cá thể khác nhau trong phòng, không bao giờ được re-link sang nhau.
        """
        if target_id is None or target_id == candidate_id:
            return True
        coexisting = self.coexisting_track_ids.get(target_id, set())
        return candidate_id not in coexisting

    # -- main API -----------------------------------------------------------

    def update(
        self,
        dets: Optional[List[Dict[str, Any]]],
        frame_size: Optional[Tuple[float, float]] = None,
    ) -> List[Track]:
        """
        Cập nhật tracker với các detection của 1 frame.

        Args:
            dets: list[dict] cho 1 frame, mỗi dict =
                {"bbox": (x1, y1, x2, y2), "keypoints": (n_kp, 3), "score": float}
                Là TẤT CẢ người detect được trong frame. Có thể rỗng ([]).
                Nếu thiếu "bbox" thì sẽ suy ra từ keypoints.
            frame_size: optional (w, h); ghi đè self.frame_size nếu truyền vào.
        Returns:
            list[Track]: các track hiện tại sau khi cập nhật.
        """
        det_list = list(dets) if dets is not None else []
        frame_diag = self._resolve_frame_diag(frame_size)

        # Mặc định tất cả track chưa được match trong frame hiện tại
        for track in self._tracks:
            track.matched_this_frame = False

        # Chuẩn hóa detection đầu vào
        prepared: List[Dict[str, Any]] = []
        for det in det_list:
            if not isinstance(det, dict):
                raise TypeError(f"each detection must be a dict, got {type(det)!r}")

            keypoints = _as_keypoints(det.get("keypoints"))
            raw_bbox = det.get("bbox")
            if raw_bbox is None:
                # Không có bbox -> suy ra từ keypoints
                raw_bbox = bbox_from_keypoints(keypoints)
            bbox = _as_bbox(raw_bbox)
            centroid = bbox_centroid(bbox)

            # Lọc bỏ detection nếu nằm trong vùng loại trừ (tuỳ biến khi deploy)
            if self._is_excluded(centroid, frame_size):
                continue

            prepared.append(
                {
                    "bbox": bbox,
                    "centroid": centroid,
                    "keypoints": keypoints,
                    "score": float(det.get("score", 1.0)),
                }
            )

        # 1. Thu thập các cặp (track, det) ứng viên
        #    - Khớp bằng IoU có điểm >= 1.0 (ưu tiên tuyệt đối so với centroid).
        #    - Khớp fallback bằng centroid có điểm trong khoảng (0, 1.0).
        #    - Điểm centroid dựa trên khoảng cách Euclidean chuẩn hoá theo base_dist cố định
        #      (tránh lỗi mẫu số bị phình to khiến track ở xa có điểm cao hơn track ở gần),
        #      đồng thời ưu tiên track đang active liên tục (misses thấp) hơn track ngủ quên.
        candidates: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            track_diag = self._bbox_diag(tr.bbox)
            base_dist = (self.centroid_thresh * frame_diag) if frame_diag is not None else (self.centroid_thresh * track_diag)
            if base_dist <= 0:
                continue

            # Mở rộng vùng tìm kiếm khi track bị miss (ví dụ lúc ngã nhanh hoặc bước ra/vào rìa ảnh)
            max_dist = base_dist * (1.0 + 0.15 * min(tr.misses, 10))

            for di, det in enumerate(prepared):
                iou = bbox_iou(tr.bbox, det["bbox"])
                if iou >= self.iou_thresh:
                    # Ưu tiên khớp bằng IoU; nhẹ nhàng phạt nếu track bị miss
                    miss_penalty = 1.0 / (1.0 + 0.05 * tr.misses)
                    score = 1.0 + iou * miss_penalty  # Score trong khoảng [1.0, 2.0]
                    candidates.append((score, ti, di))
                    continue

                # Fallback bằng khoảng cách centroid
                dist = float(np.linalg.norm(tr.centroid - det["centroid"]))
                if dist <= max_dist:
                    # Hàm đơn điệu giảm theo khoảng cách thực tế (chuẩn hoá theo base_dist)
                    dist_factor = 1.0 / (1.0 + dist / base_dist)
                    # Ưu tiên track đang active liên tục hơn track ngủ quên
                    miss_factor = 1.0 / (1.0 + 0.15 * tr.misses)
                    score = dist_factor * miss_factor  # Score trong khoảng (0, 1.0)
                    candidates.append((score, ti, di))
    
        # 2. Sort theo score giảm dần rồi ghép greedy 1-1
        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

        matched_det_of_track: Dict[int, int] = {}
        matched_track_of_det: Dict[int, int] = {}
        for _score, ti, di in candidates:
            if ti in matched_det_of_track or di in matched_track_of_det:
                continue  # 1 track - 1 detection
            matched_det_of_track[ti] = di
            matched_track_of_det[di] = ti

        # 3. Track được match -> cập nhật state
        for ti, di in matched_det_of_track.items():
            tr = self._tracks[ti]
            det = prepared[di]

            tr.bbox = det["bbox"]
            tr.centroid = det["centroid"]
            tr.keypoints = det["keypoints"]
            tr.area = bbox_area(det["bbox"])
            tr.hits += 1
            tr.misses = 0
            tr.matched_this_frame = True

        # Ghi nhận các track đồng thời xuất hiện (co-existence) trong frame này
        matched_track_ids = [self._tracks[ti].id for ti in matched_det_of_track.keys()]
        for tid_a in matched_track_ids:
            if tid_a not in self.coexisting_track_ids:
                self.coexisting_track_ids[tid_a] = set()
            for tid_b in matched_track_ids:
                if tid_a != tid_b:
                    self.coexisting_track_ids[tid_a].add(tid_b)

        # 4. Track không được match -> misses += 1, giữ nếu misses <= max_misses
        survivors: List[Track] = []
        for ti, tr in enumerate(self._tracks):
            if ti in matched_det_of_track:
                survivors.append(tr)
                continue
            tr.misses += 1
            if tr.misses <= self.max_misses:
                survivors.append(tr)
            # Ngược lại: bỏ track (mất quá lâu -> coi như người mới)
        self._tracks = survivors

        # 5. Detection không được match -> tạo track mới
        for di, det in enumerate(prepared):
            if di in matched_track_of_det:
                continue
            self._tracks.append(self._make_track(self._next_id, det["bbox"], det["keypoints"]))
            self._next_id += 1

        return self.tracks

    def select_main_track(self, frame_size: Optional[Tuple[float, float]] = None) -> Optional[Track]:
        """
        Chọn track chính (main subject) của frame hiện tại.

        Quy tắc:
            1. Ưu tiên các track đã "đủ tin cậy" (hits >= min_hits).
            2. Điểm số kết hợp độ bền vững (hits), vị trí trung tâm hành động (centrality),
               và diện tích (area). Centrality giúp loại bỏ người quan sát ngồi ở rìa/nền.

        Returns:
            Track | None: track được chọn, None nếu không còn track nào.
        """
        if not self._tracks:
            return None

        confident = [t for t in self._tracks if t.hits >= self.min_hits]
        pool = confident if confident else self._tracks

        fs = frame_size if frame_size is not None else self.frame_size
        if fs is not None and fs[0] > 0 and fs[1] > 0:
            w, h = float(fs[0]), float(fs[1])
            def score(t: Track) -> float:
                cx, _ = t.centroid
                dist_x = abs(cx - w / 2.0) / (w / 2.0)
                centrality = max(0.0, 1.0 - dist_x)
                return t.hits * 100.0 + centrality * 50.0 + (t.area / (w * h)) * 10.0
            return max(pool, key=score)

        # Fallback khi không biết frame size
        return max(pool, key=lambda t: (t.hits, t.area))

    def reset(self) -> None:
        """Xoá toàn bộ state (tracks + id counter + coexisting history)."""
        self._tracks = []
        self._next_id = 0
        self.coexisting_track_ids = {}


# ---------------------------------------------------------------------------
# Outlier detection + linear interpolation (whole-pose, after tracking)
# ---------------------------------------------------------------------------

def _frame_xy(kps: np.ndarray) -> np.ndarray:
    """Flatten (x, y) of every keypoint in each frame. Shape (T, n_kp*2)."""
    arr = np.asarray(kps, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 2:
        raise ValueError(f"kps must be (T, n_kp, 3) or (T, n_kp, 2), got {arr.shape}")
    t = arr.shape[0]
    return arr[:, :, :2].reshape(t, -1)


def _valid_frames(xy: np.ndarray) -> np.ndarray:
    """True if a frame has finite coords and is not all-zero (missing detect)."""
    finite = np.isfinite(xy).all(axis=1)
    nonzero = np.abs(xy).sum(axis=1) > 0
    return finite & nonzero


def detect_outliers(kps: np.ndarray, k: float = 3.0) -> np.ndarray:
    """Flag missing frames and whole-pose jumps vs median step length.

    Each frame is one pose vector ``p_t`` (flattened x,y). Consecutive valid
    frames give ``d(t) = ||p_t - p_{t-1}||``. Frame ``t`` is an outlier if it
    is missing/all-zero, or if ``d(t) > median(d) * k``.

    A large jump implicates the current frame; following frames that stay at
    the jumped pose (step <= threshold) are marked too. A large jump *from*
    an already-flagged frame is treated as a return to the inlier trajectory
    and is not marked.

    Args:
        kps: (T, n_kp, 3) or (T, n_kp, 2) pixel keypoints.
        k: multiplier on median step length (default 3).
    Returns:
        bool mask shape (T,) — True = outlier / missing.
    """
    xy = _frame_xy(kps)
    t_len = xy.shape[0]
    outlier = np.zeros(t_len, dtype=bool)
    if t_len == 0:
        return outlier

    valid = _valid_frames(xy)
    outlier[~valid] = True

    step_at: Dict[int, float] = {}
    steps: List[float] = []
    for t in range(1, t_len):
        if not (valid[t] and valid[t - 1]):
            continue
        dist = float(np.linalg.norm(xy[t] - xy[t - 1]))
        step_at[t] = dist
        steps.append(dist)

    if not steps:
        return outlier

    thresh = float(np.median(np.asarray(steps, dtype=np.float64))) * float(k)

    for t in range(1, t_len):
        dist = step_at.get(t)
        if dist is None or dist <= thresh:
            continue
        if outlier[t - 1]:
            continue
        outlier[t] = True
        j = t + 1
        while j < t_len and valid[j] and step_at.get(j, thresh + 1.0) <= thresh:
            outlier[j] = True
            j += 1

    return outlier


def interpolate_outliers(
    kps: np.ndarray,
    mask: np.ndarray,
    max_gap: int = 5,
) -> np.ndarray:
    """Linear-interpolate whole skeletons over short outlier gaps.

    For each consecutive run of outlier frames, interpolate from the valid
    frames immediately before and after if both exist and
    ``t_next - t_prev - 1 <= max_gap``. Otherwise leave the run unchanged.
    Confidence is the average of the two endpoints.

    Args:
        kps: (T, n_kp, 3) keypoint sequence.
        mask: (T,) bool outlier mask from ``detect_outliers``.
        max_gap: maximum number of frames between valid endpoints (default 5).
    Returns:
        np.ndarray, same shape as ``kps`` (copy; input is not modified).
    """
    out = np.array(kps, dtype=np.float32, copy=True)
    if out.ndim != 3:
        raise ValueError(f"kps must be (T, n_kp, C), got {out.shape}")

    outlier = np.asarray(mask, dtype=bool).reshape(-1)
    t_len = out.shape[0]
    if outlier.shape[0] != t_len:
        raise ValueError(f"mask length {outlier.shape[0]} != T={t_len}")

    t = 0
    while t < t_len:
        if not outlier[t]:
            t += 1
            continue
        t_a = t
        while t < t_len and outlier[t]:
            t += 1
        t_b = t - 1

        t_prev = t_a - 1 if t_a > 0 and not outlier[t_a - 1] else None
        t_next = t_b + 1 if t_b + 1 < t_len and not outlier[t_b + 1] else None
        if t_prev is None or t_next is None:
            continue
        if t_next - t_prev - 1 > int(max_gap):
            continue

        span = float(t_next - t_prev)
        prev_xy = out[t_prev, :, :2]
        next_xy = out[t_next, :, :2]
        conf = None
        if out.shape[2] >= 3:
            conf = 0.5 * (out[t_prev, :, 2] + out[t_next, :, 2])

        for t_i in range(t_a, t_b + 1):
            a = (t_i - t_prev) / span
            out[t_i, :, :2] = (1.0 - a) * prev_xy + a * next_xy
            if conf is not None:
                out[t_i, :, 2] = conf

    return out


def fix_outliers(
    kps: np.ndarray,
    k: float = 3.0,
    max_gap: int = 5,
) -> np.ndarray:
    """Detect pose-jump / missing frames then linearly interpolate short gaps."""
    mask = detect_outliers(kps, k=k)
    return interpolate_outliers(kps, mask, max_gap=max_gap)
