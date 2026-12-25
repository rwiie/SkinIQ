"""Photo quality check: one fully visible face, framed head and shoulders, straight on, well lit."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from skiniq.vision import quality as q
from skiniq.vision.quality import check_photo, framing_problems, visibility_problems

ROOT = Path(__file__).resolve().parent.parent
TEST_SPLIT = ROOT / "data/processed/skin_type/test"   # uncommitted dataset (data/README.md)


# ---- rules on measurements (no photos needed) ------------------------------------------------

CLEAN = {  # typical measurements of a fully visible, evenly lit face (medians of the calibration set)
    "eye_l_rel": 0.65, "eye_r_rel": 0.66, "eye_l_dark": 0.38, "eye_r_dark": 0.37,
    "eye_l_contrast": 0.23, "eye_r_contrast": 0.22, "lower_colour_diff": 5.0, "lip_red": 8.5,
    "mouth_texture": 0.17, "cheek_colour_diff": 4.0, "cheek_light_diff": 6.0, "bridge_edges": 1.2,
    "under_edges": 0.7, "half_texture_ratio": 0.85, "clipped": 0.0, "crushed": 0.0, "skin_lightness": 70.0,
}


def test_clean_face_has_no_visibility_problems():
    assert visibility_problems(CLEAN) == []


@pytest.mark.parametrize("change, code", [
    ({"eye_l_rel": 0.18, "eye_r_rel": 0.2, "eye_l_dark": 1.0, "eye_r_dark": 0.98}, "sunglasses"),
    ({"bridge_edges": 5.3, "under_edges": 5.0}, "glasses"),
    ({"eye_l_contrast": 0.01, "eye_l_rel": 0.9}, "eye_covered"),                       # a hand over one eye
    ({"lower_colour_diff": 31.0, "lip_red": -13.0}, "mask"),                            # blue surgical mask
    ({"mouth_texture": 0.01, "lip_red": 0.0}, "mask"),                                  # white or black mask
    ({"cheek_colour_diff": 24.0}, "half_covered"),
    ({"half_texture_ratio": 0.4}, "half_covered"),                                      # smooth hand on one side
    ({"crushed": 0.3}, "too_dark"),
    ({"clipped": 0.2}, "too_bright"),
    ({"cheek_light_diff": 35.0}, "uneven_light"),
])
def test_each_visibility_problem_is_detected(change, code):
    assert code in visibility_problems({**CLEAN, **change})


def test_dark_eyes_with_contrast_are_not_sunglasses():
    # dark eye makeup or deep-set eyes: dark but with contrast (not both eyes flat and black)
    assert visibility_problems({**CLEAN, "eye_l_rel": 0.4, "eye_r_rel": 0.42}) == []


def test_mask_edge_is_not_also_reported_as_glasses():
    codes = visibility_problems({**CLEAN, "lower_colour_diff": 31.0, "lip_red": -13.0,
                                 "bridge_edges": 3.0, "under_edges": 3.5})
    assert "mask" in codes and "glasses" not in codes


def _face(cx=0.5, cy=0.42, h=0.55, width=640, height=480, roll=0.0, yaw=0.0):
    """A YuNet-style row for a face of height h (share of the photo) centred at (cx, cy)."""
    fh = h * height
    fw = fh * 0.8
    x, y = cx * width - fw / 2, cy * height - fh / 2
    eye_d = fw * 0.4
    mx, my = cx * width, y + fh * 0.4
    dx, dy = eye_d / 2 * np.cos(np.radians(roll)), eye_d / 2 * np.sin(np.radians(roll))
    left, right = (mx - dx, my - dy), (mx + dx, my + dy)
    nose = (mx + yaw * eye_d, y + fh * 0.6)
    return np.array([x, y, fw, fh, *left, *right, *nose, mx - eye_d / 3, y + fh * 0.8,
                     mx + eye_d / 3, y + fh * 0.8, 0.95])


@pytest.mark.parametrize("face, codes", [
    (_face(), []),
    (_face(h=0.2), ["too_far"]),
    (_face(h=0.75), ["too_close"]),                     # also off the bottom edge: "move back" covers it
    (_face(cx=0.8), ["off_centre"]),
    (_face(cy=0.15, h=0.55), ["cut_off"]),
    (_face(roll=25), ["tilted"]),
    (_face(roll=8), ["tilted"]),                        # a slight tilt is flagged too
    (_face(roll=-8), ["tilted"]),                       # either way
    (_face(roll=5.5), ["tilted"]),                      # 5° or more is flagged
    (_face(roll=4), []),                                # only a wobble under 5° passes
    (_face(roll=-4), []),
    (_face(yaw=0.4), ["turned"]),
    (_face(yaw=0.2), ["turned"]),                       # a slight turn is flagged too
    (_face(yaw=0.1), []),
    (_face(cx=0.6), ["off_centre"]),                    # face to one side of the outline
    (_face(cx=0.4), ["off_centre"]),
    (_face(cx=0.55), []),
])
def test_head_and_shoulders_framing(face, codes):
    assert framing_problems(face, 640, 480) == codes


@pytest.mark.parametrize("face, codes", [
    (_face(h=0.75, cy=0.5), []),                        # a close-up of the whole face is fine for uploads
    (_face(h=0.6, cy=0.62), []),                        # chin near the bottom, no neck: fine
    (_face(h=0.9, cy=0.5), ["cut_off"]),                # forehead or chin outside the photo
    (_face(h=0.6, cx=0.72, cy=0.5), ["off_centre"]),
    (_face(h=0.2), ["too_far"]),
    (_face(h=0.6, cy=0.5, roll=25), ["tilted"]),
    (_face(h=0.6, cy=0.5, yaw=0.4), ["turned"]),
    (_face(h=0.6, cx=0.6, cy=0.5, yaw=0.2), []),          # uploads: roughly centred and straight is enough
])
def test_upload_framing_allows_close_ups_but_needs_a_whole_centred_straight_face(face, codes):
    assert framing_problems(face, 640, 480, q.UPLOAD_FRAMING) == codes


def test_portrait_photos_use_the_same_framing():
    assert framing_problems(_face(width=900, height=1200), 900, 1200) == []
    assert framing_problems(_face(h=0.8, width=900, height=1200), 900, 1200) == ["too_close"]


def test_camera_guide_gets_the_photo_check_thresholds_with_a_safety_margin():
    s = q.settings()
    assert s["framing"] is q.LIVE_FRAMING and s["lighting"] is q.LIVE_LIGHTING and s["visibility"] is q.VISIBILITY
    assert s["min_sharpness"] == q.LIVE_MIN_SHARPNESS
    assert set(s["messages"]) >= {"sunglasses", "glasses", "mask", "eye_covered", "half_covered", "too_far",
                                  "too_close", "too_dark", "too_bright", "uneven_light"}



def test_live_camera_shows_the_server_message_for_a_tilted_head():
    """The live guide flags a tilted head (roll over max_roll_deg) with the same text as the photo check."""
    from pathlib import Path
    js = (Path(__file__).parents[1] / "api/static/facedetect/camera_guide.js").read_text()
    hints = js[js.index("const LIVE_HINTS"):js.index("};", js.index("const LIVE_HINTS"))]
    assert "tilted:" not in hints   # falls back to the server's message
    assert 'codes.push("tilted")' in js and "max_roll_deg" in js
    assert q.settings()["messages"]["tilted"] == "Keep your head straight, not tilted to one side."

def test_live_limits_are_stricter_than_the_photo_check():
    """Every live limit is inside the photo check's, so the outline never passes what the check rejects."""
    F, L = q.FRAMING, q.LIVE_FRAMING
    for k in ("min_face_height", "min_centre_x", "min_centre_y", "edge_margin"):
        assert L[k] > F[k], k
    for k in ("max_face_height", "max_centre_x", "max_centre_y", "max_chin", "max_roll_deg", "max_yaw"):
        assert L[k] < F[k], k
    for k, v in q.LIGHTING.items():
        assert q.LIVE_LIGHTING[k] < v, k
    assert q.LIVE_MIN_SHARPNESS > q.MIN_SHARPNESS


def test_a_face_the_outline_passes_also_passes_the_photo_check_despite_small_measuring_differences():
    """The live guide measures small video frames, so its face box and landmarks differ a little from the
    photo check's. A face that passes the live limits still passes the photo check when it is measured
    slightly differently (box moved or resized by 1% of the photo, eye line 0.8° off, nose 0.02 off)."""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(4000):
        cx, cy, h = rng.uniform(0.3, 0.7), rng.uniform(0.2, 0.6), rng.uniform(0.4, 0.8)
        roll, yaw = rng.uniform(-8, 8), rng.uniform(-0.25, 0.25)
        if framing_problems(_face(cx=cx, cy=cy, h=h, roll=roll, yaw=yaw), 640, 480, q.LIVE_FRAMING):
            continue
        checked += 1
        for d in (-1, 1):
            photo = _face(cx=cx + d * 0.01, cy=cy + d * 0.01, h=h + d * 0.01, roll=roll + d * 0.8, yaw=yaw + d * 0.02)
            assert framing_problems(photo, 640, 480) == [], (cx, cy, h, roll, yaw)
    assert checked > 50


def test_live_camera_checks_sharpness_like_the_photo_check():
    from pathlib import Path
    js = (Path(__file__).parents[1] / "api/static/facedetect/camera_guide.js").read_text()
    assert "S.min_sharpness" in js and 'codes.push("blurry")' in js


# ---- real photos (skipped without the dataset) ----------------------------------------------

def head_and_shoulders(img: np.ndarray, face: np.ndarray, face_height: float = 0.45) -> np.ndarray:
    """Place a face close-up on a 640x480 frame framed like the camera outline."""
    x, y, w, h = face[:4]
    s = face_height * 480 / h
    big = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((480, 640, 3), 190, np.uint8)
    ox, oy = int(320 - (x + w / 2) * s), int(0.42 * 480 - (y + h / 2) * s)
    sx, sy, dx, dy = max(0, -ox), max(0, -oy), max(0, ox), max(0, oy)
    cw, ch = min(big.shape[1] - sx, 640 - dx), min(big.shape[0] - sy, 480 - dy)
    canvas[dy:dy + ch, dx:dx + cw] = big[sy:sy + ch, sx:sx + cw]
    return canvas


def draw_on_face(img: np.ndarray, face: np.ndarray, kind: str) -> np.ndarray:
    """Copy of the photo with sunglasses, glasses, a mask, a hand over one eye or a dark half drawn on."""
    left, right, _, mouth = q._landmarks(face)
    to_img = cv2.getAffineTransform(np.float32([q.CANON_EYE_L, q.CANON_EYE_R, q.CANON_MOUTH]),
                                    np.float32([left, right, mouth]))
    layer = np.zeros((q.CANON_H, q.CANON_W, 3), np.uint8)
    mask = np.zeros((q.CANON_H, q.CANON_W), np.uint8)
    skin = tuple(int(v) for v in np.median(q.align_face(img, face)[110:135, 45:150].reshape(-1, 3), axis=0))
    if kind == "sunglasses":
        for cx in (64, 128):
            for target, colour in ((layer, (25, 25, 30)), (mask, 255)):
                cv2.ellipse(target, (cx, 82), (26, 18), 0, 0, 360, colour, -1)
    elif kind == "glasses":
        for target, colour in ((layer, (30, 30, 30)), (mask, 255)):
            for cx in (64, 128):
                cv2.rectangle(target, (cx - 27, 66), (cx + 27, 100), colour, 3)
            cv2.line(target, (91, 78), (101, 78), colour, 3)
    elif kind == "mask":
        pts = np.int32([[22, 108], [96, 96], [170, 108], [162, 200], [96, 222], [30, 200]])
        cv2.fillPoly(layer, [pts], (170, 200, 230))
        cv2.fillPoly(mask, [pts], 255)
    elif kind == "eye_covered":
        cv2.ellipse(layer, (64, 84), (34, 26), 0, 0, 360, skin, -1)
        cv2.ellipse(mask, (64, 84), (34, 26), 0, 0, 360, 255, -1)
    elif kind == "dark_half":
        cv2.rectangle(layer, (0, 0), (96, q.CANON_H), (40, 35, 30), -1)
        cv2.rectangle(mask, (0, 0), (96, q.CANON_H), 255, -1)
    h, w = img.shape[:2]
    over = cv2.warpAffine(layer, to_img, (w, h))
    alpha = cv2.warpAffine(mask, to_img, (w, h)).astype(np.float32)[..., None] / 255
    return (img * (1 - alpha) + over * alpha).astype(np.uint8)


@pytest.fixture(scope="module")
def framed():
    """(photo, face) for the first test-split selfie that passes when framed head and shoulders."""
    if not TEST_SPLIT.exists():
        pytest.skip("dataset not available (run training/prepare_data.py)")
    for path in sorted(TEST_SPLIT.glob("*/*.jpg"))[:200]:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        faces = q._faces(rgb)
        if len(faces) != 1 or faces[0][2] < 160:
            continue
        photo = head_and_shoulders(rgb, faces[0])
        if check_photo(Image.fromarray(photo)).ok:
            return photo, q._faces(photo)[0], rgb, faces[0]
    pytest.skip("no suitable selfie found in the test split")


def test_head_and_shoulders_selfie_is_accepted(framed):
    r = check_photo(Image.fromarray(framed[0]))
    assert r.ok and r.faces == 1 and r.problems == [] and r.codes == []


@pytest.mark.parametrize("kind, code", [
    ("sunglasses", "sunglasses"), ("mask", "mask"), ("eye_covered", "eye_hidden"),
])
def test_covered_faces_are_rejected(framed, kind, code):
    photo, face = framed[0], framed[1]
    r = check_photo(Image.fromarray(draw_on_face(photo, face, kind)))
    assert not r.ok and code in r.codes and q.MESSAGES[code] in r.message


# Real dataset photos with genuine problems (the models are trained on real faces, so drawn-on glasses or
# hands are not a fair test); paths under data/processed, skipped without the dataset.
REAL_CASES = {
    "hand": ("skin_type/train/normal/normal_f6e4461d9ab63dd8c1e6_jpg.rf.4f19202e50c3292d7312c3e4b8cfc3ff.jpg", "hand"),
    "glasses": ("skin_type/train/dry/dry_new_d9cac0f138c33b674999_jpg.rf.a8dd6292433dce9cedf5b04af73210b0.jpg", "glasses"),
    "sunglasses": ("skin_type/train/oily/oily_f3777e14df39fb4b57ab_jpg.rf.de90bb81ade9df0caf247c4d942dd4ca.jpg",
                   "sunglasses"),
    "eyes closed": ("skin_type/train/oily/oily_new_edd87f49dd25491258b8_jpg.rf.063ee5386f563a86ce27729a9813ac1c.jpg",
                    "eye_hidden"),
    "fringe": ("skin_type/train/dry/dry_058306bb9c7116981e12_jpg.rf.9919e7c263b9b14e2ae7496b3e1406aa.jpg",
               "forehead_covered"),
    "cap": ("skin_type/val/oily/oily_new_ba4897b430da14daf959_jpg.rf.fe0659da8a6673537742834c7cbc669d.jpg",
            "forehead_covered"),
}


@pytest.mark.parametrize("case", list(REAL_CASES))
def test_real_photos_with_problems_are_rejected_with_the_right_reason(case):
    rel, code = REAL_CASES[case]
    path = ROOT / "data/processed" / rel
    if not path.exists():
        pytest.skip("dataset not available")
    img = Image.open(path).convert("RGB")
    img.thumbnail((q.MAX_ANALYSIS_SIDE, q.MAX_ANALYSIS_SIDE))   # as check_photo does before detecting
    rgb = np.asarray(img)
    faces = q._faces(rgb)
    r = check_photo(Image.fromarray(head_and_shoulders(rgb, max(faces, key=lambda f: f[2] * f[3]))))
    assert not r.ok and code in r.codes and q.MESSAGES[code] in r.message


def test_half_covered_face_is_rejected(framed):
    r = check_photo(Image.fromarray(draw_on_face(framed[0], framed[1], "dark_half")))
    assert not r.ok and set(r.codes) & {"half_covered", "uneven_light", "no_face", "eye_hidden", "too_dark"}


@pytest.mark.parametrize("make, code", [
    (lambda a: cv2.GaussianBlur(a, (0, 0), 6), "blurry"),
    (lambda a: (a * 0.12).astype("uint8"), "too_dark"),
    (lambda a: np.clip(a.astype(int) * 1.8 + 60, 0, 255).astype("uint8"), "too_bright"),
    (lambda a: np.full((480, 640, 3), 128, "uint8"), "no_face"),
    (lambda a: np.hstack([a, a]), "several_faces"),
])
def test_bad_photos_are_rejected_with_a_reason(framed, make, code):
    r = check_photo(Image.fromarray(make(framed[0])))
    assert not r.ok and code in r.codes


def test_one_side_in_shadow_is_rejected(framed):
    photo = framed[0].astype(np.float32)
    x = int(framed[1][0] + framed[1][2] / 2)
    photo[:, :x] *= 0.35                                         # light from one side only
    r = check_photo(Image.fromarray(photo.astype(np.uint8)))
    assert not r.ok and set(r.codes) & {"uneven_light", "half_covered", "too_dark"}


def test_face_close_up_is_rejected_as_too_close(framed):
    _, _, rgb, face = framed
    r = check_photo(Image.fromarray(head_and_shoulders(rgb, face, face_height=0.75)))
    assert not r.ok and "too_close" in r.codes and q.MESSAGES["too_close"] in r.message


def test_uploaded_close_up_is_accepted_but_captured_close_up_is_not(framed):
    _, _, rgb, face = framed
    close_up = Image.fromarray(head_and_shoulders(rgb, face, face_height=0.65))   # whole face, no shoulders
    assert check_photo(close_up, source="upload").ok
    assert "too_close" in check_photo(close_up, source="camera").codes


def test_face_far_away_is_rejected_as_too_far(framed):
    _, _, rgb, face = framed
    r = check_photo(Image.fromarray(head_and_shoulders(rgb, face, face_height=0.2)))
    assert not r.ok and "too_far" in r.codes


def test_small_photo_is_rejected():
    r = check_photo(Image.new("RGB", (160, 160), (128, 128, 128)))
    assert not r.ok and r.codes == ["photo_too_small"]


def test_large_photo_is_accepted(framed):
    big = cv2.resize(framed[0], (2560, 1920), interpolation=cv2.INTER_CUBIC)
    assert check_photo(Image.fromarray(big)).ok


# ---- detections that are not faces --------------------------------------------------------------

def _fake_detection(score: float = 0.76) -> np.ndarray:
    # x, y, w, h, 5 landmarks (eye, eye, nose, mouth corners), score: a plausible face-sized box
    return np.array([[270, 140, 100, 130, 300, 190, 340, 190, 320, 215, 302, 240, 338, 240, score]], np.float32)


def test_detection_the_face_parser_does_not_see_as_a_face_is_no_face(monkeypatch):
    """A flower scored above the detector threshold used to get six unrelated problems; it is 'no face'."""
    from skiniq.vision import face_models as fm
    monkeypatch.setattr(q, "_faces", lambda rgb: _fake_detection())
    monkeypatch.setattr(fm, "parse_face", lambda rgb, f: object())
    monkeypatch.setattr(fm, "face_share", lambda p: 0.0)
    r = check_photo(Image.new("RGB", (640, 480), (150, 160, 150)), source="upload")
    assert not r.ok and r.codes == ["no_face"] and r.problems == ["Face not detected."]


def test_detection_the_face_parser_confirms_is_checked_as_a_face(monkeypatch):
    from skiniq.vision import face_models as fm
    monkeypatch.setattr(q, "_faces", lambda rgb: _fake_detection())
    monkeypatch.setattr(fm, "parse_face", lambda rgb, f: object())
    monkeypatch.setattr(fm, "face_share", lambda p: 0.8)
    monkeypatch.setattr(q, "model_problems", lambda rgb, face, measures, parse=None: [])
    r = check_photo(Image.new("RGB", (640, 480), (150, 160, 150)), source="upload")
    assert "no_face" not in r.codes


@pytest.mark.parametrize("label, expected", [(1, 1.0), (0, 0.0), (17, 0.0)])   # skin, background, hair
def test_face_share_counts_face_part_labels_inside_the_box(label, expected):
    from skiniq.vision import face_models as fm
    n = fm.PARSE_SIZE
    p = fm.FaceParse(np.full((n, n), label, np.uint8), np.ones((n, n), bool), np.zeros((5, 2)),
                     np.zeros((n, n, 3), np.uint8), (100.0, 120.0))
    assert fm.face_share(p) == expected


@pytest.mark.parametrize("h, codes", [
    (0.33, ["too_far"]),   # face inside the outline but far from the camera: not accepted
    (0.44, ["too_far"]),   # head clearly smaller than the outline
    (0.55, []),            # face filling the computer outline (75% of the picture height)
    (0.58, []),            # face filling the phone outline (80%)
    (0.78, ["too_close"]), # head bigger than the outline
])
def test_camera_photo_needs_the_face_to_fill_the_outline(h, codes):
    assert framing_problems(_face(h=h, cy=0.42), 640, 480) == codes


def test_uploads_keep_the_smaller_minimum_face_size():
    assert framing_problems(_face(h=0.33, cy=0.5), 640, 480, q.UPLOAD_FRAMING) == []


# ---- camera photos: the head measured as the live guide measured it ------------------------------

class _RecordingDetector:
    """Stands in for YuNet: records the input it gets and returns a set detection (in input pixels)."""
    def __init__(self, rows):
        self.rows, self.size, self.image = np.asarray(rows, np.float32), None, None

    def setInputSize(self, size):
        self.size = tuple(size)

    def detect(self, bgr):
        self.image = bgr
        return 1, self.rows


def test_camera_photo_is_measured_on_the_same_picture_as_the_live_guide(monkeypatch):
    """Like camera_guide.js: 640 px wide frame, fitted into the 320x256 detector input from the top-left,
    unmirrored (camera photos are saved mirrored)."""
    rgb = np.zeros((960, 1280, 3), np.uint8)
    rgb[:, :640] = (200, 0, 0)                 # left half red in the saved (mirrored) photo
    det = _RecordingDetector(_fake_detection(0.9))
    monkeypatch.setattr(q, "_get_detector", lambda: det)
    faces = q._faces_as_live(rgb)
    assert det.size == (320, 256) and det.image.shape == (256, 320, 3)
    assert det.image[:240, :160, 2].max() == 0 and det.image[:240, 160:, 2].min() == 200   # unmirrored (BGR)
    assert det.image[240:].max() == 0                                                     # letterbox below
    # coordinates come back in photo pixels and mirrored like the photo: x 270..370 of 320 -> 4x, flipped
    x, y, w, h = faces[0][:4]
    assert (x, y, w, h) == pytest.approx((1280 - 370 * 4, 140 * 4, 400, 520))
    assert sorted(faces[0][[4, 6]]) == pytest.approx(sorted([1280 - 300 * 4, 1280 - 340 * 4]))


def test_upright_camera_photo_uses_the_upright_guide_frame(monkeypatch):
    det = _RecordingDetector(np.zeros((0, 15)))
    monkeypatch.setattr(q, "_get_detector", lambda: det)
    assert len(q._faces_as_live(np.zeros((1280, 960, 3), np.uint8))) == 0
    assert det.size == (320, 256) and det.image[:, 192:].max() == 0      # 480x640 frame -> 192x256


def _stub_check(monkeypatch, full, live):
    from skiniq.vision import face_models as fm
    monkeypatch.setattr(q, "_faces", lambda rgb: np.array([full]))
    monkeypatch.setattr(q, "_faces_as_live", lambda rgb: np.array([live]))
    monkeypatch.setattr(fm, "parse_face", lambda rgb, f: object())
    monkeypatch.setattr(fm, "face_share", lambda p: 0.8)
    monkeypatch.setattr(q, "model_problems", lambda rgb, face, measures, parse=None: [])
    monkeypatch.setattr(q, "MIN_SHARPNESS", -1.0)


def test_camera_photo_head_angle_follows_the_live_guide_reading(monkeypatch):
    """The full photo reads the eye line 12° off level, the guide's picture 2°: the guide passed it, so does
    the photo check."""
    _stub_check(monkeypatch, _face(roll=12), _face(roll=2))
    r = check_photo(Image.new("RGB", (640, 480), (150, 160, 150)), source="camera")
    assert "tilted" not in r.codes
    _stub_check(monkeypatch, _face(roll=2), _face(roll=12))
    assert "tilted" in check_photo(Image.new("RGB", (640, 480), (150, 160, 150)), source="camera").codes


def test_uploads_are_measured_on_the_full_photo(monkeypatch):
    _stub_check(monkeypatch, _face(h=0.6, cy=0.5, roll=12), _face(h=0.6, cy=0.5, roll=2))
    assert "tilted" in check_photo(Image.new("RGB", (640, 480), (150, 160, 150)), source="upload").codes



@pytest.mark.parametrize("source", ["camera", "upload"])
@pytest.mark.parametrize("roll, tilted", [(5.5, False), (-8, False), (9.5, False), (11, True), (-11, True)])
def test_photo_check_allows_a_slight_tilt_the_outline_does_not(monkeypatch, source, roll, tilted):
    """The outline keeps the head within 5°; the photo check passes a photo up to 10° off level."""
    face = _face(h=0.6, cy=0.5, roll=roll)
    _stub_check(monkeypatch, face, face)
    assert ("tilted" in check_photo(Image.new("RGB", (640, 480), (150, 160, 150)), source=source).codes) == tilted
    assert q.UPLOAD_FRAMING["max_roll_deg"] == q.CAMERA_PHOTO_FRAMING["max_roll_deg"] == q.PHOTO_MAX_ROLL_DEG
    assert q.FRAMING["max_roll_deg"] == 5.0 and q.LIVE_FRAMING["max_roll_deg"] < 5.0


# ---- a face too close to be detected ------------------------------------------------------------

def _canvas_face(x, y, w, h):
    """A detection in the padded picture's pixels (eyes level, nose centred)."""
    cx = x + w / 2
    return np.array([[x, y, w, h, cx - w * 0.2, y + h * 0.4, cx + w * 0.2, y + h * 0.4, cx, y + h * 0.6,
                      cx - w * 0.13, y + h * 0.8, cx + w * 0.13, y + h * 0.8, 0.9]])


def _stub_padded(monkeypatch, canvas_face):
    from skiniq.vision import face_models as fm
    seen = []

    def faces(rgb):
        seen.append(rgb.copy())
        return np.zeros((0, 15)) if len(seen) == 1 else canvas_face
    monkeypatch.setattr(q, "_faces", faces)
    monkeypatch.setattr(q, "_faces_as_live", lambda rgb: np.zeros((0, 15)))
    monkeypatch.setattr(fm, "parse_face", lambda rgb, f: object())
    monkeypatch.setattr(fm, "face_share", lambda p: 0.8)
    monkeypatch.setattr(q, "model_problems", lambda rgb, face, measures, parse=None: [])
    monkeypatch.setattr(q, "MIN_SHARPNESS", -1.0)
    return seen


@pytest.mark.parametrize("source", ["camera", "upload"])
def test_close_face_found_with_room_around_it_passes_when_the_whole_face_is_in_the_photo(monkeypatch, source):
    """The detector missed a face filling the photo; found in the padded picture (photo at half size in the
    middle of a grey 480x640 picture), it maps back to a whole face 75% of the photo's height: it passes."""
    seen = _stub_padded(monkeypatch, _canvas_face(150, 190, 180, 240))
    r = check_photo(Image.new("RGB", (480, 640), (200, 150, 130)), source=source)
    assert r.ok, r.codes
    padded = seen[1]
    assert padded.shape == (640, 480, 3)
    assert tuple(padded[5, 5]) == (128, 128, 128) and tuple(padded[320, 240]) == (200, 150, 130)
    assert r.face_box == (60, 60, 420, 540)          # back in photo pixels


@pytest.mark.parametrize("source", ["camera", "upload"])
def test_close_face_running_off_the_photo_is_cut_off(monkeypatch, source):
    _stub_padded(monkeypatch, _canvas_face(130, 140, 200, 300))   # above the photo's top edge once mapped back
    r = check_photo(Image.new("RGB", (480, 640), (200, 150, 130)), source=source)
    assert not r.ok and "cut_off" in r.codes and "too_close" not in r.codes


def test_camera_photo_check_passes_a_close_whole_face(monkeypatch):
    """The outline asks for head and shoulders; the photo check only needs the whole face in the photo."""
    _stub_check(monkeypatch, _face(h=0.8, cy=0.5), _face(h=0.8, cy=0.5))
    r = check_photo(Image.new("RGB", (640, 480), (150, 160, 150)), source="camera")
    assert "too_close" not in r.codes and "cut_off" not in r.codes
    assert framing_problems(_face(h=0.8, cy=0.5), 640, 480) == ["too_close"]   # the outline still says move back


def test_no_face_even_with_room_around_it_is_no_face(monkeypatch):
    monkeypatch.setattr(q, "_faces", lambda rgb: np.zeros((0, 15)))
    r = check_photo(Image.new("RGB", (480, 640), (200, 150, 130)), source="camera")
    assert r.codes == ["no_face"]


def test_live_camera_looks_again_with_room_around_the_picture():
    js = (Path(__file__).parents[1] / "api/static/facedetect/camera_guide.js").read_text()
    assert "await detect(frame, true)" in js and 'LIVE_HINTS.too_close, ["too_close"]' in js
