import cv2
import mediapipe as mp
import numpy as np


# ============================================================
# SETTINGS
# ============================================================

CAMERA_ID = 0

WIDTH = 1280
HEIGHT = 720

# پایین‌تر = حذف تهاجمی‌تر شخص
SEGMENT_THRESHOLD = 0.25

# بزرگ کردن ماسک برای حذف کامل بدن
MASK_DILATE_SIZE = 25

# ============================================================
# MEDIAPIPE
# ============================================================

mp_pose = mp.solutions.pose

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=True,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(CAMERA_ID)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    print("ERROR: Camera not found.")
    exit()


# ============================================================
# BACKGROUND
# ============================================================

background = None


# ============================================================
# FUNCTIONS
# ============================================================

def get_point(landmark, w, h):

    return np.array([
        int(landmark.x * w),
        int(landmark.y * h)
    ])


def midpoint(a, b):

    return (
        int((a[0] + b[0]) / 2),
        int((a[1] + b[1]) / 2)
    )


def draw_joint(img, p, r=10):

    cv2.circle(
        img,
        tuple(p),
        r,
        (30, 100, 220),
        -1,
        cv2.LINE_AA
    )


def draw_line(img, p1, p2, thickness=15):

    cv2.line(
        img,
        tuple(p1),
        tuple(p2),
        (80, 170, 230),
        thickness,
        cv2.LINE_AA
    )


# ============================================================
# REMOVE PERSON
# ============================================================

def remove_person(frame, background, segmentation):

    if background is None:
        return frame.copy()

    # --------------------------------------------------------
    # CREATE MASK
    # --------------------------------------------------------

    mask = (
        segmentation > SEGMENT_THRESHOLD
    ).astype(np.uint8) * 255

    # --------------------------------------------------------
    # DILATE
    #
    # This is important!
    # It expands the human mask so clothes,
    # hands, hair and legs don't remain.
    # --------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            MASK_DILATE_SIZE,
            MASK_DILATE_SIZE
        )
    )

    mask = cv2.dilate(
        mask,
        kernel,
        iterations=1
    )

    # --------------------------------------------------------
    # CLOSE HOLES
    # --------------------------------------------------------

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (21, 21)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel
    )

    # --------------------------------------------------------
    # SMOOTH EDGE
    # --------------------------------------------------------

    mask = cv2.GaussianBlur(
        mask,
        (21, 21),
        0
    )

    # --------------------------------------------------------
    # NORMALIZE
    # --------------------------------------------------------

    alpha = mask.astype(
        np.float32
    ) / 255.0

    alpha = alpha[:, :, None]

    # --------------------------------------------------------
    # REPLACE PERSON WITH BACKGROUND
    # --------------------------------------------------------

    result = (
        frame.astype(np.float32) * (1.0 - alpha)
        +
        background.astype(np.float32) * alpha
    )

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)


# ============================================================
# ROBOT
# ============================================================

def draw_robot(frame, landmarks):

    h, w = frame.shape[:2]

    nose = get_point(
        landmarks[
            mp_pose.PoseLandmark.NOSE
        ],
        w,
        h
    )

    ls = get_point(
        landmarks[
            mp_pose.PoseLandmark.LEFT_SHOULDER
        ],
        w,
        h
    )

    rs = get_point(
        landmarks[
            mp_pose.PoseLandmark.RIGHT_SHOULDER
        ],
        w,
        h
    )

    le = get_point(
        landmarks[
            mp_pose.PoseLandmark.LEFT_ELBOW
        ],
        w,
        h
    )

    re = get_point(
        landmarks[
            mp_pose.PoseLandmark.RIGHT_ELBOW
        ],
        w,
        h
    )

    lw = get_point(
        landmarks[
            mp_pose.PoseLandmark.LEFT_WRIST
        ],
        w,
        h
    )

    rw = get_point(
        landmarks[
            mp_pose.PoseLandmark.RIGHT_WRIST
        ],
        w,
        h
    )

    lh = get_point(
        landmarks[
            mp_pose.PoseLandmark.LEFT_HIP
        ],
        w,
        h
    )

    rh = get_point(
        landmarks[
            mp_pose.PoseLandmark.RIGHT_HIP
        ],
        w,
        h
    )

    lk = get_point(
        landmarks[
            mp_pose.PoseLandmark.LEFT_KNEE
        ],
        w,
        h
    )

    rk = get_point(
        landmarks[
            mp_pose.PoseLandmark.RIGHT_KNEE
        ],
        w,
        h
    )

    la = get_point(
        landmarks[
            mp_pose.PoseLandmark.LEFT_ANKLE
        ],
        w,
        h
    )

    ra = get_point(
        landmarks[
            mp_pose.PoseLandmark.RIGHT_ANKLE
        ],
        w,
        h
    )

    # --------------------------------------------------------
    # BODY CENTER
    # --------------------------------------------------------

    shoulder_center = midpoint(ls, rs)
    hip_center = midpoint(lh, rh)

    body_center = midpoint(
        shoulder_center,
        hip_center
    )

    # --------------------------------------------------------
    # BODY SIZE
    # --------------------------------------------------------

    shoulder_width = np.linalg.norm(
        ls.astype(float) -
        rs.astype(float)
    )

    body_width = int(
        shoulder_width * 1.35
    )

    body_height = int(
        body_width * 0.8
    )

    # --------------------------------------------------------
    # BODY
    # --------------------------------------------------------

    x1 = body_center[0] - body_width // 2
    y1 = body_center[1] - body_height // 2

    x2 = body_center[0] + body_width // 2
    y2 = body_center[1] + body_height // 2

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (70, 160, 220),
        -1
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (220, 240, 255),
        3
    )

    # --------------------------------------------------------
    # HEAD
    # --------------------------------------------------------

    head_radius = max(
        30,
        int(shoulder_width * 0.42)
    )

    head_center = (
        nose[0],
        nose[1] - head_radius // 3
    )

    cv2.circle(
        frame,
        head_center,
        head_radius,
        (90, 180, 230),
        -1,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        head_center,
        head_radius,
        (230, 245, 255),
        3,
        cv2.LINE_AA
    )

    # --------------------------------------------------------
    # EARS
    # --------------------------------------------------------

    ear1 = np.array([
        [
            head_center[0] - head_radius,
            head_center[1]
        ],
        [
            head_center[0] - head_radius - 25,
            head_center[1] - head_radius
        ],
        [
            head_center[0] - 10,
            head_center[1] - head_radius // 2
        ]
    ])

    ear2 = np.array([
        [
            head_center[0] + head_radius,
            head_center[1]
        ],
        [
            head_center[0] + head_radius + 25,
            head_center[1] - head_radius
        ],
        [
            head_center[0] + 10,
            head_center[1] - head_radius // 2
        ]
    ])

    cv2.fillPoly(
        frame,
        [ear1],
        (60, 120, 190)
    )

    cv2.fillPoly(
        frame,
        [ear2],
        (60, 120, 190)
    )

    # --------------------------------------------------------
    # EYES
    # --------------------------------------------------------

    eye_y = head_center[1] - 5

    cv2.circle(
        frame,
        (
            head_center[0] - head_radius // 3,
            eye_y
        ),
        7,
        (20, 20, 20),
        -1
    )

    cv2.circle(
        frame,
        (
            head_center[0] + head_radius // 3,
            eye_y
        ),
        7,
        (20, 20, 20),
        -1
    )

    # --------------------------------------------------------
    # NOSE
    # --------------------------------------------------------

    cv2.circle(
        frame,
        (
            head_center[0],
            head_center[1] + head_radius // 3
        ),
        9,
        (20, 20, 20),
        -1
    )

    # --------------------------------------------------------
    # NECK
    # --------------------------------------------------------

    draw_line(
        frame,
        head_center,
        shoulder_center,
        18
    )

    # --------------------------------------------------------
    # FRONT LEGS
    # Human arms -> Robot front legs
    # --------------------------------------------------------

    draw_line(frame, ls, le, 18)
    draw_line(frame, le, lw, 18)

    draw_line(frame, rs, re, 18)
    draw_line(frame, re, rw, 18)

    # --------------------------------------------------------
    # BACK LEGS
    # Human legs -> Robot back legs
    # --------------------------------------------------------

    draw_line(frame, lh, lk, 20)
    draw_line(frame, lk, la, 20)

    draw_line(frame, rh, rk, 20)
    draw_line(frame, rk, ra, 20)

    # --------------------------------------------------------
    # JOINTS
    # --------------------------------------------------------

    for p in [
        ls, rs,
        le, re,
        lw, rw,
        lh, rh,
        lk, rk,
        la, ra
    ]:

        draw_joint(
            frame,
            p,
            11
        )

    # --------------------------------------------------------
    # TAIL
    # --------------------------------------------------------

    tail_start = hip_center

    tail_end = (
        hip_center[0] -
        int(body_width * 0.8),

        hip_center[1] -
        int(body_height * 0.7)
    )

    draw_line(
        frame,
        tail_start,
        tail_end,
        12
    )

    cv2.circle(
        frame,
        tail_end,
        15,
        (70, 150, 220),
        -1
    )


# ============================================================
# CAPTURE CLEAN BACKGROUND
# ============================================================

def capture_background(cap):

    print()
    print("Capturing background...")
    print("Please stay OUT of the camera.")
    print()

    frames = []

    for i in range(20):

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(
            frame,
            1
        )

        frames.append(frame)

        cv2.putText(
            frame,
            f"Capturing background {i + 1}/20",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "AI Robot Replacement",
            frame
        )

        cv2.waitKey(30)

    if len(frames) == 0:
        return None

    # Median gives a cleaner background
    background = np.median(
        np.stack(frames),
        axis=0
    ).astype(np.uint8)

    print(
        "[OK] Background captured."
    )

    return background


# ============================================================
# MAIN
# ============================================================

print()
print("==========================================")
print("       AI HUMAN -> ROBOT REPLACEMENT")
print("==========================================")
print()
print("1. Start the program")
print("2. Make sure NO PERSON is in the camera")
print("3. Press B")
print("4. Enter the camera")
print("5. Press Q to quit")
print()


while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(
        frame,
        1
    )

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = pose.process(rgb)

    output = frame.copy()

    person_detected = False

    # ========================================================
    # PERSON
    # ========================================================

    if results.pose_landmarks:

        landmarks = results.pose_landmarks.landmark

        # Check body visibility

        important_points = [
            mp_pose.PoseLandmark.NOSE,
            mp_pose.PoseLandmark.LEFT_SHOULDER,
            mp_pose.PoseLandmark.RIGHT_SHOULDER,
            mp_pose.PoseLandmark.LEFT_HIP,
            mp_pose.PoseLandmark.RIGHT_HIP
        ]

        visible = 0

        for idx in important_points:

            if landmarks[idx].visibility > 0.3:
                visible += 1

        if visible >= 4:

            person_detected = True

            # =================================================
            # REMOVE HUMAN
            # =================================================

            if (
                background is not None
                and
                results.segmentation_mask is not None
            ):

                output = remove_person(
                    frame,
                    background,
                    results.segmentation_mask
                )

            # =================================================
            # ROBOT
            # =================================================

            draw_robot(
                output,
                landmarks
            )

    # ========================================================
    # STATUS
    # ========================================================

    if person_detected:

        cv2.putText(
            output,
            "ROBOT ACTIVE",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )

    else:

        cv2.putText(
            output,
            "NO PERSON",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 200, 255),
            2,
            cv2.LINE_AA
        )

    if background is None:

        cv2.putText(
            output,
            "PRESS B WITHOUT PERSON IN FRAME",
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 100, 255),
            2,
            cv2.LINE_AA
        )

    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(
        "AI Robot Replacement",
        output
    )

    key = cv2.waitKey(1) & 0xFF

    # --------------------------------------------------------
    # B = CAPTURE BACKGROUND
    # --------------------------------------------------------

    if key == ord("b"):

        background = capture_background(
            cap
        )

    # --------------------------------------------------------
    # R = RESET
    # --------------------------------------------------------

    elif key == ord("r"):

        background = None

        print(
            "[OK] Background reset."
        )

    # --------------------------------------------------------
    # Q = QUIT
    # --------------------------------------------------------

    elif key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

pose.close()

print("Finished.")