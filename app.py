# app.py
# Streamlit app: compare two drawings to a base image using alignment + SSIM + ink IoU + pHash

import io
import cv2
import numpy as np
import streamlit as st
from skimage.metrics import structural_similarity as ssim

st.set_page_config(page_title="Drawing Similarity Comparator", layout="wide")


# ----------------------------
# Image utilities
# ----------------------------
def decode_image(file) -> np.ndarray:
    """Decode an uploaded file into a grayscale uint8 image."""
    if file is None:
        return None
    data = file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode image. Try a PNG/JPG.")
    return img


def normalize_to_canvas(img: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize to fit inside target canvas while preserving aspect ratio; then center-pad (white)."""
    th, tw = target_hw
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((th, tw), 255, dtype=np.uint8)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def enhance_contrast(img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def binarize_ink(img: np.ndarray) -> np.ndarray:
    """Binary mask where ink=1, background=0 using Otsu (invert for dark ink)."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (bw == 0).astype(np.uint8)
    return ink


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter) / float(union + 1e-9)


# ----------------------------
# Alignment
# ----------------------------
def align_candidate_to_base(base: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """
    Warp candidate into base coordinates.
    1) ORB+homography
    2) ECC affine fallback on edges
    """
    H, W = base.shape[:2]

    # ORB homography
    try:
        orb = cv2.ORB_create(nfeatures=5000)
        kp1, des1 = orb.detectAndCompute(base, None)
        kp2, des2 = orb.detectAndCompute(cand, None)

        if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda m: m.distance)[:800]

            if len(matches) >= 12:
                pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

                M, _ = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
                if M is not None:
                    return cv2.warpPerspective(cand, M, (W, H), borderValue=255)
    except Exception:
        pass

    # ECC fallback
    try:
        base_e = cv2.Canny(base, 50, 150)
        cand_e = cv2.Canny(cand, 50, 150)

        warp_mode = cv2.MOTION_AFFINE
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)

        _, warp_matrix = cv2.findTransformECC(
            base_e.astype(np.float32),
            cand_e.astype(np.float32),
            warp_matrix,
            warp_mode,
            criteria,
            inputMask=None,
            gaussFiltSize=5,
        )
        return cv2.warpAffine(cand, warp_matrix, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
    except Exception:
        return cand


# ----------------------------
# pHash
# ----------------------------
def phash(img: np.ndarray, hash_size: int = 8) -> np.ndarray:
    img32 = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    img32 = np.float32(img32)
    dct = cv2.dct(img32)
    dct_low = dct[:hash_size, :hash_size]
    med = np.median(dct_low)
    return (dct_low > med).flatten()


def phash_similarity(a: np.ndarray, b: np.ndarray) -> float:
    ha = phash(a)
    hb = phash(b)
    dist = np.count_nonzero(ha != hb)
    return 1.0 - (dist / ha.size)


# ----------------------------
# Similarity
# ----------------------------
def compute_similarity(base: np.ndarray, cand: np.ndarray, w_ssim: float, w_iou: float, w_phash: float):
    cand_aligned = align_candidate_to_base(base, cand)

    base_c = enhance_contrast(base)
    cand_c = enhance_contrast(cand_aligned)

    ssim_val = ssim(base_c, cand_c, data_range=255)

    base_ink = binarize_ink(base)
    cand_ink = binarize_ink(cand_aligned)
    iou_val = iou(base_ink, cand_ink)

    ph_val = phash_similarity(base_c, cand_c)

    combined = (w_ssim * ssim_val) + (w_iou * iou_val) + (w_phash * ph_val)
    score_100 = 100.0 * float(np.clip(combined, 0.0, 1.0))

    return {
        "ssim": float(ssim_val),
        "ink_iou": float(iou_val),
        "phash_sim": float(ph_val),
        "score_0_100": score_100,
        "aligned": cand_aligned,
        "ink_mask": cand_ink,
    }


# ----------------------------
# UI
# ----------------------------
st.title("🖊️ Drawing Similarity Comparator")
st.caption("Upload a target/base image and two drawings. The app aligns each drawing to the target and scores similarity.")

with st.sidebar:
    st.header("Uploads")
    base_file = st.file_uploader("Target / Base image", type=["png", "jpg", "jpeg"])
    a_file = st.file_uploader("Drawing A", type=["png", "jpg", "jpeg"])
    b_file = st.file_uploader("Drawing B", type=["png", "jpg", "jpeg"])

    st.divider()
    st.header("Scoring weights")
    st.caption("Weights must sum to 1.0 (the app will auto-normalize if they don’t).")
    w_ssim = st.slider("SSIM weight", 0.0, 1.0, 0.50, 0.01)
    w_iou = st.slider("Ink IoU weight", 0.0, 1.0, 0.35, 0.01)
    w_ph = st.slider("pHash weight", 0.0, 1.0, 0.15, 0.01)

    total = w_ssim + w_iou + w_ph
    if total <= 0:
        w_ssim, w_iou, w_ph = 0.5, 0.35, 0.15
    else:
        w_ssim, w_iou, w_ph = w_ssim / total, w_iou / total, w_ph / total

    st.caption(f"Normalized weights → SSIM={w_ssim:.2f}, IoU={w_iou:.2f}, pHash={w_ph:.2f}")

run_btn = st.button("Compute similarity", type="primary", use_container_width=True)

if not (base_file and a_file and b_file):
    st.info("Upload all three images to begin.")
    st.stop()

# Decode images (note: file_uploader streams must be re-read; decode_image consumes bytes)
try:
    base = decode_image(base_file)
    cand_a = decode_image(a_file)
    cand_b = decode_image(b_file)
except Exception as e:
    st.error(str(e))
    st.stop()

# Normalize to common canvas
H = max(base.shape[0], cand_a.shape[0], cand_b.shape[0])
W = max(base.shape[1], cand_a.shape[1], cand_b.shape[1])
target_hw = (H, W)

base_n = normalize_to_canvas(base, target_hw)
a_n = normalize_to_canvas(cand_a, target_hw)
b_n = normalize_to_canvas(cand_b, target_hw)

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("Target / Base")
    st.image(base_n, clamp=True, use_container_width=True)
with col2:
    st.subheader("Drawing A")
    st.image(a_n, clamp=True, use_container_width=True)
with col3:
    st.subheader("Drawing B")
    st.image(b_n, clamp=True, use_container_width=True)

if not run_btn:
    st.stop()

with st.spinner("Aligning + scoring..."):
    res_a = compute_similarity(base_n, a_n, w_ssim, w_iou, w_ph)
    res_b = compute_similarity(base_n, b_n, w_ssim, w_iou, w_ph)

winner = "Drawing A" if res_a["score_0_100"] >= res_b["score_0_100"] else "Drawing B"

st.divider()
st.subheader("Results")

rcol1, rcol2 = st.columns(2)

def render_metrics(label: str, res: dict):
    st.markdown(f"### {label}")
    st.metric("Score (0–100)", f"{res['score_0_100']:.2f}")
    st.write(
        {
            "ssim": round(res["ssim"], 4),
            "ink_iou": round(res["ink_iou"], 4),
            "phash_sim": round(res["phash_sim"], 4),
        }
    )

with rcol1:
    render_metrics("Drawing A", res_a)
with rcol2:
    render_metrics("Drawing B", res_b)

st.success(f"🏆 Winner: **{winner}**")

# Visual diagnostics
st.divider()
st.subheader("Alignment diagnostics (optional, but helpful)")

dcol1, dcol2 = st.columns(2)

with dcol1:
    st.markdown("#### Drawing A aligned to target")
    st.image(res_a["aligned"], clamp=True, use_container_width=True)
    st.markdown("#### Drawing A ink mask")
    st.image((res_a["ink_mask"] * 255).astype(np.uint8), clamp=True, use_container_width=True)

with dcol2:
    st.markdown("#### Drawing B aligned to target")
    st.image(res_b["aligned"], clamp=True, use_container_width=True)
    st.markdown("#### Drawing B ink mask")
    st.image((res_b["ink_mask"] * 255).astype(np.uint8), clamp=True, use_container_width=True)