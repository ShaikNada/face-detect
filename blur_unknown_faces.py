import argparse
from glob import glob
from os.path import exists
from pathlib import Path
import cv2 as cv
import numpy as np
import openvino as ov

# ---- defaults ----
DEFAULT_IMG_PATH = "photos/crowd_image.jpg"
DEFAULT_KNOWN = [
    "photos/known_person1.png",
    "photos/known_person2.png",
    "photos/known_person3.png",
    "photos/known_person4.png",
]
DEVICE = "CPU"
CONF_THRESH = 0.60
SIMILARITY_THRESH = 0.78
PADDING_RATIO = 0.05
BLUR_KSIZE_DEFAULT = 51
FD_SIZE = (300, 300)
FR_SIZE = (128, 128)

# ---- utils ----
def clamp(v, lo, hi): return max(lo, min(v, hi))
def make_odd(n): return n if (n % 2 == 1) else (n + 1)
def resize_to_max(img, max_side=1600):
    h, w = img.shape[:2]
    m = max(h, w)
    if max_side is None or max_side <= 0 or m <= max_side:
        return img, 1.0
    scale = max_side / float(m)
    new_w, new_h = int(w * scale), int(h * scale)
    small = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA)
    return small, scale
def expand_box(x1, y1, x2, y2, pad, W, H):
    w = x2 - x1; h = y2 - y1
    x1 = clamp(int(x1 - pad * w), 0, W - 1)
    y1 = clamp(int(y1 - pad * h), 0, H - 1)
    x2 = clamp(int(x2 + pad * w), 0, W - 1)
    y2 = clamp(int(y2 + pad * h), 0, H - 1)
    return x1, y1, x2, y2
def cosine_similarity(a, b, eps=1e-8):
    a = a / (np.linalg.norm(a) + eps)
    b = b / (np.linalg.norm(b) + eps)
    return float(np.dot(a, b))
def find_model_xml(name: str) -> str:
    hits = []
    hits += glob(f"intel/{name}/FP16/{name}.xml")
    if not hits: hits += glob(f"**/{name}.xml", recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not find {name}.xml. Run omz_downloader/omz_converter or fix the path.")
    return str(Path(hits[0]).resolve())

# ---- openvino setup ----
def build_models():
    core = ov.Core()
    fd_xml = find_model_xml("face-detection-retail-0004")
    fr_xml = find_model_xml("face-reidentification-retail-0095")
    assert exists(fd_xml) and exists(fd_xml.replace(".xml", ".bin")), "Detector IR missing"
    assert exists(fr_xml) and exists(fr_xml.replace(".xml", ".bin")), "Re-ID IR missing"
    fd_comp = core.compile_model(core.read_model(fd_xml), DEVICE)
    fr_comp = core.compile_model(core.read_model(fr_xml), DEVICE)
    return (fd_comp, fd_comp.inputs[0]), (fr_comp, fr_comp.inputs[0])

# ---- inference helpers ----
def detect_faces_bboxes(img_bgr, fd_comp, fd_input):
    H, W = img_bgr.shape[:2]
    blob = cv.resize(img_bgr, FD_SIZE).transpose(2, 0, 1)[None].astype(np.float32)
    req = fd_comp.create_infer_request(); req.set_tensor(fd_input, ov.Tensor(blob)); req.infer()
    out = req.get_output_tensor(0).data  # [1,1,N,7]
    boxes = []
    for det in out[0, 0]:
        conf = float(det[2])
        if conf < CONF_THRESH: continue
        x1 = int(det[3] * W); y1 = int(det[4] * H); x2 = int(det[5] * W); y2 = int(det[6] * H)
        x1 = clamp(x1, 0, W - 1); y1 = clamp(y1, 0, H - 1); x2 = clamp(x2, 0, W - 1); y2 = clamp(y2, 0, H - 1)
        if x2 > x1 and y2 > y1: boxes.append((x1, y1, x2, y2, conf))
    return boxes

def embed_face(img_bgr_crop, fr_comp, fr_input):
    face128 = cv.resize(img_bgr_crop, FR_SIZE, interpolation=cv.INTER_LINEAR)
    blob = face128.transpose(2, 0, 1)[None].astype(np.float32)  # 0..255 float32
    req = fr_comp.create_infer_request(); req.set_tensor(fr_input, ov.Tensor(blob)); req.infer()
    return req.get_output_tensor(0).data.squeeze().astype(np.float32)

def compute_known_embeddings(paths, fd_comp, fd_input, fr_comp, fr_input):
    embs = []
    for p in paths:
        img = cv.imread(p)
        if img is None: print(f"[WARN] Could not read known face image: {p}"); continue
        boxes = detect_faces_bboxes(img, fd_comp, fd_input)
        if not boxes: print(f"[WARN] No face detected in known image: {p}"); continue
        boxes.sort(key=lambda b: (b[4], (b[2]-b[0])*(b[3]-b[1])), reverse=True)
        x1, y1, x2, y2, _ = boxes[0]
        x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, PADDING_RATIO, img.shape[1], img.shape[0])
        crop = img[y1:y2, x1:x2]
        if crop.size == 0: print(f"[WARN] Empty crop for {p}"); continue
        embs.append(embed_face(crop, fr_comp, fr_input))
    return embs

def is_known(emb, known_embs, thresh):
    if not known_embs: return False, []
    sims = [cosine_similarity(emb, k) for k in known_embs]
    return (max(sims) >= thresh), sims

# ---- main ----
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=DEFAULT_IMG_PATH)
    parser.add_argument("--known", nargs="+", default=DEFAULT_KNOWN)
    parser.add_argument("--out", default="out_protected.jpg")
    parser.add_argument("--max-side", type=int, default=1600, help="Downscale input so max(H,W)=this (0 disables)")
    parser.add_argument("--save-small-side", type=int, default=0, help="Additionally save a smaller output copy (0 disables)")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    assert exists(args.image), f"Image not found: {args.image}"
    (fd_comp, fd_input), (fr_comp, fr_input) = build_models()

    img = cv.imread(args.image); assert img is not None
    if args.max_side and args.max_side > 0:
        img, _ = resize_to_max(img, args.max_side)
    H, W = img.shape[:2]

    known_embs = compute_known_embeddings(args.known, fd_comp, fd_input, fr_comp, fr_input)
    if not known_embs: print("[WARN] No usable known face embeddings; everything will be blurred.")

    boxes = detect_faces_bboxes(img, fd_comp, fd_input)
    out_img = img.copy()

    for (x1, y1, x2, y2, conf) in boxes:
        ex1, ey1, ex2, ey2 = expand_box(x1, y1, x2, y2, PADDING_RATIO, W, H)
        crop = img[ey1:ey2, ex1:ex2]
        if crop.size == 0: continue
        emb = embed_face(crop, fr_comp, fr_input)
        known_flag, sims = is_known(emb, known_embs, SIMILARITY_THRESH)
        if args.debug and sims: print(f"det_conf={conf:.2f}  max_sim={max(sims):.3f}  sims={[f'{s:.3f}' for s in sims]}")

        if known_flag:
            box_color  = (0, 255, 0)   # green
            text_color = (0, 255, 0)   # green
            label = "known"
        else:
            roi = out_img[y1:y2, x1:x2]
            if roi.size != 0:
                rh, rw = roi.shape[:2]
                k = max(3, make_odd(min(BLUR_KSIZE_DEFAULT, rh, rw)))
                out_img[y1:y2, x1:x2] = cv.GaussianBlur(roi, (k, k), 0)
            box_color  = (0, 0, 255)   # red
            text_color = (0, 0, 255)   # red
            label = "unknown"

        # draw box
        cv.rectangle(out_img, (x1, y1), (x2, y2), box_color, 2)

        # draw label (white outline + colored text for readability)
        org = (x1, max(0, y1 - 8))
        cv.putText(out_img, label, org, cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv.LINE_AA)  # outline
        cv.putText(out_img, label, org, cv.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1, cv.LINE_AA)       # fill

    print(f"Detected faces: {len(boxes)}")
    cv.imwrite(args.out, out_img)
    if args.save_small_side and args.save_small_side > 0:
        small, _ = resize_to_max(out_img, args.save_small_side)
        cv.imwrite("out_protected_small.jpg", small, [cv.IMWRITE_JPEG_QUALITY, 90])
        print("Also saved: out_protected_small.jpg")

    # smaller on-screen preview (doesn't affect saved files)
    preview, _ = resize_to_max(out_img, 1000)  # tweak preview size here
    cv.namedWindow("Protected faces", cv.WINDOW_NORMAL)
    cv.imshow("Protected faces", preview)
    cv.waitKey(0); cv.destroyAllWindows()
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
