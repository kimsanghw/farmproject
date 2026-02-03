import time
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf

from app.infer.preprocess import preprocess_pil
from app.infer.labels import CLASSES, to_korean
from app.infer.loader import MODEL_ID

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return (e / (e.sum() + 1e-12)).astype(np.float32)

def _ensure_prob_vector(raw: np.ndarray) -> np.ndarray:
    """
    모델 출력이 softmax 확률이 아닐 수도 있어 방어:
    - 합이 1 근처가 아니면 softmax 적용
    """
    p = raw.astype(np.float32)
    s = float(np.sum(p))
    if not np.isfinite(s) or s <= 0:
        return _softmax(p)
    # 확률이면 대략 1.0 근처
    if abs(s - 1.0) > 0.05:
        return _softmax(p)
    # 음수가 있으면 logits일 가능성
    if np.min(p) < 0:
        return _softmax(p)
    return p

def confidence_metrics(probs: np.ndarray) -> dict:
    p = probs.astype(np.float64)
    s = float(p.sum())
    if not np.isfinite(s) or s <= 0:
        p = np.ones_like(p, dtype=np.float64) / len(p)
    else:
        p = p / (s + 1e-12)

    idx = np.argsort(p)[::-1]
    p1, p2 = float(p[idx[0]]), float(p[idx[1]])
    margin = p1 - p2
    entropy = float(-(p * np.log(p + 1e-12)).sum())
    return {
        "top1_index": int(idx[0]),
        "top2_index": int(idx[1]),
        "top1_prob": p1,
        "top2_prob": p2,
        "margin": margin,
        "entropy": entropy,
    }

def topk_items(probs: np.ndarray, top_k: int) -> list[dict]:
    top_k = max(1, min(int(top_k), len(probs)))
    idxs = np.argsort(probs)[::-1][:top_k]
    out = []
    for i in idxs:
        label_en = CLASSES[i] if i < len(CLASSES) else f"class_{i}"
        out.append({
            "label": label_en,
            "label_ko": to_korean(label_en),
            "prob": float(probs[i]),
            "index": int(i),
        })
    return out

def predict_single(
    model: tf.keras.Model,
    img: Image.Image,
    prep_mode="v3",
    resize_mode="pad",
    crop_ratio=None,
    use_leaf_mask=False,
    image_size=(380, 380),
) -> np.ndarray:
    x = preprocess_pil(
        img,
        image_size=image_size,
        prep_mode=prep_mode,
        resize_mode=resize_mode,
        crop_ratio=crop_ratio,
        use_leaf_mask=use_leaf_mask,
    )
    raw = model.predict(x, verbose=0)[0]
    return _ensure_prob_vector(raw)

def predict_ensemble(
    model: tf.keras.Model,
    img: Image.Image,
    prep_mode="v3",
    resize_mode="pad",
    crop_candidates=None,
    use_leaf_mask=False,
    image_size=(380, 380),
) -> np.ndarray:
    if crop_candidates is None:
        crop_candidates = [None, 0.95, 0.90]

    probs_list = []
    for cr in crop_candidates:
        probs_list.append(
            predict_single(
                model,
                img,
                prep_mode=prep_mode,
                resize_mode=resize_mode,
                crop_ratio=cr,
                use_leaf_mask=use_leaf_mask,
                image_size=image_size,
            )
        )
    avg = np.mean(np.stack(probs_list, axis=0), axis=0)
    return avg.astype(np.float32)

def predict_from_bytes(
    model: tf.keras.Model,
    image_bytes: bytes,
    top_k: int = 5,
    prep_mode: str = "v3",
    resize_mode: str = "pad",
    crop_ratio: float | None = None,
    use_ensemble: bool = False,
    ensemble_crops: list[float | None] | None = None,
    use_leaf_mask: bool = False,
    image_size=(380, 380),
) -> dict:
    t0 = time.time()
    img = Image.open(BytesIO(image_bytes)).convert("RGB")

    if use_ensemble:
        probs = predict_ensemble(
            model,
            img,
            prep_mode=prep_mode,
            resize_mode=resize_mode,
            crop_candidates=ensemble_crops,
            use_leaf_mask=use_leaf_mask,
            image_size=image_size,
        )
    else:
        probs = predict_single(
            model,
            img,
            prep_mode=prep_mode,
            resize_mode=resize_mode,
            crop_ratio=crop_ratio,
            use_leaf_mask=use_leaf_mask,
            image_size=image_size,
        )

    conf = confidence_metrics(probs)
    items = topk_items(probs, top_k)

    elapsed_ms = int((time.time() - t0) * 1000)
    best = items[0]

    return {
        "model": MODEL_ID,
        "best": best,
        "topk": items,
        "confidence": conf,
        "meta": {
            "latency_ms": elapsed_ms,
            "prep_mode": prep_mode,
            "resize_mode": resize_mode,
            "crop_ratio": crop_ratio,
            "use_ensemble": use_ensemble,
            "ensemble_crops": ensemble_crops,
            "use_leaf_mask": use_leaf_mask,
            "image_size": list(image_size),
        },
    }
