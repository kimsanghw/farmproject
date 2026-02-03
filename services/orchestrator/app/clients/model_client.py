import os
import httpx

LIRIOPE_URL = os.getenv("LIRIOPE_URL", "http://localhost:8010/predict")
WAMBUGU_URL = os.getenv("WAMBUGU_URL", "http://localhost:8020/predict")

async def call_predict(url: str, image_bytes: bytes, image_mime: str = "image/jpeg", params: dict | None = None) -> dict:
    files = {"image": ("image.jpg", image_bytes, image_mime)}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(url, files=files, params=params or {})
        r.raise_for_status()
        return r.json()

async def predict_liriope(image_bytes: bytes, image_mime: str, top_k: int, options: dict | None = None) -> dict:
    params = {"top_k": top_k}
    # options를 query로 넘기고 싶으면 여기에서 params에 합쳐도 됨
    if options:
        # 예: {"prep_mode":"v3","resize_mode":"pad","use_ensemble":False}
        params.update({k: v for k, v in options.items() if v is not None})
    return await call_predict(LIRIOPE_URL, image_bytes, image_mime, params=params)

async def predict_wambugu(image_bytes: bytes, image_mime: str, top_k: int) -> dict:
    params = {"top_k": top_k}
    return await call_predict(WAMBUGU_URL, image_bytes, image_mime, params=params)
