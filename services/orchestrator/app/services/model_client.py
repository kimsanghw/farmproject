from typing import Any, Dict, Optional
import httpx

from app.services.capabilities import ModelName, get_predict_url


# 요청마다 클라이언트 새로 만들면 느려서 전역 재사용 권장
_CLIENT: Optional[httpx.AsyncClient] = None

def get_http_client() -> httpx.AsyncClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = httpx.AsyncClient(timeout=httpx.Timeout(60.0))
    return _CLIENT


async def predict_model(
    model_name: ModelName,
    image_bytes: bytes,
    image_mime: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    model-liriope / model-wambugu 의 /predict 엔드포인트 호출.
    - 모델 서비스의 응답 JSON 구조는 그대로 반환(패스스루).
    """
    url = get_predict_url(model_name)
    client = get_http_client()

    files = {
        "image": ("image", image_bytes, image_mime),
    }
    data = {
        "top_k": str(top_k),
    }

    resp = await client.post(url, files=files, data=data)
    if resp.status_code != 200:
        raise RuntimeError(f"{model_name} predict failed: {resp.status_code} {resp.text}")

    return resp.json()


