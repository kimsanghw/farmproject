# orchestrator/app/api/routes.py
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from app.graph.builder import get_graph  
from app.utils.image_io import ensure_image_bytes  

router = APIRouter()

@router.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=10),
):
    # 1) 파일 타입 검증
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="image/* 파일만 허용")

    # 2) bytes 읽기
    img_bytes = await image.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="빈 파일")

    # 3) (옵션) 크기 제한 (예: 10MB)
    if len(img_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="파일이 너무 큽니다(10MB 제한)")

    # 4) LangGraph에 넘기기 (bytes 그대로)
    graph = get_graph()
    state_in = {
        "image_bytes": img_bytes,
        "top_k": top_k,
    }
    result = graph.invoke(state_in)

    return result
