import time
from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from pydantic import BaseModel

from app.graph.builder import get_analyze_graph, get_chat_graph
from app.services.capabilities import route_model_by_crop_id
from app.storage.memory_store import new_conversation_id, save_diagnosis, append_message, get_context

router = APIRouter()

MAX_BYTES = 10 * 1024 * 1024

@router.get("/health")
def health():
    return {"ok": True, "service": "orchestrator"}

@router.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    crop_id: int = Form(...),   
    top_k: int = Form(5),       
):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="image/* 파일만 허용")

    img_bytes = await image.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="빈 파일")

    if len(img_bytes) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="파일이 너무 큽니다(10MB 제한)")

    # crop_id → target_model
    try:
        target_model = route_model_by_crop_id(crop_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    t0 = time.time()
    graph = get_analyze_graph()

    conv_id = new_conversation_id()

    state_in = {
        "request_id": conv_id,
        "crop_id": crop_id,
        "target_model": target_model,
        "image_bytes": img_bytes,
        "image_mime": image.content_type,
        "top_k": top_k,
        "thresholds": {
            "confident_min_prob": 0.65,
            "confident_min_margin": 0.15,
            "reject_min_prob": 0.35
        },
        "llm": {"enabled": False}
    }

    out = await graph.ainvoke(state_in)
    out.setdefault("meta", {})
    out["meta"]["latency_ms_total"] = int((time.time() - t0) * 1000)

    # 대화 컨텍스트 저장 (후속 질문용)
    save_diagnosis(conv_id, out.get("final", {}), out.get("evidence", []))
    append_message(conv_id, "system", f"진단결과: {out.get('final', {})}")

    # 선택된 모델 결과만 내려도 충분
    return {
        "conversation_id": conv_id,
        "crop_id": crop_id,
        "target_model": target_model,
        "decision": out.get("decision"),
        "model_result": out.get(target_model),   # liriope 또는 wambugu 결과만
        "final": out.get("final"),
        "evidence": out.get("evidence"),
        "meta": out.get("meta"),
    }


class ChatRequest(BaseModel):
    conversation_id: str
    message: str


@router.post("/chat")
async def chat(req: ChatRequest):
    ctx = get_context(req.conversation_id)
    if not ctx:
        raise HTTPException(status_code=404, detail="conversation_id를 찾을 수 없습니다")

    diagnosis = ctx.get("diagnosis", {}) or {}
    history = ctx.get("messages", []) or []

    graph = get_chat_graph()

    append_message(req.conversation_id, "user", req.message)

    state_in = {
        "conversation_id": req.conversation_id,
        "user_message": req.message,
        "diagnosis": diagnosis,
        "history": history,
    }
    out = await graph.ainvoke(state_in)

    answer = out.get("answer", "")
    append_message(req.conversation_id, "assistant", answer)

    return {
        "conversation_id": req.conversation_id,
        "answer": answer,
        "citations": out.get("evidence", []),
        "meta": out.get("meta", {}),
    }
