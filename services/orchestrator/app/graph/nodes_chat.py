import time
from app.graph.state import ChatState
from app.services.retriever import retrieve
from app.services.llm import get_llm, build_chat_prompt

def node_retrieve_for_chat(state: ChatState) -> ChatState:
    diagnosis = state.get("diagnosis", {}) or {}
    label_ko = (diagnosis.get("label_ko") or "").strip()
    crop_id = diagnosis.get("crop_id")
    user_message = state["user_message"]

    parts = []
    if crop_id is not None:
        parts.append(f"crop_id:{crop_id}")
    if label_ko:
        parts.append(label_ko)
    parts.append(user_message)

    q = " ".join(parts)
    state["evidence"] = retrieve(q, top_n=5)
    return state


def node_generate_answer(state: ChatState) -> ChatState:
    t0 = time.time()
    llm = get_llm()

    history = (state.get("history", []) or [])[-10:]

    prompt = build_chat_prompt(
        user_message=state["user_message"],
        diagnosis=state.get("diagnosis", {}) or {},
        evidence_docs=state.get("evidence", []) or [],
        history=history,
    )

    try:
        resp = llm.invoke(prompt)
        text = resp.content if hasattr(resp, "content") else str(resp)
    except Exception as e:
        text = "지금 답변 생성에 실패했습니다. 잠시 후 다시 시도해 주세요."
        state.setdefault("meta", {})
        state["meta"]["llm_error"] = str(e)

    state["answer"] = text
    state.setdefault("meta", {})
    state["meta"]["latency_ms_llm"] = int((time.time() - t0) * 1000)
    return state
