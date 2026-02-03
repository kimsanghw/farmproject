from typing import Any, Dict, List, Tuple

from app.graph.state import AnalyzeState
from app.services.model_client import predict_model


def _extract_topk(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    모델 서비스 응답에서 topk 리스트를 뽑아내는 함수.
    너 모델 서비스가 어떤 형태로 주는지 100% 확정이 없어서
    흔히 쓰는 키들을 순서대로 시도함.
    """
    for key in ("topk", "predictions", "results"):
        v = result.get(key)
        if isinstance(v, list):
            return v
    return []


def _score_from_topk(topk: List[Dict[str, Any]]) -> Tuple[float, float]:
    """
    top1_prob, margin(top1-top2)
    topk 항목의 확률 키도 여러가지일 수 있어(prob, score, confidence).
    """
    def prob(item: Dict[str, Any]) -> float:
        for k in ("prob", "probability", "score", "confidence"):
            if k in item:
                try:
                    return float(item[k])
                except Exception:
                    pass
        return 0.0

    if not topk:
        return 0.0, 0.0

    p1 = prob(topk[0])
    p2 = prob(topk[1]) if len(topk) > 1 else 0.0
    return p1, (p1 - p2)


def _decide(p1: float, margin: float, thresholds: Dict[str, float]) -> str:
    confident_min_prob = float(thresholds.get("confident_min_prob", 0.65))
    confident_min_margin = float(thresholds.get("confident_min_margin", 0.15))
    reject_min_prob = float(thresholds.get("reject_min_prob", 0.35))

    if p1 < reject_min_prob:
        return "REJECT"
    if (p1 >= confident_min_prob) and (margin >= confident_min_margin):
        return "CONFIDENT"
    return "UNCERTAIN"


async def run_selected_model(state: AnalyzeState) -> AnalyzeState:
    """
      target_model만 호출해서 state["liriope"] 또는 state["wambugu"]에 저장
    """
    target = state["target_model"]
    result = await predict_model(
        model_name=target,
        image_bytes=state["image_bytes"],
        image_mime=state["image_mime"],
        top_k=int(state.get("top_k", 5)),
    )
    state[target] = result
    return state


async def decide_and_finalize(state: AnalyzeState) -> AnalyzeState:
    """
    모델 결과에서 top1/margin을 계산해 decision과 final을 구성
    """
    target = state["target_model"]
    result = state.get(target, {}) or {}

    topk = _extract_topk(result)
    p1, margin = _score_from_topk(topk)

    thresholds = state.get("thresholds", {}) or {}
    decision = _decide(p1, margin, thresholds)

    # final 표준화(최소)
    best = topk[0] if topk else {}
    final = {
        "target_model": target,
        "top1_prob": p1,
        "margin": margin,
        "label": best.get("label") or best.get("class") or best.get("name"),
        "raw": best,
    }

    state["decision"] = decision  # type: ignore
    state["final"] = final
    state.setdefault("evidence", [])
    state.setdefault("meta", {})
    state["meta"]["top1_prob"] = p1
    state["meta"]["margin"] = margin
    return state
