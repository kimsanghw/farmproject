import os
from langchain_openai import ChatOpenAI

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

def get_llm():
    return ChatOpenAI(model=OPENAI_MODEL, temperature=0.2)

def build_chat_prompt(user_message: str, diagnosis: dict, evidence_docs: list[dict], history: list[dict]) -> str:
    # 근거 문서를 너무 길게 넣지 않도록 snippet만
    ev_text = "\n".join(
        [f"- ({d.get('source','')}) {d.get('title','')}: {d.get('snippet','')}" for d in evidence_docs[:5]]
    )

    hist_text = "\n".join([f"{m['role']}: {m['content']}" for m in history[-8:]]) if history else ""

    return f"""
너는 농업 병해 진단 후 상담 챗봇이다.
아래 '진단 결과'와 '근거 문서' 범위 안에서만 답변하고, 근거가 부족하면 추가 확인 질문을 한다.
사용자가 안전하게 대응할 수 있도록 단계적으로 안내한다.
과장하거나 확정하지 말고, 필요한 경우 '현장 확인/전문가 상담'을 권장한다.

[진단 결과]
- label: {diagnosis.get('label')}
- label_ko: {diagnosis.get('label_ko')}
- prob: {diagnosis.get('prob')}
- source_model: {diagnosis.get('source_model')}

[이전 대화]
{hist_text}

[근거 문서]
{ev_text}

[사용자 질문]
{user_message}

출력 형식:
1) 답변(친절한 한국어)
2) 추가 확인 질문 1~3개(필요할 때만)
""".strip()
