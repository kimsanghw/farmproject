from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(title="orchestrator")
app.include_router(router)

# 필요하면 startup에서 워밍업/헬스체크 호출 같은 것도 가능
