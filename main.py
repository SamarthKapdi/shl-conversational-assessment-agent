from fastapi import FastAPI
import uvicorn

from agent import process_chat
from models import ChatRequest, ChatResponse, Recommendation


app = FastAPI()


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return process_chat(request.messages)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)