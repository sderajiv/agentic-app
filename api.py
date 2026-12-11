"""HTTP wrapper around the agent: this is what gets deployed."""
import logging
import os
import secrets
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from agent_free import run_agent
load_dotenv()  # for local dev, load .env file into os.environ
log = logging.getLogger("agent-api")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="AI Agent API", version="1.0.1")


class ChatRequest(BaseModel):
    task: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    answer: str


@app.get("/")
def root():
    """Basic info for humans and health checks."""
    return {"name": "AI Agent API", "version": "1.0.1", "status": "ok"}

@app.get("/health")
def health():
    """Liveness probe: platforms and CI call this to know the app is up."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, x_api_key: str | None = Header(default=None)):
    expected = os.getenv("APP_API_KEY")
    if not expected:
        raise HTTPException(503, "Server not configured (APP_API_KEY missing)")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(401, "Invalid or missing X-API-Key")

    try:
        answer = run_agent(req.task, verbose=False)
    except (Exception, SystemExit):          # SystemExit: missing LLM key
        log.exception("agent failed")
        raise HTTPException(502, "Agent or LLM provider error")
    log.info("chat ok, task_len=%d", len(req.task))
    return ChatResponse(answer=answer)


