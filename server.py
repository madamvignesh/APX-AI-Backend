import logging
import os
import uuid
from pathlib import Path

import google.generativeai as genai
from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("apx_ai")


def get_secret(key: str) -> str | None:
    """Read a secret from the environment or Render's secret-file directory."""
    value = os.getenv(key)
    if value:
        return value.strip()

    secret_path = Path(f"/etc/secrets/{key}")
    if secret_path.is_file():
        try:
            return secret_path.read_text(encoding="utf-8").strip()
        except OSError:
            logger.exception("Could not read secret file for %s", key)

    return None


GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

# Configure the SDK once. Do not make network calls while importing the app.
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    logger.warning("GEMINI_API_KEY is not configured; chat requests will return 503.")

app = FastAPI(title="APX AI Backend", version="1.1.0")
api_router = APIRouter(prefix="/api")


class ChatMessage(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = Field(default=None, max_length=128)


class ChatResponse(BaseModel):
    response: str
    conversation_id: str


class ContactForm(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    email: str = Field(min_length=3, max_length=320)
    message: str = Field(min_length=1, max_length=10000)


def generate_gemini_response(message: str) -> str:
    """Call Gemini outside the async event loop."""
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=(
            "You are APX AI, an emergency first-aid information assistant. "
            "For emergencies, tell the user to contact local emergency services "
            "immediately, give concise and cautious first-aid guidance, and never "
            "claim to dispatch help or replace a medical professional. "
            "For ordinary greetings or general questions, respond naturally and "
            "helpfully. Do not force every response into an emergency scenario."
        ),
    )
    result = model.generate_content(message)
    answer = getattr(result, "text", None)

    if not answer or not answer.strip():
        raise RuntimeError("The AI provider returned an empty response.")

    return answer.strip()


@api_router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(msg: ChatMessage):
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="The AI service is not configured. Please try again later.",
        )

    try:
        answer = await run_in_threadpool(generate_gemini_response, msg.message)
        return ChatResponse(
            response=answer,
            conversation_id=msg.conversation_id or str(uuid.uuid4()),
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Gemini chat request failed")
        raise HTTPException(
            status_code=502,
            detail="The AI service could not generate a response. Please try again.",
        )


@api_router.post("/contact")
async def contact(form: ContactForm):
    # Contact persistence/email delivery is not implemented in this service yet.
    logger.info("Contact form received from %s", form.email)
    return {
        "success": True,
        "message": "Thank you! Your message was received.",
    }


@app.get("/")
async def root():
    # Liveness only: this endpoint must not depend on an external AI provider.
    return {"message": "APX AI Backend is running", "status": "active"}


@app.get("/api")
async def root_index():
    return {"message": "APX AI Backend is running", "docs": "/docs"}


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "ai_configured": bool(GEMINI_API_KEY),
        "model": GEMINI_MODEL,
    }


cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
        allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

app.include_router(api_router)
