import os
import threading
import asyncio
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from google import genai

load_dotenv()  # loads .env in project root

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("Set GOOGLE_API_KEY in your environment or .env file")

# init genai client
client = genai.Client(api_key=GOOGLE_API_KEY)
MODEL_NAME = "gemini-2.5-flash-lite"  # better streaming than 2.5-flash

app = FastAPI()

# allow local dev origins (adjust in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    # optional: serve your templates/index.html if you have it
    if os.path.exists("templates/index.html"):
        return HTMLResponse(open("templates/index.html", "r", encoding="utf-8").read())
    return {"ok": True}

@app.get("/stream_test")
async def stream_test():
    """Test SSE endpoint that streams character by character"""
    async def test_stream():
        yield ": init\n\n"
        test_message = "Hello! This is a test of character-by-character streaming. Each character should appear immediately."
        for i, char in enumerate(test_message):
            yield f"data: {char}\n\n"
            await asyncio.sleep(0.05)  # 50ms delay between characters
        yield "event: done\ndata: [DONE]\n\n"
    
    return StreamingResponse(
        test_stream(),
        media_type="text/event-stream",
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@app.get("/stream_chat")
async def stream_chat(message: str):
    """
    SSE endpoint that streams chunks from genai.Client.models.generate_content_stream
    """

    async def event_stream():
        # Use asyncio.Queue and thread-safe scheduling to minimize latency
        loop = asyncio.get_running_loop()
        async_q: asyncio.Queue = asyncio.Queue()
        SENTINEL = ("sentinel", None)
        
        # robustly extract text from various chunk shapes
        def extract_text(obj):
            # direct text attribute
            t = getattr(obj, "text", None)
            if t:
                return t
            # nested candidates -> content.parts[].text
            try:
                candidates = getattr(obj, "candidates", None) or []
                for c in candidates:
                    # candidate delta form
                    delta = getattr(c, "delta", None)
                    if delta is not None:
                        dt = getattr(delta, "text", None)
                        if dt:
                            return dt
                        dparts = getattr(delta, "parts", None) or []
                        texts = [getattr(p, "text", None) for p in dparts if getattr(p, "text", None)]
                        if texts:
                            return "".join(texts)
                    # normal content parts
                    content = getattr(c, "content", None)
                    if content is not None:
                        parts = getattr(content, "parts", None) or []
                        texts = [getattr(p, "text", None) for p in parts if getattr(p, "text", None)]
                        if texts:
                            return "".join(texts)
            except Exception:
                pass
            # top-level delta
            delta = getattr(obj, "delta", None)
            if delta is not None:
                dt = getattr(delta, "text", None)
                if dt:
                    return dt
                dparts = getattr(delta, "parts", None) or []
                texts = [getattr(p, "text", None) for p in dparts if getattr(p, "text", None)]
                if texts:
                    return "".join(texts)
            return None

        def worker():
            try:
                # blocking streaming call (runs in thread)
                response_iter = client.models.generate_content_stream(
                    model=MODEL_NAME,
                    contents=[message],
                )
                sent_so_far = ""
                for chunk in response_iter:
                    # Debug: log chunk structure
                    print(f"DEBUG: chunk type={type(chunk)}, attrs={dir(chunk)}")
                    text = extract_text(chunk)
                    print(f"DEBUG: extracted text='{text}' (len={len(text) if text else 0})")
                    
                    # sometimes chunk may have other fields; skip if empty
                    if text:
                        # emit only the newly arrived suffix to avoid re-sending full cumulative text
                        new_piece = text
                        if sent_so_far and text.startswith(sent_so_far):
                            new_piece = text[len(sent_so_far):]
                        sent_so_far = text if len(text) >= len(sent_so_far) else sent_so_far
                        print(f"DEBUG: sending new_piece='{new_piece}' (len={len(new_piece)})")
                        if new_piece:
                            # If chunk is large, split it character by character for smoother streaming
                            if len(new_piece) > 10:
                                for char in new_piece:
                                    loop.call_soon_threadsafe(async_q.put_nowait, ("data", char))
                                    # Small delay to simulate token-by-token streaming
                                    import time
                                    time.sleep(0.01)
                            else:
                                loop.call_soon_threadsafe(async_q.put_nowait, ("data", new_piece))
                # normal completion
                loop.call_soon_threadsafe(async_q.put_nowait, ("done", None))
            except Exception as exc:
                # send error marker
                loop.call_soon_threadsafe(async_q.put_nowait, ("error", str(exc)))
            finally:
                loop.call_soon_threadsafe(async_q.put_nowait, SENTINEL)

        # start worker thread
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        # send an immediate comment to force flush and establish the stream quickly
        yield ": init\n\n"
        while True:
            # await next item without polling
            item = await async_q.get()
            if item == SENTINEL:
                break
            kind, payload = item
            if kind == "data":
                # SSE format — each chunk as a data event
                yield f"data: {payload}\n\n"
            elif kind == "error":
                yield f"event: error\ndata: {payload}\n\n"
                break
            elif kind == "done":
                yield "event: done\ndata: [DONE]\n\n"
                break

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            # disables proxy buffering on some servers (e.g., nginx)
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)