"""CNN Forge API entry point:  uvicorn server:app --port 8000

(The legacy MLP backend lives in main.py and is kept untouched for reference.)
"""
import logging
import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api import catalog, experiments_routes, game_routes, inspection, training

log = logging.getLogger("cnn-forge")

app = FastAPI(
    title="CNN Forge API",
    description="From-scratch (NumPy-only) CNN engine: architecture analysis, training jobs, "
                "inspection, experiments and the quest game layer.",
    version="2.0.0",
)

origins = [o.strip() for o in os.environ.get("FORGE_CORS_ORIGINS",
           "http://localhost:8501,http://127.0.0.1:8501").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

PREFIX = "/api/v1"
for r in (catalog.router, training.router, inspection.router, inspection.demo, game_routes.router,
          experiments_routes.router):
    app.include_router(r, prefix=PREFIX)


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok", "service": "cnn-forge", "version": app.version,
            "motto": "Every gradient is hand-made. (Try /api/v1/game/teapot.)"}


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)       # details stay in the server log
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
