"""
Root Tracer - Standalone Etymology Visualization Tool
A FastAPI server that provides etymological root tracing and visualization.
"""

import os
import uvicorn
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv

from llm_utils import trace_roots_with_llm, find_amphibians_with_llm

# Load environment variables
load_dotenv()

# Create FastAPI app
app = FastAPI(
    title="Root Tracer",
    description="Etymology visualization and root tracing tool",
    version="1.0.0"
)

# Add CORS middleware - Allow Cloudflare Pages domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "*",  # Allow all for development
        "https://*.pages.dev",  # Cloudflare Pages
        "http://localhost:*",
        "http://127.0.0.1:*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get base directory
BASE_DIR = Path(__file__).resolve().parent

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "root-tracer-api"}

# Serve index.html at root for local development
@app.get("/")
async def serve_index():
    """Serve the main HTML page."""
    index_path = BASE_DIR / "static" / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"error": "index.html not found"}

# Mount static files for local development
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


# --- Request Models ---

class RootTraceRequest(BaseModel):
    text: str
    llm_mode: str = "gemini"
    llm_model: Optional[str] = None
    depth: str = "deep"  # "deep" or "standard"
    word_density_percent: int = 30  # Percentage of content words to analyze (10-80%)


class AmphibianRequest(BaseModel):
    roots: List[str]
    text_context: Optional[str] = None
    llm_mode: str = "gemini"
    llm_model: Optional[str] = None


# --- API Endpoints ---

@app.post("/api/trace_roots")
async def trace_roots(request: RootTraceRequest):
    """
    Trace etymological roots in the provided text.
    
    Args:
        request: RootTraceRequest with text and configuration
    
    Returns:
        Dict with 'roots' list containing etymological data
    """
    print(f"Tracing roots for text length {len(request.text)} (Depth: {request.depth})...")
    
    # Get API key from environment
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    
    try:
        result = trace_roots_with_llm(
            text=request.text,
            depth=request.depth,
            mode=request.llm_mode,
            model_name=request.llm_model,
            api_key=api_key,
            word_density_percent=request.word_density_percent
        )
        return result
    except Exception as e:
        print(f"Error tracing roots: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/find_amphibians")
async def find_amphibians(request: AmphibianRequest):
    """
    Find amphibian words that bridge multiple etymological roots.
    
    Args:
        request: AmphibianRequest with roots and configuration
    
    Returns:
        Dict with 'amphibians' list containing bridging words
    """
    print(f"Finding amphibians for {len(request.roots)} roots...")
    
    # Get API key from environment
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    
    try:
        result = find_amphibians_with_llm(
            roots_list=request.roots,
            context_text=request.text_context,
            mode=request.llm_mode,
            model_name=request.llm_model,
            api_key=api_key
        )
        return result
    except Exception as e:
        print(f"Error finding amphibians: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


def main():
    """Run the server."""
    print("=" * 60)
    print("ROOT TRACER - Etymology Visualization Tool")
    print("=" * 60)
    print(f"Server starting on http://127.0.0.1:8080")
    print(f"Base directory: {BASE_DIR}")
    print("=" * 60)
    
    # Check for API key
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("WARNING: No GEMINI_API_KEY or GOOGLE_API_KEY found in environment!")
        print("Please create a .env file with your API key for Gemini support.")
    else:
        print(f"API Key loaded (length: {len(api_key)})")
    
    print("=" * 60)
    
    # Get port from environment variable (Railway) or default to 8080
    port = int(os.environ.get("PORT", 8080))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )


if __name__ == "__main__":
    main()
