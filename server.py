"""
Root Tracer - Standalone Etymology Visualization Tool
A FastAPI server that provides etymological root tracing and visualization.
"""

import os
import re
import uvicorn
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
import tempfile

from llm_utils import trace_roots_with_llm, find_amphibians_with_llm

# Transcription mode prompts
TRANSCRIPTION_PROMPTS = {
    "phonetic": {
        "system_message": (
            "You are a transcription expert. Transcribe only the spoken words you hear, without any timecodes, interpretations, or non-speech annotations. Do not include any labels, headers, or mode indicators."
        ),
        "user_prompt": (
            "Transcribe only the actual spoken words you hear. "
            "Do NOT include: mode labels (like [Phonetic], [Translation], etc.), timecodes, timestamps, brackets, parentheses, interpretations of sounds (like breathing, humming, background noise), or any annotations. "
            "Do NOT add any headers, labels, or formatting. "
            "Only output the words that are spoken, exactly as they sound. "
            "Provide a clean, plain text transcription of the spoken words only - nothing else."
        ),
    },
    "translation": {
        "system_message": (
            "You are a skilled translator. Listen to the audio and translate the spoken content into English as accurately as possible, preserving the original meaning."
        ),
        "user_prompt": (
            "Translate the audio you hear into English. Focus on conveying the meaning accurately and naturally. Provide only the English translation of all spoken words."
        ),
    },
    "phrase": {
        "system_message": (
            "You are a language learning assistant. Listen to the audio and provide a simple phrase in English that captures the essence of what is being said."
        ),
        "user_prompt": (
            "From the audio you hear, extract a simple English phrase that summarizes the main idea. Keep it concise and easy to understand. Provide only the English phrase."
        ),
    },
}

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


@app.post("/api/transcribe_audio")
async def transcribe_audio(audio: UploadFile = File(...), mode: str = "phonetic"):
    """
    Transcribe audio file with different modes.
    Uses Gemini API to process audio with detailed transcription.
    
    Args:
        audio: Audio file (webm, mp3, wav, etc.)
        mode: Transcription mode - "phonetic", "translation", or "phrase"
    
    Returns:
        Dict with 'transcription' containing the text and 'mode' indicating the type
    """
    print(f"Transcribing audio file: {audio.filename} (mode: {mode})")
    
    # Validate mode
    if mode not in TRANSCRIPTION_PROMPTS:
        mode = "phonetic"
        print(f"Invalid mode, defaulting to: {mode}")
    
    # Get API key from environment
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    
    if not api_key:
        raise HTTPException(status_code=500, detail="API key not configured")
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.webm') as temp_file:
            content = await audio.read()
            temp_file.write(content)
            temp_path = temp_file.name
        
        print(f"Saved audio to temp file: {temp_path} ({len(content)} bytes)")
        print(f"Audio content type: {audio.content_type}")
        
        # Check if file is empty
        if len(content) < 100:
            raise Exception(f"Audio file too small ({len(content)} bytes). Recording may have failed.")
        
        try:
            # Import Google Generative AI (old SDK for file upload compatibility)
            import google.generativeai as genai
            
            genai.configure(api_key=api_key)
            
            # Try to get file info to debug
            try:
                with open(temp_path, 'rb') as f:
                    first_bytes = f.read(20)
                    print(f"First 20 bytes of file: {first_bytes.hex()}")
            except Exception as debug_error:
                print(f"Debug read error: {debug_error}")
            
            # Upload the audio file with mime type
            print("Uploading audio file to Gemini...")
            try:
                # Specify mime type explicitly
                uploaded_file = genai.upload_file(
                    temp_path,
                    mime_type="audio/webm"
                )
                print(f"File uploaded: {uploaded_file.name}")
                print(f"File URI: {uploaded_file.uri}")
                print(f"File mime type: {uploaded_file.mime_type}")
                print(f"File state: {uploaded_file.state.name}")
            except Exception as upload_error:
                print(f"Upload error details: {upload_error}")
                raise
            
            # Wait for file to be processed (max 30 seconds)
            import time
            max_wait = 30
            wait_time = 0
            while uploaded_file.state.name == "PROCESSING":
                if wait_time >= max_wait:
                    raise Exception(f"File processing timeout after {max_wait} seconds")
                time.sleep(2)
                wait_time += 2
                uploaded_file = genai.get_file(uploaded_file.name)
                print(f"File state after {wait_time}s: {uploaded_file.state.name}")
            
            if uploaded_file.state.name == "FAILED":
                # Get more details about the failure
                print(f"File state details: {uploaded_file}")
                print(f"File error: {getattr(uploaded_file, 'error', 'No error details')}")
                raise Exception(f"File processing failed. State: {uploaded_file.state.name}. This may be due to unsupported audio format or corrupted file.")
            
            print(f"File processed successfully, generating {mode} transcription...")
            
            # Get the appropriate prompt based on mode
            prompt_config = TRANSCRIPTION_PROMPTS[mode]
            system_msg = prompt_config["system_message"]
            user_prompt = prompt_config["user_prompt"]
            
            # Combine system message and user prompt
            full_prompt = f"{system_msg}\n\n{user_prompt}"
            
            print(f"Using prompt: {full_prompt[:100]}...")
            
            # Generate transcription using the model with system instruction
            model = genai.GenerativeModel(
                "gemini-2.5-flash",
                system_instruction=system_msg
            )
            response = model.generate_content([uploaded_file, user_prompt])
            
            transcription = response.text.strip()
            
            # Clean up any mode labels that might have been added
            # Remove patterns like [Phonetic], [Translation], etc. anywhere in the text
            transcription = re.sub(r'\[\s*(Phonetic|Translation|Phrase|Audio|Mode)\s*\]\s*', '', transcription, flags=re.IGNORECASE)
            # Also remove common header patterns
            transcription = re.sub(r'^(Phonetic|Translation|Phrase):\s*', '', transcription, flags=re.IGNORECASE)
            transcription = transcription.strip()
            
            print(f"Transcription complete: {len(transcription)} characters")
            print(f"First 200 chars: {transcription[:200]}")
            
            # Clean up uploaded file from Gemini
            try:
                genai.delete_file(uploaded_file.name)
                print("Cleaned up Gemini file")
            except Exception as cleanup_error:
                print(f"Warning: Could not delete file: {cleanup_error}")
            
            return {
                "transcription": transcription,
                "mode": mode
            }
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
                print("Cleaned up temp file")
    
    except Exception as e:
        print(f"Error transcribing audio: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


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
