from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body, Query
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from .services.conversation_service import ConversationService  # Updated import
import io
import base64
from pydantic import BaseModel
from typing import Optional
from fastapi.concurrency import run_in_threadpool
import requests

app = FastAPI(title="Voice Assistant API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Use the integrated ConversationService
conversation_service = ConversationService()

class TextChatRequest(BaseModel):    
    text: str
    input_language: Optional[str] = "en"  # Default to English
    output_language: Optional[str] = "en"  # Default to English
    user_id: Optional[str] = "default"    # User ID for conversation history

class ClearHistoryRequest(BaseModel):
    user_id: Optional[str] = "default"

@app.post("/assist")
async def process_audio_endpoint(
    audio_file: UploadFile = File(...),
    language_code_stt: str = Form(...),
    language_code_tts: str = Form(...),
    user_id: str = Form("default")  # Default user ID
):
    """
    Process audio input and return both text and audio responses with conversation history
    """
    if not audio_file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload audio.")
    
    try:
        audio_bytes = await audio_file.read()
        
        # Process audio with conversation history
        response_data = await run_in_threadpool(
            conversation_service.process_audio_request,
            audio_bytes=audio_bytes,
            lang_stt=language_code_stt,
            lang_tts=language_code_tts,
            user_id=user_id
        )
        
        # Encode audio response to base64 for JSON response
        audio_base64 = base64.b64encode(response_data["audio_response"]).decode('utf-8') if response_data["audio_response"] else ""
        
        return JSONResponse(
            content={
                "success": True,
                "text_response": response_data["text_response"],
                "audio_response": audio_base64,
                "transcribed_text": response_data["transcribed_text"],
                "user_id": user_id,
                "suggestion":response_data["suggestion"]
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing audio request: {str(e)}")

# Add this to your backend routes (assuming Flask)
        
        
@app.post("/chat")
async def process_text_chat(
    chat_request: TextChatRequest = Body(...)
):
    """
    Process text input and return text response with conversation history
    """
    try:
        response_text = conversation_service.process_text_request(
            user_text=chat_request.text,
            input_lang=chat_request.input_language,
            output_lang=chat_request.output_language,
            user_id=chat_request.user_id
        )
        
        return JSONResponse(
            content={
                "success": True,
                "response": response_text,
                "input_language": chat_request.input_language,
                "output_language": chat_request.output_language,
                "user_id": chat_request.user_id
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing text request: {str(e)}")

@app.get("/history")
async def get_conversation_history(
    user_id: str = Query("default", description="User ID to retrieve history for")
):
    """
    Get conversation history for a specific user
    """
    try:
        history = conversation_service.get_conversation_history(user_id)
        
        return JSONResponse(
            content={
                "success": True,
                "user_id": user_id,
                "history": history,
                "count": len(history)
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving conversation history: {str(e)}")

@app.post("/clear_history")
async def clear_conversation_history(
    clear_request: ClearHistoryRequest = Body(...)
):
    """
    Clear conversation history for a specific user
    """
    try:
        conversation_service.clear_conversation_history(clear_request.user_id)
        
        return JSONResponse(
            content={
                "success": True,
                "message": f"Conversation history cleared for user: {clear_request.user_id}",
                "user_id": clear_request.user_id
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing conversation history: {str(e)}")

@app.get("/health")
async def health_check():
    """
    Health check endpoint with service status
    """
    try:
        # Test Redis connection
        redis_status = "connected" if conversation_service.redis_client and conversation_service.redis_client.ping() else "disconnected"
        
        return JSONResponse(
            content={
                "status": "ok", 
                "message": "MultiLingual Voice Bot API is running",
                "services": {
                    "redis": redis_status,
                    "openai": "connected",  # Assuming OpenAI client is always connected
                    "tavily": "available" if conversation_service.tavily_api_key else "disabled"
                }
            }
        )
    except Exception as e:
        return JSONResponse(
            content={
                "status": "partial",
                "message": f"API is running but some services may be unavailable: {str(e)}",
                "error": str(e)
            },
            status_code=500
        )

@app.get("/")
async def root():
    """
    Root endpoint with API information
    """
    return {
        "status": "ok", 
        "message": "Welcome to the MultiLingual Voice Bot API",
        "endpoints": {
            "POST /assist": "Process audio input with conversation history",
            "POST /chat": "Process text input with conversation history",
            "GET /history": "Get conversation history for a user",
            "POST /clear_history": "Clear conversation history for a user",
            "GET /health": "Health check with service status"
        }
    }

# Additional endpoints for enhanced functionality
@app.get("/conversation/summary")
async def get_conversation_summary(
    user_id: str = Query("default", description="User ID to get summary for")
):
    """
    Get a summary of the conversation history for a user
    """
    try:
        summary = conversation_service.get_user_conversation_summary(user_id)
        
        return JSONResponse(
            content={
                "success": True,
                "user_id": user_id,
                "summary": summary
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating conversation summary: {str(e)}")

@app.get("/conversation/display")
async def get_conversation_display(
    user_id: str = Query("default", description="User ID to get display format history for")
):
    """
    Get conversation history formatted for display
    """
    try:
        display_history = conversation_service.get_conversation_display(user_id)
        
        return JSONResponse(
            content={
                "success": True,
                "user_id": user_id,
                "display_history": display_history,
                "count": len(display_history)
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving display conversation history: {str(e)}")