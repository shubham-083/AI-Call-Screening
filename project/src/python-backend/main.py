# Main FastAPI application for Voice AI Agent
# This serves as the backend API for the React frontend

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import json
import asyncio
from datetime import datetime
import logging

from voice_ai_agent import VoiceAIAgent
from nlp_pipeline import NLPPipeline
from agent_reasoning import AgentReasoning, ReasoningContext

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Voice AI Agent API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
voice_agent = VoiceAIAgent()
nlp_pipeline = NLPPipeline()
reasoning_engine = AgentReasoning()

# Pydantic models for API
class CandidateResponse(BaseModel):
    text: str
    question_type: str
    timestamp: Optional[str] = None

class ScreeningSession(BaseModel):
    candidate_name: str
    responses: List[CandidateResponse]
    session_id: Optional[str] = None

class AnalysisResult(BaseModel):
    sentiment: Dict[str, Any]
    keywords: Dict[str, Any]
    communication_quality: Dict[str, Any]
    completeness: Dict[str, Any]

class ScreeningResult(BaseModel):
    candidate_name: str
    overall_score: float
    recommendation: str
    confidence: float
    strengths: List[str]
    concerns: List[str]
    detailed_analysis: Dict[str, Any]

# In-memory storage for active sessions
active_sessions: Dict[str, Dict[str, Any]] = {}

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Voice AI Agent API",
        "version": "1.0.0",
        "endpoints": {
            "analyze_response": "/analyze-response",
            "start_session": "/start-session",
            "end_session": "/end-session/{session_id}",
            "get_screening_questions": "/screening-questions",
            "websocket": "/ws/{session_id}"
        }
    }

@app.get("/screening-questions")
async def get_screening_questions():
    """Get the list of screening questions"""
    return {
        "questions": voice_agent.screening_questions,
        "total_questions": len(voice_agent.screening_questions)
    }

@app.post("/analyze-response")
async def analyze_response(response: CandidateResponse):
    """Analyze a single candidate response"""
    try:
        # Perform NLP analysis
        analysis = nlp_pipeline.comprehensive_analysis(
            response.text, 
            response.question_type
        )
        
        # Extract relevant information for response
        result = AnalysisResult(
            sentiment=analysis['sentiment'],
            keywords=analysis['keywords'],
            communication_quality=analysis['communication_quality'],
            completeness=analysis['completeness']
        )
        
        return {
            "status": "success",
            "analysis": result.dict(),
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Error analyzing response: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/start-session")
async def start_session(candidate_name: str):
    """Start a new screening session"""
    try:
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{candidate_name.replace(' ', '_')}"
        
        active_sessions[session_id] = {
            "candidate_name": candidate_name,
            "start_time": datetime.now().isoformat(),
            "responses": [],
            "current_question": 0,
            "status": "active"
        }
        
        return {
            "status": "success",
            "session_id": session_id,
            "candidate_name": candidate_name,
            "first_question": voice_agent.screening_questions[0]
        }
    
    except Exception as e:
        logger.error(f"Error starting session: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to start session: {str(e)}")

@app.post("/end-session/{session_id}")
async def end_session(session_id: str):
    """End a screening session and generate final results"""
    try:
        if session_id not in active_sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        
        session = active_sessions[session_id]
        
        # Process all responses
        if not session['responses']:
            raise HTTPException(status_code=400, detail="No responses recorded")
        
        # Convert to format expected by voice_agent
        response_texts = [r['text'] for r in session['responses']]
        
        # Process the complete screening session
        screening_result = voice_agent.process_screening_session(
            session['candidate_name'],
            response_texts
        )
        
        # Create reasoning context for advanced analysis
        conversation_history = []
        for i, response in enumerate(session['responses']):
            # Add agent question
            conversation_history.append({
                'speaker': 'agent',
                'text': voice_agent.screening_questions[i] if i < len(voice_agent.screening_questions) else "Additional question",
                'timestamp': response.get('timestamp', datetime.now().isoformat())
            })
            
            # Add candidate response with analysis
            analysis = nlp_pipeline.comprehensive_analysis(response['text'], response['question_type'])
            conversation_history.append({
                'speaker': 'candidate',
                'text': response['text'],
                'timestamp': response.get('timestamp', datetime.now().isoformat()),
                'analysis': analysis
            })
        
        # Create reasoning context
        reasoning_context = ReasoningContext(
            candidate_name=session['candidate_name'],
            question_number=len(session['responses']),
            total_questions=len(voice_agent.screening_questions),
            conversation_history=conversation_history,
            current_response={},
            cumulative_score=screening_result['screening_result']['total_score'],
            detected_issues=screening_result['screening_result']['concerns'],
            strengths=screening_result['screening_result']['strengths']
        )
        
        # Generate advanced insights
        insights = reasoning_engine.generate_insights(reasoning_context)
        
        # Update session status
        session['status'] = 'completed'
        session['end_time'] = datetime.now().isoformat()
        session['results'] = screening_result
        session['insights'] = insights
        
        return {
            "status": "success",
            "session_id": session_id,
            "screening_result": screening_result,
            "insights": insights,
            "conversation_history": conversation_history
        }
    
    except Exception as e:
        logger.error(f"Error ending session: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to end session: {str(e)}")

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """Get session information"""
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "status": "success",
        "session": active_sessions[session_id]
    }

@app.post("/session/{session_id}/add-response")
async def add_response(session_id: str, response: CandidateResponse):
    """Add a response to an active session"""
    try:
        if session_id not in active_sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        
        session = active_sessions[session_id]
        
        if session['status'] != 'active':
            raise HTTPException(status_code=400, detail="Session is not active")
        
        # Add response to session
        session['responses'].append(response.dict())
        session['current_question'] += 1
        
        # Get next question if available
        next_question = None
        if session['current_question'] < len(voice_agent.screening_questions):
            next_question = voice_agent.screening_questions[session['current_question']]
        
        return {
            "status": "success",
            "session_id": session_id,
            "current_question": session['current_question'],
            "next_question": next_question,
            "is_complete": session['current_question'] >= len(voice_agent.screening_questions)
        }
    
    except Exception as e:
        logger.error(f"Error adding response: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to add response: {str(e)}")

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time communication"""
    await websocket.accept()
    
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message['type'] == 'candidate_response':
                # Process candidate response
                response = CandidateResponse(
                    text=message['text'],
                    question_type=message.get('question_type', 'general'),
                    timestamp=datetime.now().isoformat()
                )
                
                # Analyze response
                analysis = nlp_pipeline.comprehensive_analysis(
                    response.text, 
                    response.question_type
                )
                
                # Send analysis back to client
                await websocket.send_text(json.dumps({
                    "type": "analysis_result",
                    "analysis": analysis,
                    "timestamp": datetime.now().isoformat()
                }))
                
            elif message['type'] == 'get_next_question':
                # Get next question
                if session_id in active_sessions:
                    session = active_sessions[session_id]
                    current_q = session['current_question']
                    
                    if current_q < len(voice_agent.screening_questions):
                        await websocket.send_text(json.dumps({
                            "type": "next_question",
                            "question": voice_agent.screening_questions[current_q],
                            "question_number": current_q + 1,
                            "total_questions": len(voice_agent.screening_questions)
                        }))
                    else:
                        await websocket.send_text(json.dumps({
                            "type": "session_complete",
                            "message": "All questions completed"
                        }))
            
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for session {session_id}")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "voice_agent": "operational",
            "nlp_pipeline": "operational",
            "reasoning_engine": "operational"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)