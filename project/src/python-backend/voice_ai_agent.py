# Voice AI Agent for Telephonic Screening
# This is the core Python backend implementation

import speech_recognition as sr
import pyttsx3
import json
import re
from datetime import datetime
import openai
from transformers import pipeline
import numpy as np
from typing import Dict, List, Tuple, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VoiceAIAgent:
    """
    Voice AI Agent for automated telephonic screening of candidates
    """
    
    def __init__(self, openai_api_key: str = None):
        """Initialize the Voice AI Agent with required components"""
        self.openai_api_key = openai_api_key
        if openai_api_key:
            openai.api_key = openai_api_key
        
        # Initialize speech recognition and text-to-speech
        self.recognizer = sr.Recognizer()
        self.tts_engine = pyttsx3.init()
        
        # Initialize sentiment analysis pipeline
        self.sentiment_analyzer = pipeline("sentiment-analysis")
        
        # Initialize conversation history
        self.conversation_history = []
        self.candidate_responses = []
        
        # Define screening questions
        self.screening_questions = [
            "Hello! Thank you for your interest in our position. Could you please introduce yourself?",
            "Great! Can you tell me about your relevant work experience?",
            "What are your key technical skills?",
            "What is your current location, and are you willing to relocate if needed?",
            "What is your notice period, and when would you be available to join?",
            "Do you have any questions about the role or our company?"
        ]
        
        # Keywords for different categories
        self.technical_keywords = [
            'python', 'javascript', 'react', 'node.js', 'sql', 'aws', 'docker', 
            'kubernetes', 'git', 'api', 'database', 'frontend', 'backend', 'fullstack'
        ]
        
        self.experience_keywords = [
            'years', 'experience', 'worked', 'developed', 'managed', 'led', 'project',
            'team', 'responsibility', 'achievement', 'success', 'impact'
        ]
        
        self.soft_skills_keywords = [
            'communication', 'leadership', 'teamwork', 'problem-solving', 'creative',
            'innovative', 'adaptable', 'reliable', 'motivated', 'passionate'
        ]
        
    def transcribe_audio(self, audio_file_path: str) -> str:
        """
        Transcribe audio using speech recognition
        In production, this would integrate with Whisper API
        """
        try:
            with sr.AudioFile(audio_file_path) as source:
                audio = self.recognizer.record(source)
                text = self.recognizer.recognize_google(audio)
                return text
        except sr.UnknownValueError:
            logger.warning("Could not understand audio")
            return ""
        except sr.RequestError as e:
            logger.error(f"Speech recognition error: {e}")
            return ""
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment of the given text"""
        try:
            result = self.sentiment_analyzer(text)[0]
            return {
                'label': result['label'].lower(),
                'score': result['score'],
                'text': text
            }
        except Exception as e:
            logger.error(f"Sentiment analysis error: {e}")
            return {'label': 'neutral', 'score': 0.5, 'text': text}
    
    def extract_keywords(self, text: str) -> Dict[str, List[str]]:
        """Extract relevant keywords from text"""
        text_lower = text.lower()
        
        technical_found = [kw for kw in self.technical_keywords if kw in text_lower]
        experience_found = [kw for kw in self.experience_keywords if kw in text_lower]
        soft_skills_found = [kw for kw in self.soft_skills_keywords if kw in text_lower]
        
        return {
            'technical': technical_found,
            'experience': experience_found,
            'soft_skills': soft_skills_found
        }
    
    def analyze_response_quality(self, response: str, question_type: str) -> Dict[str, Any]:
        """Analyze the quality of candidate's response"""
        sentiment = self.analyze_sentiment(response)
        keywords = self.extract_keywords(response)
        
        # Calculate response metrics
        word_count = len(response.split())
        contains_numbers = bool(re.search(r'\d+', response))
        
        quality_score = 0
        feedback = []
        
        # Basic length check
        if word_count < 10:
            feedback.append("Response seems too brief")
        elif word_count > 100:
            feedback.append("Response is comprehensive")
            quality_score += 10
        else:
            quality_score += 5
        
        # Sentiment check
        if sentiment['label'] == 'positive':
            quality_score += 15
        elif sentiment['label'] == 'negative':
            quality_score -= 10
            feedback.append("Candidate seems to have negative sentiment")
        
        # Keywords relevance
        total_keywords = sum(len(kw_list) for kw_list in keywords.values())
        if total_keywords > 0:
            quality_score += min(total_keywords * 5, 20)
            feedback.append(f"Found {total_keywords} relevant keywords")
        
        # Specific checks based on question type
        if question_type == 'introduction':
            if any(word in response.lower() for word in ['name', 'i am', 'i\'m']):
                quality_score += 10
            else:
                feedback.append("Introduction should include name")
        
        elif question_type == 'experience':
            if contains_numbers:
                quality_score += 10
                feedback.append("Quantified experience mentioned")
            if keywords['experience']:
                quality_score += 10
        
        elif question_type == 'skills':
            if keywords['technical']:
                quality_score += 15
                feedback.append("Technical skills mentioned")
            else:
                feedback.append("Could mention more specific technical skills")
        
        return {
            'quality_score': min(quality_score, 100),
            'sentiment': sentiment,
            'keywords': keywords,
            'feedback': feedback,
            'word_count': word_count
        }
    
    def make_screening_decision(self, candidate_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make screening decision based on all collected data
        """
        total_score = 0
        concerns = []
        strengths = []
        
        # Analyze overall sentiment
        positive_responses = sum(1 for r in candidate_data['responses'] 
                               if r['analysis']['sentiment']['label'] == 'positive')
        negative_responses = sum(1 for r in candidate_data['responses'] 
                               if r['analysis']['sentiment']['label'] == 'negative')
        
        if positive_responses >= len(candidate_data['responses']) * 0.7:
            total_score += 30
            strengths.append("Positive attitude throughout the interview")
        
        if negative_responses > len(candidate_data['responses']) * 0.3:
            concerns.append("Some negative sentiment detected")
            total_score -= 15
        
        # Analyze technical competency
        total_technical_keywords = sum(
            len(r['analysis']['keywords']['technical']) 
            for r in candidate_data['responses']
        )
        
        if total_technical_keywords >= 5:
            total_score += 25
            strengths.append("Strong technical vocabulary")
        elif total_technical_keywords >= 2:
            total_score += 15
            strengths.append("Adequate technical knowledge")
        else:
            concerns.append("Limited technical skills mentioned")
        
        # Analyze experience indicators
        total_experience_keywords = sum(
            len(r['analysis']['keywords']['experience']) 
            for r in candidate_data['responses']
        )
        
        if total_experience_keywords >= 3:
            total_score += 20
            strengths.append("Good experience indicators")
        else:
            concerns.append("Limited experience details provided")
        
        # Analyze communication quality
        avg_response_length = np.mean([
            r['analysis']['word_count'] for r in candidate_data['responses']
        ])
        
        if avg_response_length >= 30:
            total_score += 15
            strengths.append("Detailed and thorough responses")
        elif avg_response_length < 10:
            concerns.append("Very brief responses - may lack detail")
            total_score -= 10
        
        # Make final recommendation
        if total_score >= 70:
            recommendation = "proceed"
        elif total_score >= 50:
            recommendation = "escalate"
        else:
            recommendation = "reject"
        
        return {
            'total_score': max(0, min(100, total_score)),
            'recommendation': recommendation,
            'strengths': strengths,
            'concerns': concerns,
            'technical_score': min(total_technical_keywords * 5, 25),
            'communication_score': min(avg_response_length, 25),
            'sentiment_score': (positive_responses / len(candidate_data['responses'])) * 25
        }
    
    def generate_feedback_snippet(self, screening_result: Dict[str, Any], 
                                 candidate_name: str) -> str:
        """Generate comprehensive feedback snippet"""
        
        feedback = f"""
CANDIDATE SCREENING REPORT
=========================
Candidate: {candidate_name}
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Overall Score: {screening_result['total_score']}/100
Recommendation: {screening_result['recommendation'].upper()}

STRENGTHS:
{chr(10).join(f"• {strength}" for strength in screening_result['strengths'])}

AREAS OF CONCERN:
{chr(10).join(f"• {concern}" for concern in screening_result['concerns'])}

DETAILED BREAKDOWN:
• Technical Competency: {screening_result['technical_score']}/25
• Communication Skills: {screening_result['communication_score']}/25
• Positive Attitude: {screening_result['sentiment_score']:.1f}/25

NEXT STEPS:
"""
        
        if screening_result['recommendation'] == 'proceed':
            feedback += "• Schedule technical interview\n• Send coding assessment\n• Prepare offer details"
        elif screening_result['recommendation'] == 'escalate':
            feedback += "• Review with hiring manager\n• Consider additional screening\n• Clarify specific concerns"
        else:
            feedback += "• Send polite rejection email\n• Provide constructive feedback\n• Keep in talent pipeline for future roles"
        
        return feedback
    
    def process_screening_session(self, candidate_name: str, 
                                 responses: List[str]) -> Dict[str, Any]:
        """
        Process a complete screening session
        """
        logger.info(f"Processing screening session for {candidate_name}")
        
        # Analyze each response
        analyzed_responses = []
        question_types = ['introduction', 'experience', 'skills', 'location', 'availability', 'questions']
        
        for i, response in enumerate(responses):
            question_type = question_types[i] if i < len(question_types) else 'general'
            analysis = self.analyze_response_quality(response, question_type)
            
            analyzed_responses.append({
                'question': self.screening_questions[i] if i < len(self.screening_questions) else "Additional question",
                'response': response,
                'analysis': analysis
            })
        
        # Compile candidate data
        candidate_data = {
            'name': candidate_name,
            'responses': analyzed_responses,
            'timestamp': datetime.now().isoformat()
        }
        
        # Make screening decision
        screening_result = self.make_screening_decision(candidate_data)
        
        # Generate feedback
        feedback_snippet = self.generate_feedback_snippet(screening_result, candidate_name)
        
        return {
            'candidate_data': candidate_data,
            'screening_result': screening_result,
            'feedback_snippet': feedback_snippet
        }

# Example usage and testing
if __name__ == "__main__":
    # Initialize the agent
    agent = VoiceAIAgent()
    
    # Sample candidate responses for testing
    sample_responses = [
        "Hi, I'm Sarah Johnson. I'm a software engineer with 5 years of experience in full-stack development. I'm really excited about this opportunity.",
        "I've worked at two companies so far. At my current job, I've been developing React applications and Node.js APIs. I've led a team of 3 developers on a major project that increased user engagement by 40%.",
        "I'm proficient in JavaScript, TypeScript, React, Node.js, Python, and SQL. I also have experience with cloud platforms like AWS and Docker for containerization.",
        "I'm currently based in San Francisco, but I'm open to relocating for the right opportunity. I'm particularly interested in remote work arrangements.",
        "I have a 2-week notice period at my current job. I could start in about 3 weeks if needed.",
        "Yes, I'd like to know more about the team structure and the company's approach to professional development."
    ]
    
    # Process the screening session
    result = agent.process_screening_session("Sarah Johnson", sample_responses)
    
    # Print results
    print("=== SCREENING RESULTS ===")
    print(f"Overall Score: {result['screening_result']['total_score']}/100")
    print(f"Recommendation: {result['screening_result']['recommendation']}")
    print(f"Strengths: {len(result['screening_result']['strengths'])}")
    print(f"Concerns: {len(result['screening_result']['concerns'])}")
    print("\nFeedback Snippet:")
    print(result['feedback_snippet'])