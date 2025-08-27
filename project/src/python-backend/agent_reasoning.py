# Agent Reasoning Module
# Decision-making logic for the Voice AI Agent

import json
import numpy as np
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class DecisionType(Enum):
    """Types of decisions the agent can make"""
    PROCEED = "proceed"
    ESCALATE = "escalate"
    REJECT = "reject"
    CLARIFY = "clarify"
    REDIRECT = "redirect"

class ToneIssue(Enum):
    """Types of tone issues detected"""
    NEGATIVE = "negative"
    AGGRESSIVE = "aggressive"
    UNPROFESSIONAL = "unprofessional"
    UNCLEAR = "unclear"
    OVERCONFIDENT = "overconfident"
    UNDER_CONFIDENT = "under_confident"

@dataclass
class ReasoningContext:
    """Context information for agent reasoning"""
    candidate_name: str
    question_number: int
    total_questions: int
    conversation_history: List[Dict[str, Any]]
    current_response: Dict[str, Any]
    cumulative_score: float
    detected_issues: List[str]
    strengths: List[str]

class AgentReasoning:
    """
    Advanced reasoning engine for the Voice AI Agent
    Handles decision-making, tone analysis, and response generation
    """
    
    def __init__(self):
        """Initialize the reasoning engine"""
        self.decision_weights = {
            'sentiment_score': 0.25,
            'technical_competency': 0.30,
            'communication_quality': 0.20,
            'completeness': 0.15,
            'consistency': 0.10
        }
        
        self.tone_thresholds = {
            'negative_sentiment': -0.3,
            'low_confidence': 0.1,
            'high_confidence': 0.8,
            'clarity_threshold': 0.7
        }
        
        self.escalation_triggers = [
            'inconsistent_information',
            'multiple_negative_responses',
            'unclear_communication',
            'lack_of_technical_depth',
            'attitude_concerns'
        ]
        
        self.rejection_criteria = [
            'overwhelmingly_negative_sentiment',
            'lack_of_basic_skills',
            'poor_communication',
            'inappropriate_responses',
            'dishonesty_indicators'
        ]
    
    def analyze_tone_issues(self, response_analysis: Dict[str, Any]) -> List[ToneIssue]:
        """Analyze potential tone issues in the response"""
        tone_issues = []
        
        sentiment = response_analysis.get('sentiment', {})
        communication = response_analysis.get('communication_quality', {})
        
        # Check for negative sentiment
        if sentiment.get('compound_score', 0) < self.tone_thresholds['negative_sentiment']:
            tone_issues.append(ToneIssue.NEGATIVE)
        
        # Check for unclear communication
        if communication.get('clarity_indicators', 0) < 2:
            tone_issues.append(ToneIssue.UNCLEAR)
        
        # Check for unprofessional language
        filler_ratio = communication.get('filler_ratio', 0)
        if filler_ratio > 0.15:  # More than 15% filler words
            tone_issues.append(ToneIssue.UNPROFESSIONAL)
        
        # Check confidence levels
        confidence_indicators = self.detect_confidence_level(response_analysis)
        if confidence_indicators['level'] == 'low':
            tone_issues.append(ToneIssue.UNDER_CONFIDENT)
        elif confidence_indicators['level'] == 'overconfident':
            tone_issues.append(ToneIssue.OVERCONFIDENT)
        
        return tone_issues
    
    def detect_confidence_level(self, response_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Detect confidence level from response analysis"""
        text = response_analysis.get('text', '').lower()
        
        # Confidence indicators
        low_confidence_words = [
            'maybe', 'perhaps', 'i think', 'probably', 'possibly',
            'not sure', 'i guess', 'kind of', 'sort of'
        ]
        
        high_confidence_words = [
            'definitely', 'absolutely', 'certainly', 'obviously',
            'clearly', 'without doubt', 'confident', 'expert'
        ]
        
        overconfident_words = [
            'always', 'never', 'impossible', 'perfect', 'flawless',
            'the best', 'superior', 'unmatched'
        ]
        
        low_count = sum(1 for word in low_confidence_words if word in text)
        high_count = sum(1 for word in high_confidence_words if word in text)
        over_count = sum(1 for word in overconfident_words if word in text)
        
        total_words = len(text.split())
        
        if over_count > 0 or (high_count / total_words > 0.05):
            return {'level': 'overconfident', 'score': 0.9}
        elif high_count > low_count and high_count > 0:
            return {'level': 'high', 'score': 0.7}
        elif low_count > high_count and low_count > 0:
            return {'level': 'low', 'score': 0.3}
        else:
            return {'level': 'moderate', 'score': 0.5}
    
    def evaluate_candidate_query_handling(self, conversation_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate how well the candidate handles questions"""
        
        handling_score = 0
        issues = []
        strengths = []
        
        for exchange in conversation_history:
            if exchange.get('speaker') == 'candidate':
                response = exchange.get('analysis', {})
                
                # Check completeness
                completeness = response.get('completeness', {})
                if completeness.get('completeness_score', 0) >= 75:
                    handling_score += 10
                    strengths.append("Provides complete answers")
                elif completeness.get('completeness_score', 0) < 50:
                    issues.append("Incomplete answers")
                
                # Check relevance
                keywords = response.get('keywords', {})
                if keywords.get('total_keywords', 0) > 3:
                    handling_score += 5
                    strengths.append("Relevant responses")
                
                # Check communication quality
                comm_quality = response.get('communication_quality', {})
                if comm_quality.get('grammar_score', 0) > 80:
                    handling_score += 5
                else:
                    issues.append("Communication clarity issues")
        
        return {
            'handling_score': min(handling_score, 100),
            'issues': issues,
            'strengths': strengths
        }
    
    def generate_better_closing(self, context: ReasoningContext) -> str:
        """Generate an improved closing line based on the conversation"""
        
        decision = self.make_screening_decision(context)
        
        if decision['recommendation'] == DecisionType.PROCEED:
            return f"Thank you for your time, {context.candidate_name}. Based on our conversation, I'm pleased to inform you that we'd like to move forward with your application. You'll hear from our technical team within 2 business days for the next steps."
        
        elif decision['recommendation'] == DecisionType.ESCALATE:
            return f"Thank you for the detailed conversation, {context.candidate_name}. We appreciate your interest in our position. We'll need to review your application with our hiring team and will get back to you within 3-5 business days with next steps."
        
        elif decision['recommendation'] == DecisionType.REJECT:
            return f"Thank you for your time today, {context.candidate_name}. While we appreciate your interest, we've decided to move forward with other candidates whose experience more closely matches our current needs. We'll keep your information on file for future opportunities."
        
        else:
            return f"Thank you for speaking with us today, {context.candidate_name}. We'll review your application and contact you soon with next steps."
    
    def make_screening_decision(self, context: ReasoningContext) -> Dict[str, Any]:
        """Make the final screening decision based on all available information"""
        
        # Calculate weighted scores
        scores = self.calculate_weighted_scores(context)
        overall_score = sum(scores.values())
        
        # Analyze tone issues
        tone_issues = []
        for exchange in context.conversation_history:
            if exchange.get('speaker') == 'candidate':
                issues = self.analyze_tone_issues(exchange.get('analysis', {}))
                tone_issues.extend(issues)
        
        # Evaluate query handling
        query_handling = self.evaluate_candidate_query_handling(context.conversation_history)
        
        # Check for escalation triggers
        escalation_needed = self.check_escalation_triggers(context, tone_issues)
        
        # Check for rejection criteria
        rejection_warranted = self.check_rejection_criteria(context, tone_issues)
        
        # Make decision
        if rejection_warranted:
            recommendation = DecisionType.REJECT
            confidence = 0.9
        elif escalation_needed or overall_score < 60:
            recommendation = DecisionType.ESCALATE
            confidence = 0.7
        elif overall_score >= 75:
            recommendation = DecisionType.PROCEED
            confidence = 0.8
        else:
            recommendation = DecisionType.ESCALATE
            confidence = 0.6
        
        return {
            'recommendation': recommendation,
            'confidence': confidence,
            'overall_score': overall_score,
            'component_scores': scores,
            'tone_issues': [issue.value for issue in tone_issues],
            'query_handling': query_handling,
            'reasoning': self.generate_reasoning_explanation(
                recommendation, overall_score, tone_issues, context
            )
        }
    
    def calculate_weighted_scores(self, context: ReasoningContext) -> Dict[str, float]:
        """Calculate weighted scores for different competency areas"""
        
        scores = {
            'sentiment_score': 0,
            'technical_competency': 0,
            'communication_quality': 0,
            'completeness': 0,
            'consistency': 0
        }
        
        candidate_responses = [
            exchange for exchange in context.conversation_history
            if exchange.get('speaker') == 'candidate'
        ]
        
        if not candidate_responses:
            return scores
        
        # Calculate sentiment score
        sentiment_scores = []
        for response in candidate_responses:
            sentiment = response.get('analysis', {}).get('sentiment', {})
            sentiment_scores.append(sentiment.get('compound_score', 0))
        
        avg_sentiment = np.mean(sentiment_scores)
        scores['sentiment_score'] = ((avg_sentiment + 1) / 2) * 100  # Normalize to 0-100
        
        # Calculate technical competency
        total_technical_keywords = sum(
            len(response.get('analysis', {}).get('keywords', {})
                .get('categorized_keywords', {}).get('technical_skills', []))
            for response in candidate_responses
        )
        scores['technical_competency'] = min(total_technical_keywords * 8, 100)
        
        # Calculate communication quality
        comm_scores = []
        for response in candidate_responses:
            comm_quality = response.get('analysis', {}).get('communication_quality', {})
            comm_score = (
                comm_quality.get('grammar_score', 0) * 0.4 +
                (1 - comm_quality.get('filler_ratio', 0)) * 100 * 0.3 +
                comm_quality.get('vocabulary_diversity', 0) * 100 * 0.3
            )
            comm_scores.append(comm_score)
        
        scores['communication_quality'] = np.mean(comm_scores) if comm_scores else 0
        
        # Calculate completeness
        completeness_scores = []
        for response in candidate_responses:
            completeness = response.get('analysis', {}).get('completeness', {})
            completeness_scores.append(completeness.get('completeness_score', 0))
        
        scores['completeness'] = np.mean(completeness_scores) if completeness_scores else 0
        
        # Calculate consistency (simplified)
        scores['consistency'] = 75  # Placeholder - would need more sophisticated analysis
        
        return scores
    
    def check_escalation_triggers(self, context: ReasoningContext, tone_issues: List[ToneIssue]) -> bool:
        """Check if escalation is needed based on various triggers"""
        
        # Too many tone issues
        if len(tone_issues) >= 3:
            return True
        
        # Inconsistent information (would need more sophisticated detection)
        # This is a placeholder for more complex logic
        
        # Multiple negative responses
        negative_count = sum(
            1 for exchange in context.conversation_history
            if (exchange.get('speaker') == 'candidate' and 
                exchange.get('analysis', {}).get('sentiment', {}).get('compound_score', 0) < -0.1)
        )
        
        if negative_count >= 2:
            return True
        
        # Low overall engagement
        avg_word_count = np.mean([
            exchange.get('analysis', {}).get('communication_quality', {}).get('word_count', 0)
            for exchange in context.conversation_history
            if exchange.get('speaker') == 'candidate'
        ])
        
        if avg_word_count < 15:
            return True
        
        return False
    
    def check_rejection_criteria(self, context: ReasoningContext, tone_issues: List[ToneIssue]) -> bool:
        """Check if rejection is warranted based on serious issues"""
        
        # Overwhelmingly negative sentiment
        negative_responses = sum(
            1 for exchange in context.conversation_history
            if (exchange.get('speaker') == 'candidate' and 
                exchange.get('analysis', {}).get('sentiment', {}).get('compound_score', 0) < -0.3)
        )
        
        total_responses = len([
            exchange for exchange in context.conversation_history
            if exchange.get('speaker') == 'candidate'
        ])
        
        if total_responses > 0 and negative_responses / total_responses > 0.6:
            return True
        
        # Lack of basic skills for technical roles
        technical_keywords = sum(
            len(exchange.get('analysis', {}).get('keywords', {})
                .get('categorized_keywords', {}).get('technical_skills', []))
            for exchange in context.conversation_history
            if exchange.get('speaker') == 'candidate'
        )
        
        if technical_keywords == 0 and total_responses >= 3:
            return True
        
        # Poor communication throughout
        poor_communication_count = sum(
            1 for exchange in context.conversation_history
            if (exchange.get('speaker') == 'candidate' and 
                exchange.get('analysis', {}).get('communication_quality', {}).get('grammar_score', 100) < 50)
        )
        
        if poor_communication_count >= 2:
            return True
        
        return False
    
    def generate_reasoning_explanation(self, recommendation: DecisionType, 
                                     overall_score: float, tone_issues: List[ToneIssue], 
                                     context: ReasoningContext) -> str:
        """Generate human-readable explanation of the reasoning"""
        
        explanation = f"Decision: {recommendation.value.upper()}\n"
        explanation += f"Overall Score: {overall_score:.1f}/100\n\n"
        
        if recommendation == DecisionType.PROCEED:
            explanation += "REASONING FOR PROCEEDING:\n"
            explanation += f"• Strong overall performance (Score: {overall_score:.1f}/100)\n"
            explanation += f"• {len(context.strengths)} identified strengths\n"
            
            if len(tone_issues) == 0:
                explanation += "• No significant tone or communication issues detected\n"
            
            explanation += "• Candidate demonstrates technical competency and good communication\n"
            explanation += "• Ready for next stage of interview process\n"
        
        elif recommendation == DecisionType.ESCALATE:
            explanation += "REASONING FOR ESCALATION:\n"
            explanation += f"• Moderate performance (Score: {overall_score:.1f}/100)\n"
            
            if tone_issues:
                explanation += f"• {len(tone_issues)} tone/communication issues detected:\n"
                for issue in tone_issues:
                    explanation += f"  - {issue.value}\n"
            
            explanation += "• Requires additional review by hiring manager\n"
            explanation += "• Some concerns but potential for success\n"
        
        elif recommendation == DecisionType.REJECT:
            explanation += "REASONING FOR REJECTION:\n"
            explanation += f"• Low overall performance (Score: {overall_score:.1f}/100)\n"
            explanation += f"• {len(context.detected_issues)} significant issues identified\n"
            
            if tone_issues:
                explanation += f"• Multiple tone/communication problems:\n"
                for issue in tone_issues:
                    explanation += f"  - {issue.value}\n"
            
            explanation += "• Does not meet minimum requirements for this position\n"
        
        return explanation
    
    def generate_insights(self, context: ReasoningContext) -> Dict[str, Any]:
        """Generate comprehensive insights for HR team"""
        
        decision = self.make_screening_decision(context)
        
        # Analyze patterns in responses
        response_patterns = self.analyze_response_patterns(context)
        
        # Generate recommendations
        recommendations = self.generate_recommendations(context, decision)
        
        return {
            'decision': decision,
            'response_patterns': response_patterns,
            'recommendations': recommendations,
            'candidate_profile': self.generate_candidate_profile(context),
            'next_steps': self.suggest_next_steps(decision),
            'timestamp': datetime.now().isoformat()
        }
    
    def analyze_response_patterns(self, context: ReasoningContext) -> Dict[str, Any]:
        """Analyze patterns in candidate responses"""
        
        candidate_responses = [
            exchange for exchange in context.conversation_history
            if exchange.get('speaker') == 'candidate'
        ]
        
        if not candidate_responses:
            return {}
        
        # Response length pattern
        word_counts = [
            exchange.get('analysis', {}).get('communication_quality', {}).get('word_count', 0)
            for exchange in candidate_responses
        ]
        
        # Sentiment pattern
        sentiment_scores = [
            exchange.get('analysis', {}).get('sentiment', {}).get('compound_score', 0)
            for exchange in candidate_responses
        ]
        
        # Technical depth pattern
        technical_mentions = [
            len(exchange.get('analysis', {}).get('keywords', {})
                .get('categorized_keywords', {}).get('technical_skills', []))
            for exchange in candidate_responses
        ]
        
        return {
            'response_length_trend': 'increasing' if word_counts[-1] > word_counts[0] else 'decreasing' if word_counts[-1] < word_counts[0] else 'stable',
            'sentiment_trend': 'improving' if sentiment_scores[-1] > sentiment_scores[0] else 'declining' if sentiment_scores[-1] < sentiment_scores[0] else 'stable',
            'technical_depth_trend': 'increasing' if technical_mentions[-1] > technical_mentions[0] else 'decreasing' if technical_mentions[-1] < technical_mentions[0] else 'stable',
            'avg_response_length': np.mean(word_counts),
            'avg_sentiment': np.mean(sentiment_scores),
            'consistency_score': 100 - (np.std(sentiment_scores) * 50)  # Lower std = higher consistency
        }
    
    def generate_recommendations(self, context: ReasoningContext, decision: Dict[str, Any]) -> List[str]:
        """Generate specific recommendations for the hiring team"""
        
        recommendations = []
        
        if decision['recommendation'] == DecisionType.PROCEED:
            recommendations.extend([
                "Schedule technical interview within 2 business days",
                "Prepare coding assessment aligned with mentioned skills",
                "Have senior developer conduct technical review",
                "Verify experience claims with specific examples"
            ])
        
        elif decision['recommendation'] == DecisionType.ESCALATE:
            recommendations.extend([
                "Have hiring manager review transcript",
                "Consider brief follow-up call to clarify concerns",
                "Verify technical skills with practical assessment",
                "Check references if moving forward"
            ])
        
        elif decision['recommendation'] == DecisionType.REJECT:
            recommendations.extend([
                "Send polite rejection email with constructive feedback",
                "Add to talent pipeline for future junior roles",
                "Document decision reasoning for legal compliance",
                "Consider offering feedback call if candidate requests"
            ])
        
        return recommendations
    
    def generate_candidate_profile(self, context: ReasoningContext) -> Dict[str, Any]:
        """Generate a comprehensive candidate profile"""
        
        # Extract key information from conversation
        technical_skills = set()
        experience_years = []
        soft_skills = set()
        
        for exchange in context.conversation_history:
            if exchange.get('speaker') == 'candidate':
                keywords = exchange.get('analysis', {}).get('keywords', {})
                categorized = keywords.get('categorized_keywords', {})
                
                technical_skills.update(categorized.get('technical_skills', []))
                soft_skills.update(categorized.get('soft_skills', []))
                
                # Extract years of experience
                quant_info = keywords.get('quantitative_info', {})
                experience_years.extend(quant_info.get('years_experience', []))
        
        return {
            'technical_skills': list(technical_skills),
            'soft_skills': list(soft_skills),
            'experience_years': experience_years,
            'communication_style': self.assess_communication_style(context),
            'strengths': context.strengths,
            'areas_for_improvement': context.detected_issues
        }
    
    def assess_communication_style(self, context: ReasoningContext) -> str:
        """Assess the candidate's communication style"""
        
        candidate_responses = [
            exchange for exchange in context.conversation_history
            if exchange.get('speaker') == 'candidate'
        ]
        
        if not candidate_responses:
            return "Unknown"
        
        # Analyze communication patterns
        avg_word_count = np.mean([
            exchange.get('analysis', {}).get('communication_quality', {}).get('word_count', 0)
            for exchange in candidate_responses
        ])
        
        avg_complexity = np.mean([
            exchange.get('analysis', {}).get('communication_quality', {}).get('complexity_ratio', 0)
            for exchange in candidate_responses
        ])
        
        if avg_word_count > 50 and avg_complexity > 0.3:
            return "Detailed and technical"
        elif avg_word_count > 30:
            return "Conversational and thorough"
        elif avg_word_count < 20:
            return "Concise and direct"
        else:
            return "Balanced and professional"
    
    def suggest_next_steps(self, decision: Dict[str, Any]) -> List[str]:
        """Suggest specific next steps based on decision"""
        
        if decision['recommendation'] == DecisionType.PROCEED:
            return [
                "Send positive response within 24 hours",
                "Schedule technical interview",
                "Prepare role-specific questions",
                "Set up team introduction call"
            ]
        elif decision['recommendation'] == DecisionType.ESCALATE:
            return [
                "Schedule hiring manager review",
                "Prepare summary of concerns",
                "Consider additional screening",
                "Set decision timeline"
            ]
        else:
            return [
                "Send professional rejection email",
                "Document decision rationale",
                "Update candidate database",
                "Consider for future opportunities"
            ]

# Example usage
if __name__ == "__main__":
    # Sample context for testing
    reasoning_engine = AgentReasoning()
    
    # This would be populated with actual conversation data
    sample_context = ReasoningContext(
        candidate_name="John Doe",
        question_number=5,
        total_questions=6,
        conversation_history=[],
        current_response={},
        cumulative_score=75.0,
        detected_issues=[],
        strengths=["Technical skills", "Communication"]
    )
    
    insights = reasoning_engine.generate_insights(sample_context)
    print("Generated insights for candidate screening decision")