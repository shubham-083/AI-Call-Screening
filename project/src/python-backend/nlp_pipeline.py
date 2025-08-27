# NLP Pipeline for Voice AI Agent
# Advanced Natural Language Processing components

import spacy
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.chunk import ne_chunk
from nltk.tag import pos_tag
from textblob import TextBlob
import re
from typing import Dict, List, Tuple, Any
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
import logging

# Download required NLTK data
try:
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('maxent_ne_chunker', quiet=True)
    nltk.download('words', quiet=True)
except:
    pass

logger = logging.getLogger(__name__)

class NLPPipeline:
    """
    Advanced NLP Pipeline for analyzing candidate responses
    """
    
    def __init__(self):
        """Initialize NLP components"""
        # Initialize NLTK components
        self.sia = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('english'))
        
        # Load spaCy model (if available)
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Some features may be limited.")
            self.nlp = None
        
        # Initialize TF-IDF vectorizer
        self.tfidf = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        # Define domain-specific keywords
        self.keyword_categories = {
            'technical_skills': [
                'python', 'java', 'javascript', 'typescript', 'react', 'angular', 'vue',
                'node.js', 'express', 'django', 'flask', 'spring', 'hibernate',
                'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch',
                'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git',
                'linux', 'windows', 'macos', 'api', 'rest', 'graphql', 'microservices'
            ],
            'experience_indicators': [
                'years', 'months', 'experience', 'worked', 'developed', 'built',
                'managed', 'led', 'supervised', 'coordinated', 'implemented',
                'designed', 'architected', 'optimized', 'improved', 'increased',
                'decreased', 'achieved', 'delivered', 'successful', 'project'
            ],
            'soft_skills': [
                'communication', 'leadership', 'teamwork', 'collaboration',
                'problem-solving', 'analytical', 'creative', 'innovative',
                'adaptable', 'flexible', 'reliable', 'motivated', 'passionate',
                'detail-oriented', 'organized', 'time-management', 'multitasking'
            ],
            'education': [
                'degree', 'bachelor', 'master', 'phd', 'university', 'college',
                'certification', 'course', 'training', 'bootcamp', 'diploma',
                'computer science', 'engineering', 'mathematics', 'physics'
            ],
            'company_types': [
                'startup', 'enterprise', 'corporation', 'agency', 'consultancy',
                'fintech', 'healthcare', 'e-commerce', 'saas', 'platform',
                'product', 'service', 'technology', 'software', 'hardware'
            ]
        }
        
        # Positive and negative sentiment indicators
        self.positive_indicators = [
            'excited', 'passionate', 'love', 'enjoy', 'great', 'excellent',
            'amazing', 'wonderful', 'fantastic', 'awesome', 'outstanding',
            'successful', 'achieved', 'accomplished', 'proud', 'confident'
        ]
        
        self.negative_indicators = [
            'difficult', 'challenging', 'problem', 'issue', 'struggle',
            'hard', 'tough', 'complicated', 'confused', 'frustrated',
            'disappointed', 'failed', 'unsuccessful', 'worried', 'concerned'
        ]
        
        # Communication quality indicators
        self.clarity_indicators = [
            'specifically', 'particularly', 'especially', 'for example',
            'such as', 'including', 'namely', 'in other words', 'that is'
        ]
        
        self.filler_words = [
            'um', 'uh', 'like', 'you know', 'sort of', 'kind of',
            'basically', 'actually', 'literally', 'just', 'really'
        ]
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities from text"""
        entities = {
            'PERSON': [],
            'ORG': [],
            'GPE': [],  # Geopolitical entities (countries, cities, states)
            'DATE': [],
            'MONEY': [],
            'PERCENT': []
        }
        
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in entities:
                    entities[ent.label_].append(ent.text)
        else:
            # Fallback to NLTK NER
            tokens = word_tokenize(text)
            pos_tags = pos_tag(tokens)
            chunks = ne_chunk(pos_tags)
            
            for chunk in chunks:
                if hasattr(chunk, 'label'):
                    entity_text = ' '.join([token for token, pos in chunk.leaves()])
                    if chunk.label() in entities:
                        entities[chunk.label()].append(entity_text)
        
        return entities
    
    def analyze_sentiment_advanced(self, text: str) -> Dict[str, Any]:
        """Advanced sentiment analysis with multiple approaches"""
        # VADER sentiment
        vader_scores = self.sia.polarity_scores(text)
        
        # TextBlob sentiment
        blob = TextBlob(text)
        textblob_sentiment = blob.sentiment
        
        # Custom sentiment based on keyword matching
        positive_count = sum(1 for word in self.positive_indicators 
                           if word in text.lower())
        negative_count = sum(1 for word in self.negative_indicators 
                           if word in text.lower())
        
        # Combine scores
        compound_score = (
            vader_scores['compound'] * 0.4 +
            textblob_sentiment.polarity * 0.4 +
            ((positive_count - negative_count) / max(len(text.split()), 1)) * 0.2
        )
        
        # Classify sentiment
        if compound_score >= 0.05:
            sentiment_label = 'positive'
        elif compound_score <= -0.05:
            sentiment_label = 'negative'
        else:
            sentiment_label = 'neutral'
        
        return {
            'label': sentiment_label,
            'compound_score': compound_score,
            'vader_scores': vader_scores,
            'textblob_polarity': textblob_sentiment.polarity,
            'textblob_subjectivity': textblob_sentiment.subjectivity,
            'positive_indicators': positive_count,
            'negative_indicators': negative_count
        }
    
    def extract_keywords_advanced(self, text: str) -> Dict[str, Any]:
        """Advanced keyword extraction with categorization"""
        text_lower = text.lower()
        
        # Extract keywords by category
        categorized_keywords = {}
        for category, keywords in self.keyword_categories.items():
            found_keywords = [kw for kw in keywords if kw in text_lower]
            categorized_keywords[category] = found_keywords
        
        # Extract skill-related phrases
        skill_phrases = self.extract_skill_phrases(text)
        
        # Extract quantitative information
        quantitative_info = self.extract_quantitative_info(text)
        
        # Calculate keyword density
        total_words = len(text.split())
        total_keywords = sum(len(kw_list) for kw_list in categorized_keywords.values())
        keyword_density = total_keywords / total_words if total_words > 0 else 0
        
        return {
            'categorized_keywords': categorized_keywords,
            'skill_phrases': skill_phrases,
            'quantitative_info': quantitative_info,
            'keyword_density': keyword_density,
            'total_keywords': total_keywords
        }
    
    def extract_skill_phrases(self, text: str) -> List[str]:
        """Extract skill-related phrases from text"""
        skill_phrases = []
        
        # Common skill patterns
        skill_patterns = [
            r'proficient in ([\w\s,]+)',
            r'experience with ([\w\s,]+)',
            r'skilled in ([\w\s,]+)',
            r'expertise in ([\w\s,]+)',
            r'familiar with ([\w\s,]+)',
            r'working with ([\w\s,]+)',
            r'using ([\w\s,]+)',
            r'knowledge of ([\w\s,]+)'
        ]
        
        for pattern in skill_patterns:
            matches = re.findall(pattern, text.lower())
            skill_phrases.extend(matches)
        
        return skill_phrases
    
    def extract_quantitative_info(self, text: str) -> Dict[str, List[str]]:
        """Extract quantitative information from text"""
        quantitative_info = {
            'years_experience': [],
            'percentages': [],
            'numbers': [],
            'time_periods': []
        }
        
        # Extract years of experience
        year_patterns = [
            r'(\d+)\s*years?\s*(?:of\s*)?experience',
            r'(\d+)\s*years?\s*(?:of\s*)?work',
            r'(\d+)\s*years?\s*in',
            r'(\d+)\+?\s*years?'
        ]
        
        for pattern in year_patterns:
            matches = re.findall(pattern, text.lower())
            quantitative_info['years_experience'].extend(matches)
        
        # Extract percentages
        percentage_pattern = r'(\d+(?:\.\d+)?)\s*%'
        percentages = re.findall(percentage_pattern, text)
        quantitative_info['percentages'] = percentages
        
        # Extract general numbers
        number_pattern = r'\b(\d+(?:\.\d+)?)\b'
        numbers = re.findall(number_pattern, text)
        quantitative_info['numbers'] = numbers
        
        # Extract time periods
        time_patterns = [
            r'(\d+)\s*months?',
            r'(\d+)\s*weeks?',
            r'(\d+)\s*days?'
        ]
        
        for pattern in time_patterns:
            matches = re.findall(pattern, text.lower())
            quantitative_info['time_periods'].extend(matches)
        
        return quantitative_info
    
    def analyze_communication_quality(self, text: str) -> Dict[str, Any]:
        """Analyze communication quality of the response"""
        words = text.split()
        sentences = sent_tokenize(text)
        
        # Basic metrics
        word_count = len(words)
        sentence_count = len(sentences)
        avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
        
        # Vocabulary diversity
        unique_words = len(set(word.lower() for word in words))
        vocabulary_diversity = unique_words / word_count if word_count > 0 else 0
        
        # Filler word analysis
        filler_count = sum(1 for word in words 
                          if word.lower() in self.filler_words)
        filler_ratio = filler_count / word_count if word_count > 0 else 0
        
        # Clarity indicators
        clarity_count = sum(1 for phrase in self.clarity_indicators 
                          if phrase in text.lower())
        
        # Complexity analysis
        complex_words = [word for word in words if len(word) > 6]
        complexity_ratio = len(complex_words) / word_count if word_count > 0 else 0
        
        # Grammar check (basic)
        grammar_score = self.basic_grammar_check(text)
        
        return {
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_sentence_length': avg_sentence_length,
            'vocabulary_diversity': vocabulary_diversity,
            'filler_ratio': filler_ratio,
            'clarity_indicators': clarity_count,
            'complexity_ratio': complexity_ratio,
            'grammar_score': grammar_score
        }
    
    def basic_grammar_check(self, text: str) -> float:
        """Basic grammar check using simple heuristics"""
        score = 100.0
        
        # Check for proper sentence structure
        sentences = sent_tokenize(text)
        for sentence in sentences:
            if not sentence.strip():
                continue
                
            # Check if sentence starts with capital letter
            if not sentence[0].isupper():
                score -= 5
            
            # Check if sentence ends with proper punctuation
            if not sentence.rstrip().endswith(('.', '!', '?')):
                score -= 5
        
        # Check for subject-verb agreement (basic)
        # This is a simplified check
        if 'is' in text.lower() and 'are' in text.lower():
            # More sophisticated checks would be needed
            pass
        
        return max(0, min(100, score))
    
    def analyze_completeness(self, text: str, question_type: str) -> Dict[str, Any]:
        """Analyze completeness of response based on question type"""
        completeness_score = 0
        missing_elements = []
        
        if question_type == 'introduction':
            # Check for name
            if any(word in text.lower() for word in ['i am', 'i\'m', 'my name', 'name is']):
                completeness_score += 25
            else:
                missing_elements.append('name')
            
            # Check for role/position
            if any(word in text.lower() for word in ['engineer', 'developer', 'analyst', 'manager']):
                completeness_score += 25
            else:
                missing_elements.append('current role')
            
            # Check for experience mention
            if any(word in text.lower() for word in ['experience', 'years', 'worked']):
                completeness_score += 25
            else:
                missing_elements.append('experience')
            
            # Check for enthusiasm
            if any(word in text.lower() for word in ['excited', 'interested', 'passionate']):
                completeness_score += 25
            else:
                missing_elements.append('enthusiasm')
        
        elif question_type == 'experience':
            # Check for specific companies/roles
            if any(word in text.lower() for word in ['company', 'worked at', 'position']):
                completeness_score += 30
            else:
                missing_elements.append('specific companies/roles')
            
            # Check for time periods
            if any(word in text.lower() for word in ['years', 'months', 'since']):
                completeness_score += 35
            else:
                missing_elements.append('time periods')
            
            # Check for achievements
            if any(word in text.lower() for word in ['achieved', 'accomplished', 'improved', 'increased']):
                completeness_score += 35
            else:
                missing_elements.append('specific achievements')
        
        elif question_type == 'skills':
            # Check for technical skills
            tech_skills = [kw for kw in self.keyword_categories['technical_skills'] 
                          if kw in text.lower()]
            if tech_skills:
                completeness_score += 50
            else:
                missing_elements.append('technical skills')
            
            # Check for proficiency levels
            if any(word in text.lower() for word in ['proficient', 'expert', 'experienced', 'familiar']):
                completeness_score += 25
            else:
                missing_elements.append('proficiency levels')
            
            # Check for context/examples
            if any(word in text.lower() for word in ['project', 'work', 'used', 'implemented']):
                completeness_score += 25
            else:
                missing_elements.append('usage context')
        
        return {
            'completeness_score': completeness_score,
            'missing_elements': missing_elements
        }
    
    def comprehensive_analysis(self, text: str, question_type: str = 'general') -> Dict[str, Any]:
        """Perform comprehensive NLP analysis on the text"""
        return {
            'text': text,
            'question_type': question_type,
            'entities': self.extract_entities(text),
            'sentiment': self.analyze_sentiment_advanced(text),
            'keywords': self.extract_keywords_advanced(text),
            'communication_quality': self.analyze_communication_quality(text),
            'completeness': self.analyze_completeness(text, question_type),
            'analysis_timestamp': np.datetime64('now').isoformat()
        }

# Example usage
if __name__ == "__main__":
    nlp = NLPPipeline()
    
    sample_text = """
    Hi, I'm John Smith, a senior software engineer with 8 years of experience in full-stack development. 
    I'm proficient in Python, JavaScript, React, and Node.js. I've worked at two major tech companies 
    where I led development teams and increased system performance by 40%. I'm passionate about 
    building scalable applications and I'm really excited about this opportunity.
    """
    
    result = nlp.comprehensive_analysis(sample_text, 'introduction')
    
    print("=== NLP Analysis Results ===")
    print(f"Sentiment: {result['sentiment']['label']} (Score: {result['sentiment']['compound_score']:.2f})")
    print(f"Technical Keywords: {result['keywords']['categorized_keywords']['technical_skills']}")
    print(f"Communication Quality Score: {result['communication_quality']['grammar_score']:.1f}")
    print(f"Completeness Score: {result['completeness']['completeness_score']}")
    print(f"Word Count: {result['communication_quality']['word_count']}")