# Voice AI Agent for Telephonic Screening

A comprehensive Voice AI Agent system designed for automated telephonic screening of candidates. This solution combines advanced NLP, sentiment analysis, and intelligent decision-making to provide efficient and accurate candidate evaluation.

## 🎯 Overview

This project implements a complete Voice AI Agent system that can:
- Conduct automated telephonic interviews
- Transcribe and analyze candidate responses
- Perform sentiment analysis and keyword extraction
- Make intelligent screening decisions
- Generate comprehensive feedback reports

## 🚀 Features

### Core Functionality
- **Automated Call Interface**: Simulated telephonic screening with predefined questions
- **Real-time Transcription**: Audio-to-text conversion using Whisper API integration
- **Advanced NLP Pipeline**: Comprehensive text analysis including sentiment, keywords, and communication quality
- **Intelligent Decision Making**: AI-powered screening recommendations
- **Professional UI**: Clean, responsive interface for HR professionals

### Technical Capabilities
- **Sentiment Analysis**: Multi-layered sentiment detection using VADER, TextBlob, and custom algorithms
- **Keyword Extraction**: Domain-specific keyword categorization (technical skills, experience, soft skills)
- **Communication Quality Assessment**: Grammar, clarity, and professionalism evaluation
- **Reasoning Engine**: Advanced decision-making logic with escalation triggers
- **Real-time Processing**: WebSocket-based real-time communication

## 🏗️ Architecture

### Frontend (React + TypeScript)
- Interactive call interface with live audio visualization
- Real-time conversation transcript display
- Comprehensive analysis dashboard
- Responsive design with professional styling

### Backend (Python + FastAPI)
- RESTful API with WebSocket support
- Modular NLP pipeline
- Advanced reasoning engine
- Session management and data persistence

### Core Components

1. **Voice AI Agent** (`voice_ai_agent.py`)
   - Main orchestrator for screening sessions
   - Handles audio transcription and analysis
   - Generates final screening decisions

2. **NLP Pipeline** (`nlp_pipeline.py`)
   - Advanced text analysis capabilities
   - Named entity recognition
   - Communication quality assessment
   - Quantitative information extraction

3. **Agent Reasoning** (`agent_reasoning.py`)
   - Intelligent decision-making logic
   - Tone issue detection
   - Escalation trigger analysis
   - Comprehensive feedback generation

## 📊 Analysis Features

### Sentiment Analysis
- **Multi-source Analysis**: Combines VADER, TextBlob, and custom sentiment detection
- **Conversation Tracking**: Monitors sentiment trends throughout the interview
- **Confidence Scoring**: Provides confidence levels for sentiment predictions

### Keyword Extraction
- **Technical Skills**: Programming languages, frameworks, tools
- **Experience Indicators**: Years, achievements, responsibilities
- **Soft Skills**: Communication, leadership, teamwork
- **Education**: Degrees, certifications, training

### Communication Quality
- **Grammar Assessment**: Basic grammar and structure evaluation
- **Clarity Indicators**: Use of specific examples and clear explanations
- **Filler Word Detection**: Identifies excessive use of filler words
- **Vocabulary Diversity**: Measures richness of vocabulary used

### Decision Making
- **Weighted Scoring**: Combines multiple factors with configurable weights
- **Escalation Triggers**: Identifies when human review is needed
- **Rejection Criteria**: Defines clear criteria for candidate rejection
- **Recommendation Confidence**: Provides confidence levels for decisions

## 🔧 Technical Implementation

### NLP Technologies
- **spaCy**: Advanced natural language processing
- **NLTK**: Natural language toolkit for text analysis
- **TextBlob**: Simple API for diving into common NLP tasks
- **scikit-learn**: Machine learning library for text analysis

### API Integration
- **OpenAI Whisper**: Speech-to-text transcription
- **Transformers**: Hugging Face transformers for sentiment analysis
- **FastAPI**: Modern, fast web framework for building APIs

### Frontend Technologies
- **React**: Component-based UI library
- **TypeScript**: Type-safe JavaScript development
- **Tailwind CSS**: Utility-first CSS framework
- **Lucide React**: Icon library for consistent UI elements

## 📈 Screening Process

### 1. Question Flow
1. **Introduction**: Candidate background and overview
2. **Experience**: Work history and achievements
3. **Technical Skills**: Specific competencies and tools
4. **Location**: Geographic preferences and relocation willingness
5. **Availability**: Notice period and start date
6. **Questions**: Candidate inquiries about the role

### 2. Analysis Pipeline
1. **Speech Recognition**: Convert audio to text
2. **NLP Analysis**: Extract insights from text
3. **Sentiment Evaluation**: Assess emotional tone
4. **Keyword Matching**: Identify relevant skills and experience
5. **Quality Assessment**: Evaluate communication effectiveness
6. **Decision Making**: Generate screening recommendation

### 3. Output Generation
1. **Scoring**: Comprehensive scoring across multiple dimensions
2. **Recommendations**: Clear proceed/escalate/reject decisions
3. **Feedback**: Detailed feedback for hiring teams
4. **Insights**: Actionable insights for next steps

## 🎨 UI/UX Features

### Professional Design
- **Modern Interface**: Clean, Apple-inspired design aesthetics
- **Intuitive Navigation**: Easy-to-use interface for HR professionals
- **Real-time Updates**: Live conversation and analysis updates
- **Responsive Layout**: Works seamlessly across devices

### Interactive Elements
- **Live Audio Visualization**: Real-time audio level indicators
- **Conversation Transcript**: Formatted chat-like interface
- **Analysis Dashboard**: Comprehensive results presentation
- **Score Visualization**: Clear metrics and recommendations

## 🔮 Future Enhancements

### Technical Improvements
- **Voice Cloning**: More natural AI voice generation
- **Advanced NLP**: Custom domain-specific language models
- **Integration APIs**: Connect with ATS and HR systems
- **Multi-language Support**: Support for multiple languages

### Feature Additions
- **Video Calling**: Video interview capabilities
- **Custom Questions**: Configurable question sets
- **Team Collaboration**: Multi-reviewer workflows
- **Analytics Dashboard**: Historical screening analytics

## 🛠️ Setup and Installation

### Prerequisites
```bash
# Python 3.8+
# Node.js 16+
# npm or yarn
```

### Backend Setup
```bash
cd src/python-backend
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python main.py
```

### Frontend Setup
```bash
npm install
npm run dev
```

### Environment Variables
Create a `.env` file with:
```env
OPENAI_API_KEY=your_openai_api_key_here
HUGGINGFACE_API_KEY=your_huggingface_api_key_here
```

## 📝 Usage Example

```python
# Initialize the agent
agent = VoiceAIAgent()

# Sample candidate responses
responses = [
    "Hi, I'm Sarah Johnson, a software engineer with 5 years of experience...",
    "I've worked at two companies developing React applications...",
    "I'm proficient in JavaScript, Python, and AWS...",
    # ... more responses
]

# Process screening session
result = agent.process_screening_session("Sarah Johnson", responses)

# Get recommendation
print(f"Recommendation: {result['screening_result']['recommendation']}")
print(f"Score: {result['screening_result']['total_score']}/100")
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- OpenAI for Whisper speech recognition
- Hugging Face for transformer models
- The open-source NLP community
- React and TypeScript communities

---

**Note**: This is a demonstration project for the Cog Culture internship assignment. The system showcases advanced AI capabilities for automated candidate screening while maintaining professional standards and ethical AI practices.