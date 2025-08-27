import React, { useState } from 'react';
import { Phone, Mic, MicOff, Play, Pause, Brain, FileText, TrendingUp, AlertCircle, CheckCircle, XCircle } from 'lucide-react';

interface ConversationTurn {
  speaker: 'agent' | 'candidate';
  text: string;
  timestamp: string;
  sentiment?: 'positive' | 'neutral' | 'negative';
  keywords?: string[];
}

interface ScreeningResult {
  candidateName: string;
  overallSentiment: 'positive' | 'neutral' | 'negative';
  keyInsights: string[];
  recommendation: 'proceed' | 'escalate' | 'reject';
  score: number;
  concerns: string[];
  strengths: string[];
}

function App() {
  const [isCallActive, setIsCallActive] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [currentQuestion, setCurrentQuestion] = useState(0);
  const [conversation, setConversation] = useState<ConversationTurn[]>([]);
  const [screeningResult, setScreeningResult] = useState<ScreeningResult | null>(null);
  const [showAnalysis, setShowAnalysis] = useState(false);

  const screeningQuestions = [
    "Hello! Thank you for your interest in our position. Could you please introduce yourself?",
    "Great! Can you tell me about your relevant work experience?",
    "What are your key technical skills?",
    "What is your current location, and are you willing to relocate if needed?",
    "What is your notice period, and when would you be available to join?",
    "Do you have any questions about the role or our company?"
  ];

  const mockConversation: ConversationTurn[] = [
    {
      speaker: 'agent',
      text: "Hello! Thank you for your interest in our position. Could you please introduce yourself?",
      timestamp: "10:30:15",
    },
    {
      speaker: 'candidate',
      text: "Hi, I'm Sarah Johnson. I'm a software engineer with 5 years of experience in full-stack development. I'm really excited about this opportunity.",
      timestamp: "10:30:45",
      sentiment: 'positive',
      keywords: ['software engineer', '5 years', 'full-stack development', 'excited']
    },
    {
      speaker: 'agent',
      text: "Great! Can you tell me about your relevant work experience?",
      timestamp: "10:31:00",
    },
    {
      speaker: 'candidate',
      text: "I've worked at two companies so far. At my current job, I've been developing React applications and Node.js APIs. I've led a team of 3 developers on a major project that increased user engagement by 40%.",
      timestamp: "10:31:30",
      sentiment: 'positive',
      keywords: ['React', 'Node.js', 'led team', 'increased engagement', '40%']
    },
    {
      speaker: 'agent',
      text: "What are your key technical skills?",
      timestamp: "10:32:00",
    },
    {
      speaker: 'candidate',
      text: "I'm proficient in JavaScript, TypeScript, React, Node.js, Python, and SQL. I also have experience with cloud platforms like AWS and Docker for containerization.",
      timestamp: "10:32:20",
      sentiment: 'positive',
      keywords: ['JavaScript', 'TypeScript', 'React', 'Node.js', 'Python', 'SQL', 'AWS', 'Docker']
    }
  ];

  const mockResult: ScreeningResult = {
    candidateName: "Sarah Johnson",
    overallSentiment: 'positive',
    keyInsights: [
      "Strong technical background with 5 years of experience",
      "Leadership experience managing a team of 3 developers",
      "Demonstrated impact with 40% increase in user engagement",
      "Comprehensive skill set including modern web technologies"
    ],
    recommendation: 'proceed',
    score: 85,
    concerns: [
      "No mention of specific industry experience"
    ],
    strengths: [
      "Technical expertise in full-stack development",
      "Leadership and team management experience",
      "Quantifiable achievements and impact",
      "Enthusiasm and positive attitude"
    ]
  };

  const startCall = () => {
    setIsCallActive(true);
    setIsRecording(true);
    setCurrentQuestion(0);
    setConversation([]);
    setScreeningResult(null);
    setShowAnalysis(false);
  };

  const endCall = () => {
    setIsCallActive(false);
    setIsRecording(false);
    setConversation(mockConversation);
    setScreeningResult(mockResult);
    setShowAnalysis(true);
  };

  const toggleRecording = () => {
    setIsRecording(!isRecording);
  };

  const getSentimentColor = (sentiment: string) => {
    switch (sentiment) {
      case 'positive': return 'text-green-600';
      case 'negative': return 'text-red-600';
      default: return 'text-yellow-600';
    }
  };

  const getSentimentIcon = (sentiment: string) => {
    switch (sentiment) {
      case 'positive': return <CheckCircle className="w-5 h-5 text-green-600" />;
      case 'negative': return <XCircle className="w-5 h-5 text-red-600" />;
      default: return <AlertCircle className="w-5 h-5 text-yellow-600" />;
    }
  };

  const getRecommendationColor = (recommendation: string) => {
    switch (recommendation) {
      case 'proceed': return 'bg-green-100 text-green-800 border-green-200';
      case 'escalate': return 'bg-yellow-100 text-yellow-800 border-yellow-200';
      case 'reject': return 'bg-red-100 text-red-800 border-red-200';
      default: return 'bg-gray-100 text-gray-800 border-gray-200';
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100">
      <div className="container mx-auto px-4 py-8">
        <header className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">Voice AI Agent</h1>
          <p className="text-xl text-gray-600">Intelligent Telephonic Candidate Screening</p>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Call Interface */}
          <div className="bg-white rounded-xl shadow-lg p-6">
            <div className="flex items-center justify-between mb-6">
              <h2 className="text-2xl font-semibold text-gray-800">Call Interface</h2>
              <div className="flex items-center space-x-2">
                {isCallActive && (
                  <div className="flex items-center space-x-1 text-green-600">
                    <div className="w-2 h-2 bg-green-600 rounded-full animate-pulse"></div>
                    <span className="text-sm font-medium">Live</span>
                  </div>
                )}
              </div>
            </div>

            <div className="space-y-4">
              <div className="flex items-center justify-center space-x-4">
                {!isCallActive ? (
                  <button
                    onClick={startCall}
                    className="bg-green-600 hover:bg-green-700 text-white px-8 py-3 rounded-lg font-medium transition-colors flex items-center space-x-2"
                  >
                    <Phone className="w-5 h-5" />
                    <span>Start Call</span>
                  </button>
                ) : (
                  <div className="flex space-x-3">
                    <button
                      onClick={toggleRecording}
                      className={`${isRecording ? 'bg-red-600 hover:bg-red-700' : 'bg-gray-600 hover:bg-gray-700'} text-white px-6 py-3 rounded-lg font-medium transition-colors flex items-center space-x-2`}
                    >
                      {isRecording ? <MicOff className="w-5 h-5" /> : <Mic className="w-5 h-5" />}
                      <span>{isRecording ? 'Mute' : 'Unmute'}</span>
                    </button>
                    <button
                      onClick={endCall}
                      className="bg-red-600 hover:bg-red-700 text-white px-6 py-3 rounded-lg font-medium transition-colors flex items-center space-x-2"
                    >
                      <Phone className="w-5 h-5" />
                      <span>End Call</span>
                    </button>
                  </div>
                )}
              </div>

              {isCallActive && (
                <div className="bg-blue-50 rounded-lg p-4">
                  <div className="flex items-center space-x-2 mb-2">
                    <Brain className="w-5 h-5 text-blue-600" />
                    <span className="font-medium text-blue-800">Current Question:</span>
                  </div>
                  <p className="text-gray-700">{screeningQuestions[currentQuestion]}</p>
                </div>
              )}

              {isCallActive && (
                <div className="bg-gray-50 rounded-lg p-4">
                  <div className="flex items-center justify-center space-x-2">
                    <div className="flex space-x-1">
                      {[1, 2, 3, 4, 5].map((i) => (
                        <div
                          key={i}
                          className={`w-2 h-8 bg-blue-600 rounded-full animate-pulse`}
                          style={{ animationDelay: `${i * 0.1}s` }}
                        ></div>
                      ))}
                    </div>
                    <span className="text-sm text-gray-600">Listening...</span>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Conversation Transcript */}
          <div className="bg-white rounded-xl shadow-lg p-6">
            <div className="flex items-center justify-between mb-6">
              <h2 className="text-2xl font-semibold text-gray-800">Conversation Transcript</h2>
              <FileText className="w-6 h-6 text-gray-600" />
            </div>

            <div className="space-y-4 max-h-96 overflow-y-auto">
              {conversation.length === 0 ? (
                <p className="text-gray-500 text-center py-8">No conversation yet. Start a call to begin screening.</p>
              ) : (
                conversation.map((turn, index) => (
                  <div
                    key={index}
                    className={`flex ${turn.speaker === 'agent' ? 'justify-start' : 'justify-end'}`}
                  >
                    <div
                      className={`max-w-md px-4 py-3 rounded-lg ${
                        turn.speaker === 'agent'
                          ? 'bg-blue-100 text-blue-800'
                          : 'bg-gray-100 text-gray-800'
                      }`}
                    >
                      <div className="flex items-center justify-between mb-1">
                        <span className="font-medium text-sm">
                          {turn.speaker === 'agent' ? 'AI Agent' : 'Candidate'}
                        </span>
                        <span className="text-xs text-gray-500">{turn.timestamp}</span>
                      </div>
                      <p className="text-sm">{turn.text}</p>
                      {turn.sentiment && (
                        <div className="flex items-center space-x-1 mt-2">
                          {getSentimentIcon(turn.sentiment)}
                          <span className={`text-xs font-medium ${getSentimentColor(turn.sentiment)}`}>
                            {turn.sentiment}
                          </span>
                        </div>
                      )}
                      {turn.keywords && turn.keywords.length > 0 && (
                        <div className="flex flex-wrap gap-1 mt-2">
                          {turn.keywords.map((keyword, i) => (
                            <span
                              key={i}
                              className="px-2 py-1 bg-indigo-100 text-indigo-700 text-xs rounded-full"
                            >
                              {keyword}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Analysis Results */}
        {showAnalysis && screeningResult && (
          <div className="mt-8 bg-white rounded-xl shadow-lg p-6">
            <div className="flex items-center justify-between mb-6">
              <h2 className="text-2xl font-semibold text-gray-800">Screening Analysis</h2>
              <TrendingUp className="w-6 h-6 text-gray-600" />
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
              <div className="bg-blue-50 rounded-lg p-4">
                <div className="flex items-center space-x-2 mb-2">
                  <Brain className="w-5 h-5 text-blue-600" />
                  <span className="font-medium text-blue-800">Overall Score</span>
                </div>
                <p className="text-2xl font-bold text-blue-600">{screeningResult.score}/100</p>
              </div>

              <div className="bg-green-50 rounded-lg p-4">
                <div className="flex items-center space-x-2 mb-2">
                  {getSentimentIcon(screeningResult.overallSentiment)}
                  <span className="font-medium text-green-800">Sentiment</span>
                </div>
                <p className={`text-lg font-semibold ${getSentimentColor(screeningResult.overallSentiment)}`}>
                  {screeningResult.overallSentiment}
                </p>
              </div>

              <div className="bg-purple-50 rounded-lg p-4">
                <div className="flex items-center space-x-2 mb-2">
                  <CheckCircle className="w-5 h-5 text-purple-600" />
                  <span className="font-medium text-purple-800">Strengths</span>
                </div>
                <p className="text-2xl font-bold text-purple-600">{screeningResult.strengths.length}</p>
              </div>

              <div className="bg-yellow-50 rounded-lg p-4">
                <div className="flex items-center space-x-2 mb-2">
                  <AlertCircle className="w-5 h-5 text-yellow-600" />
                  <span className="font-medium text-yellow-800">Concerns</span>
                </div>
                <p className="text-2xl font-bold text-yellow-600">{screeningResult.concerns.length}</p>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div>
                <h3 className="text-lg font-semibold text-gray-800 mb-4">Key Insights</h3>
                <ul className="space-y-2">
                  {screeningResult.keyInsights.map((insight, index) => (
                    <li key={index} className="flex items-start space-x-2">
                      <CheckCircle className="w-4 h-4 text-green-600 mt-0.5 flex-shrink-0" />
                      <span className="text-gray-700">{insight}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div>
                <h3 className="text-lg font-semibold text-gray-800 mb-4">Recommendation</h3>
                <div className={`inline-flex items-center px-4 py-2 rounded-lg border ${getRecommendationColor(screeningResult.recommendation)}`}>
                  <span className="font-medium text-sm uppercase tracking-wide">
                    {screeningResult.recommendation}
                  </span>
                </div>
                <div className="mt-4 space-y-4">
                  <div>
                    <h4 className="font-medium text-gray-800 mb-2">Strengths:</h4>
                    <ul className="space-y-1">
                      {screeningResult.strengths.map((strength, index) => (
                        <li key={index} className="flex items-start space-x-2">
                          <CheckCircle className="w-3 h-3 text-green-600 mt-1 flex-shrink-0" />
                          <span className="text-sm text-gray-700">{strength}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <h4 className="font-medium text-gray-800 mb-2">Areas of Concern:</h4>
                    <ul className="space-y-1">
                      {screeningResult.concerns.map((concern, index) => (
                        <li key={index} className="flex items-start space-x-2">
                          <AlertCircle className="w-3 h-3 text-yellow-600 mt-1 flex-shrink-0" />
                          <span className="text-sm text-gray-700">{concern}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;