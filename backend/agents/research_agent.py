"""
Research Agent for CrewAI
Handles document research and information retrieval
"""
from typing import List, Dict, Any
from crewai import Agent
from loguru import logger

class ResearchAgent:
    """
    Research Agent specialized in document analysis and information retrieval
    """
    
    def __init__(self, tools: List[Any] = None):
        """
        Initialize Research Agent
        
        Args:
            tools: List of tools available to the agent
        """
        self.tools = tools or []
        self.agent = self._create_agent()
        logger.info("Research Agent initialized")
    
    def _create_agent(self) -> Agent:
        """
        Create the CrewAI Research Agent
        
        Returns:
            Configured Agent instance
        """
        return Agent(
            role="Senior Research Analyst",
            goal="Find and analyze relevant information from documents to answer queries accurately",
            backstory="""You are a senior research analyst with 15+ years of experience in 
            information retrieval and document analysis. You excel at:
            - Finding relevant information quickly and accurately
            - Cross-referencing multiple sources
            - Identifying key facts and evidence
            - Providing comprehensive analysis
            
            Your approach is systematic and thorough, always ensuring accuracy and relevance.""",
            tools=self.tools,
            verbose=True,
            allow_delegation=False,
            max_iter=5,
            llm="ollama/llama3.2:latest"
        )
    
    def create_research_task(self, query: str, documents: List[str]) -> str:
        """
        Create a research task description
        
        Args:
            query: User query
            documents: Available documents
        
        Returns:
            Task description
        """
        return f"""
        Research Task: {query}
        
        Available Documents:
        {chr(10).join(documents)}
        
        Instructions:
        1. Search through all available documents
        2. Identify relevant information
        3. Extract specific quotes and facts
        4. Note source documents and pages
        5. Provide confidence assessment
        
        Deliverables:
        - Key findings with citations
        - Relevant quotes
        - Source references
        - Confidence levels
        """
