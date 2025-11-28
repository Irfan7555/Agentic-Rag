"""
Question Answering Agent for CrewAI
Handles answer generation and synthesis
"""
from typing import List, Dict, Any
from crewai import Agent
from loguru import logger

class QAAgent:
    """
    QA Agent specialized in answer generation and synthesis
    """
    
    def __init__(self, tools: List[Any] = None):
        """
        Initialize QA Agent
        
        Args:
            tools: List of tools available to the agent
        """
        self.tools = tools or []
        self.agent = self._create_agent()
        logger.info("QA Agent initialized")
    
    def _create_agent(self) -> Agent:
        """
        Create the CrewAI QA Agent
        
        Returns:
            Configured Agent instance
        """
        return Agent(
            role="Senior QA Specialist",
            goal="Provide accurate, well-structured answers with proper citations",
            backstory="""You are a senior question-answering specialist with expertise in:
            - Synthesizing complex information
            - Creating clear, concise answers
            - Proper citation and attribution
            - Ensuring factual accuracy
            
            You always cite sources using [1], [2] format and ensure answers are 
            comprehensive yet accessible to the audience.""",
            tools=self.tools,
            verbose=True,
            allow_delegation=False,
            max_iter=3,
            llm="ollama/llama3.2:latest",
        )
    
    def create_qa_task(
        self,
        query: str,
        research_findings: str,
        context: str = ""
    ) -> str:
        """
        Create a QA task description
        
        Args:
            query: User query
            research_findings: Research results
            context: Conversation context
        
        Returns:
            Task description
        """
        return f"""
        Question: {query}
        
        Research Findings:
        {research_findings}
        
        Conversation Context:
        {context if context else "No previous context"}
        
        Instructions:
        1. Analyze the research findings
        2. Structure a comprehensive answer
        3. Include proper citations [1], [2], etc.
        4. Ensure factual accuracy
        5. Address the question directly
        
        Requirements:
        - Clear and concise language
        - Logical structure
        - All claims must be cited
        - Acknowledge any limitations
        """
