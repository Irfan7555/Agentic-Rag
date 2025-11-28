"""
CrewAI Agent Orchestrator for Agentic RAG
"""
import asyncio
import os
from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger

from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool

from backend.agents.research_agent import ResearchAgent
from backend.agents.qa_agent import QAAgent
from backend.utils.ollama_client import OllamaClient
from backend.utils.phoenix_client import PhoenixClient

class DocumentSearchTool(BaseTool):
    """Tool for searching through documents"""
    name: str = "document_search"
    description: str = "Search through indexed documents for relevant information"
    vector_index: Any = None  # Pydantic v2 compatibility

    def __init__(self, vector_index):
        super().__init__()
        self.vector_index = vector_index
    
    def _run(self, query: str) -> str:
        """Execute document search"""
        try:
            retriever = self.vector_index.as_retriever(similarity_top_k=5)
            results = retriever.retrieve(query)
            
            formatted_results = []
            for i, node in enumerate(results, 1):
                formatted_results.append(
                    f"Result {i} (Score: {node.score:.3f}):\n{node.node.text[:500]}..."
                )
            
            return "\n\n".join(formatted_results)
        except Exception as e:
            return f"Error searching documents: {str(e)}"

class ContextAnalysisTool(BaseTool):
    """Tool for analyzing conversation context"""
    name: str = "context_analysis"
    description: str = "Analyze conversation history to understand context and user intent"
    memory: Any = None  # Pydantic v2 compatibility

    def __init__(self, memory):
        super().__init__()
        self.memory = memory
    
    def _run(self, session_id: str) -> str:
        """Analyze conversation context"""
        try:
            # This would be async in production
            context = asyncio.run(self.memory.get_conversation(session_id))
            
            if not context:
                return "No conversation history available"
            
            summary = f"Conversation has {len(context)} messages.\n"
            summary += "Recent topics discussed:\n"
            
            for msg in context[-5:]:
                role = msg.get("role", "unknown")
                content = msg.get("content", "")[:100]
                summary += f"- {role}: {content}...\n"
            
            return summary
        except Exception as e:
            return f"Error analyzing context: {str(e)}"

class AgentOrchestrator:
    """
    Orchestrates CrewAI agents for processing RAG queries
    """
    
    def __init__(
        self,
        ollama_client: OllamaClient,
        vector_index,
        reranker,
        phoenix_client: PhoenixClient
    ):
        self.ollama_client = ollama_client
        self.vector_index = vector_index
        self.reranker = reranker
        self.phoenix_client = phoenix_client

        # Configure LLM for CrewAI using Ollama
        # Set dummy API key to bypass OpenAI validation
        os.environ["OPENAI_API_KEY"] = "NA"
        
        # Determine Ollama URL (default to host.docker.internal for Docker, localhost for local)
        ollama_url = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
        
        # Ensure base URL ends with /v1
        base_url = f"{ollama_url}/v1"
        os.environ["OPENAI_API_BASE"] = base_url
        os.environ["OLLAMA_API_BASE"] = ollama_url
        
    

        # Initialize tools
        self._initialize_tools()

        # Initialize agents
        self._initialize_agents()

        logger.info("Agent Orchestrator initialized")
    
    def _initialize_tools(self):
        """Initialize tools for agents"""
        self.document_search_tool = DocumentSearchTool(self.vector_index)

        # CrewAI uses BaseTool directly
        self.tools = [
            self.document_search_tool
        ]
    
    def _initialize_agents(self):
        """Initialize CrewAI agents"""
        # Load agent prompts from Phoenix
        research_prompt = self.phoenix_client.get_prompt("research_agent")
        qa_prompt = self.phoenix_client.get_prompt("qa_agent")
        
        # Research Agent
        self.research_agent = Agent(
            role="Research Specialist",
            goal="Find and analyze relevant information from documents",
            backstory=research_prompt or """You are an expert research specialist with deep expertise
            in information retrieval and document analysis. Your role is to find the most relevant
            information from the knowledge base to answer user queries accurately.""",
            tools=self.tools,
            llm="ollama/llama3.2:latest",
            verbose=True,
            allow_delegation=False
        )

        # QA Agent
        self.qa_agent = Agent(
            role="Question Answering Expert",
            goal="Provide accurate, well-structured answers with proper citations",
            backstory=qa_prompt or """You are a question-answering expert who excels at synthesizing
            information and providing clear, accurate responses. You always cite your sources and
            ensure answers are comprehensive yet concise.""",
            tools=[],
            llm="ollama/llama3.2:latest",
            verbose=True,
            allow_delegation=False
        )
    
    async def process_with_agents(
        self,
        query: str,
        enhanced_query: str,
        documents: List[Dict[str, Any]],
        context_messages: List[Dict[str, str]],
        session_id: str,  # Added for agentic tracking
        model: str,
        temperature: float,
        max_tokens: int
    ) -> Dict[str, Any]:
        """
        Process query using CrewAI agents
        
        Args:
            query: Original user query
            enhanced_query: Enhanced query with context
            documents: Retrieved and re-ranked documents
            context_messages: Conversation history
            model: LLM model to use
            temperature: Generation temperature
            max_tokens: Maximum tokens
        
        Returns:
            Agent response with citations and metadata
        """
        try:
            with self.phoenix_client.trace_span("agent_processing") as span:
                span.set_attribute("query", query)
                span.set_attribute("num_documents", len(documents))
                
                # Format documents for agents
                formatted_docs = self._format_documents_for_agents(documents)
                
                # Create research task
                research_task = Task(
                    description=f"""
                    Research the following query using the provided documents:
                    
                    Query: {enhanced_query}
                    
                    Documents:
                    {formatted_docs}
                    
                    Provide a comprehensive analysis of relevant information found.
                    Include specific quotes and references to source documents.
                    """,
                    agent=self.research_agent,
                    expected_output="A detailed research summary with relevant findings and citations"
                )
                
                # Create QA task
                qa_task = Task(
                    description=f"""
                    Based on the research findings, answer this user question:
                    
                    Question: {query}
                    
                    Conversation Context:
                    {self._format_context(context_messages)}
                    
                    Provide a clear, accurate answer with proper citations in the format [1], [2], etc.
                    Ensure the answer is contextually appropriate and addresses the user's specific needs.
                    """,
                    agent=self.qa_agent,
                    expected_output="A well-structured answer with citations",
                    context=[research_task]  # Depends on research task
                )
                
                # Create crew
                crew = Crew(
                    agents=[self.research_agent, self.qa_agent],
                    tasks=[research_task, qa_task],
                    process=Process.sequential,
                    verbose=True
                )
                
                # Execute crew tasks
                result = crew.kickoff()
                
                # Parse agent outputs
                response = self._parse_agent_response(result)
                
                # Add metadata
                response["metadata"] = {
                    "model": model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "agents_used": ["research_agent", "qa_agent"],
                    "documents_processed": len(documents)
                }
                
                span.set_attribute("agent_response_length", len(response.get("response", "")))
                
                logger.info("Agent processing completed successfully")
                return response
                
        except Exception as e:
            logger.error(f"Error in agent processing: {str(e)}")
            # Fallback to direct LLM response with agentic endpoint
            return await self._fallback_response(query, documents, session_id, model, temperature, max_tokens)
    
    def _format_documents_for_agents(self, documents: List[Dict[str, Any]]) -> str:
        """
        Format documents for agent consumption
        
        Args:
            documents: List of documents
        
        Returns:
            Formatted document string
        """
        formatted = []
        
        for i, doc in enumerate(documents, 1):
            content = doc.get("contextual_content", doc.get("content", ""))
            source = doc.get("metadata", {}).get("source", "Unknown")
            score = doc.get("rerank_score", doc.get("score", 0))
            
            formatted.append(f"""
Document [{i}]
Source: {source}
Relevance Score: {score:.3f}
Content:
{content[:1000]}...
---
            """)
        
        return "\n".join(formatted)
    
    def _format_context(self, context_messages: List[Dict[str, str]]) -> str:
        """
        Format conversation context for agents
        
        Args:
            context_messages: Conversation history
        
        Returns:
            Formatted context string
        """
        if not context_messages:
            return "No previous conversation"
        
        formatted = []
        for msg in context_messages[-5:]:  # Last 5 messages
            role = msg.get("role", "unknown")
            content = msg.get("content", "")[:200]
            formatted.append(f"{role.upper()}: {content}")
        
        return "\n".join(formatted)
    
    def _parse_agent_response(self, crew_output) -> Dict[str, Any]:
        """
        Parse CrewAI output into structured response
        
        Args:
            crew_output: Raw crew output
        
        Returns:
            Structured response
        """
        try:
            # Extract the final answer from QA agent
            response_text = str(crew_output)
            
            # Extract citations if present
            citations = self._extract_citations(response_text)
            
            # Get step-by-step reasoning (if available)
            steps = self._extract_reasoning_steps(response_text)
            
            return {
                "response": response_text,
                "citations": citations,
                "steps": steps
            }
            
        except Exception as e:
            logger.error(f"Error parsing agent response: {str(e)}")
            return {
                "response": str(crew_output),
                "citations": [],
                "steps": []
            }
    
    def _extract_citations(self, text: str) -> List[int]:
        """
        Extract citation numbers from text
        
        Args:
            text: Response text
        
        Returns:
            List of citation numbers
        """
        import re
        
        # Find all [n] patterns
        pattern = r'\[(\d+)\]'
        matches = re.findall(pattern, text)
        
        return [int(m) for m in matches]
    
    def _extract_reasoning_steps(self, text: str) -> List[str]:
        """
        Extract reasoning steps from agent output
        
        Args:
            text: Agent output text
        
        Returns:
            List of reasoning steps
        """
        steps = []
        
        # Look for numbered steps or bullet points
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith(('1.', '2.', '3.', '•', '-', '*')):
                steps.append(line)
        
        return steps
    
    async def _fallback_response(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        session_id: str,  # Added for agentic tracking
        model: str,
        temperature: float,
        max_tokens: int
    ) -> Dict[str, Any]:
        """
        Fallback to direct agentic LLM response if agents fail
        Uses Ollama client directly

        Args:
            query: User query
            documents: Retrieved documents
            session_id: Session identifier for response tracking
            model: LLM model
            temperature: Generation temperature
            max_tokens: Maximum tokens

        Returns:
            Fallback response
        """
        try:
            # Format documents
            context = "\n\n".join([
                f"Document {i+1}: {doc.get('content', '')[:500]}..."
                for i, doc in enumerate(documents[:3])
            ])

            # Create messages for agentic endpoint
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant that answers questions based on provided context."
                },
                {
                    "role": "user",
                    "content": f"""Based on the following context, answer the question:

Context:
{context}

Question: {query}

Answer:"""
                }
            ]

            # Use Ollama chat completion
            result = await self.ollama_client.chat_completion(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens
            )

            # Extract content
            content = ""
            if "choices" in result and len(result["choices"]) > 0:
                content = result["choices"][0]["message"]["content"]

            return {
                "response": content,
                "citations": [],
                "steps": ["Direct Ollama response (fallback)"]
            }
            
        except Exception as e:
            logger.error(f"Error in fallback response: {str(e)}")
            return {
                "response": "I apologize, but I'm unable to process your query at this time.",
                "citations": [],
                "steps": ["Error in processing"]
            }
