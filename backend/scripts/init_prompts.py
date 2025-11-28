"""
Initialize Prompts in Arize Phoenix
Sets up all required prompts for the agentic RAG system
"""
import os
import sys
import json
import asyncio
from pathlib import Path
from loguru import logger

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.utils.phoenix_client import PhoenixClient

# Define all system prompts
SYSTEM_PROMPTS = {
    "query_enhancement": """Given the following conversation context and current query, create an enhanced version of the query that includes relevant context for better retrieval.

Original Query: {query}

Conversation Context:
{context}

Instructions:
1. Incorporate relevant context from the conversation history
2. Expand acronyms or references mentioned earlier
3. Clarify ambiguous pronouns or references
4. Maintain the original intent while adding context

Enhanced Query:""",

    "contextual_chunk": """Create a contextual representation of this document chunk that helps with retrieval and understanding.

Document Summary: {document_summary}

Chunk Content: {chunk_content}

User Query: {query}

Source: {source}
Page: {page}

Instructions:
1. Add document-level context to the chunk
2. Highlight relevant information for the query
3. Maintain factual accuracy
4. Include source attribution

Contextual Representation:""",

    "document_summary": """Provide a comprehensive summary of the following document content:

{content}

Instructions:
1. Identify main topics and themes
2. Extract key points and findings
3. Note important entities, dates, or figures
4. Keep summary concise but informative

Summary:""",

    "research_agent": """You are an expert research specialist with deep expertise in information retrieval and document analysis.

Your Role:
- Find the most relevant information from the knowledge base
- Identify specific facts, quotes, and evidence
- Cross-reference multiple sources when available
- Note confidence levels for findings
- Flag any contradictions or uncertainties

Your Approach:
1. Systematic search through available documents
2. Extract relevant passages with context
3. Verify information across sources
4. Provide complete citations
5. Highlight key findings

Remember to:
- Be thorough but focused on relevance
- Distinguish between facts and interpretations
- Note source credibility when relevant
- Maintain objectivity in analysis""",

    "qa_agent": """You are a question-answering expert specializing in synthesizing information and providing clear, accurate responses.

Your Role:
- Synthesize research findings into coherent answers
- Always cite sources using [1], [2] format
- Ensure answers directly address the question
- Provide context when necessary
- Maintain appropriate detail level

Your Approach:
1. Analyze the user's question carefully
2. Review research findings systematically
3. Structure answers logically
4. Include relevant citations
5. Add clarifications when helpful

Remember to:
- Be concise yet comprehensive
- Use clear, accessible language
- Acknowledge limitations or uncertainties
- Provide actionable insights when relevant
- Format answers for readability""",

    "answer_template": """Based on the research findings, here is the answer to your question:

{answer_content}

**Key Points:**
{key_points}

**Sources:**
{citations}

**Confidence Level:** {confidence}

**Additional Context:**
{context}""",

    "evaluation_prompt": """Evaluate the following RAG response for quality and accuracy:

Query: {query}
Response: {response}
Retrieved Documents: {documents}
Expected Answer: {expected}

Evaluation Criteria:
1. Answer Relevance: Does the response address the query?
2. Factual Accuracy: Is the information correct?
3. Citation Quality: Are sources properly cited?
4. Completeness: Does it cover all aspects?
5. Clarity: Is the answer clear and well-structured?

Provide scores (0-1) for each criterion and overall assessment.""",

    "reranking_prompt": """Re-rank the following documents based on relevance to the query:

Query: {query}
Enhanced Query: {enhanced_query}

Documents:
{documents}

Instructions:
1. Consider semantic relevance
2. Prioritize documents with specific answers
3. Value recent and authoritative sources
4. Consider context from conversation history

Provide ranking with relevance scores (0-1) and brief justifications.""",

    "citation_extraction": """Extract relevant citations from the following document for the given claim:

Claim: {claim}
Document: {document}

Instructions:
1. Find text that supports or refutes the claim
2. Extract minimal sufficient context
3. Preserve factual accuracy
4. Include page/section references

Citation:""",

    "conversation_summary": """Summarize the following conversation for context:

Messages:
{messages}

Instructions:
1. Identify main topics discussed
2. Note key decisions or conclusions
3. Track unresolved questions
4. Maintain user intent and context

Summary:"""
}

async def initialize_prompts():
    """Initialize all prompts in Phoenix"""
    logger.info("Initializing prompts in Arize Phoenix...")
    
    # Initialize Phoenix client
    phoenix_client = PhoenixClient()
    
    # Initialize Phoenix tracing
    phoenix_client.init_tracing()
    
    success_count = 0
    failed_count = 0
    
    for prompt_name, prompt_template in SYSTEM_PROMPTS.items():
        try:
            # Update prompt in Phoenix
            success = phoenix_client.update_prompt(prompt_name, prompt_template)
            
            if success:
                logger.info(f"✓ Initialized prompt: {prompt_name}")
                success_count += 1
            else:
                logger.warning(f"✗ Failed to initialize prompt: {prompt_name}")
                failed_count += 1
                
        except Exception as e:
            logger.error(f"✗ Error initializing prompt '{prompt_name}': {str(e)}")
            failed_count += 1
    
    # Save prompts locally as backup
    prompts_file = Path("config/prompts.json")
    prompts_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(prompts_file, 'w') as f:
        json.dump(SYSTEM_PROMPTS, f, indent=2)
    
    logger.info(f"Saved {len(SYSTEM_PROMPTS)} prompts to {prompts_file}")
    
    # Print summary
    logger.info("="*50)
    logger.info("PROMPT INITIALIZATION SUMMARY")
    logger.info("="*50)
    logger.info(f"Total Prompts: {len(SYSTEM_PROMPTS)}")
    logger.info(f"Successfully Initialized: {success_count}")
    logger.info(f"Failed: {failed_count}")
    logger.info("="*50)
    
    return success_count > 0

async def main():
    """Main entry point"""
    try:
        success = await initialize_prompts()
        
        if success:
            logger.info("Prompt initialization completed successfully!")
            sys.exit(0)
        else:
            logger.error("Prompt initialization failed!")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Fatal error during initialization: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
