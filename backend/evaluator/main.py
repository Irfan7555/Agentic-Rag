"""
RAG Evaluator - Console Application for RAG System Evaluation
Uses RAGAs (Retrieval-Augmented Generation Assessment) framework
"""
import os
import sys
import json
import asyncio
import argparse
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import pandas as pd
from loguru import logger

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
    answer_correctness,
    answer_similarity
)
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from backend.core.rag_engine import RAGEngine
from backend.utils.database import Database
from backend.utils.phoenix_client import PhoenixClient
from backend.utils.ollama_client import OllamaClient
from backend.core.memory import ConversationMemory

# Configure logging
logger.add("logs/evaluator.log", rotation="10 MB", retention="7 days", level="INFO")

class RAGEvaluator:
    """
    RAG System Evaluator using RAGAs framework
    """
    
    def __init__(
        self,
        rag_engine: RAGEngine = None,
        phoenix_client: PhoenixClient = None,
        test_data_path: str = None
    ):
        """
        Initialize RAG Evaluator
        
        Args:
            rag_engine: RAG engine instance to evaluate
            phoenix_client: Phoenix client for tracing
            test_data_path: Path to test dataset
        """
        self.rag_engine = rag_engine
        self.phoenix_client = phoenix_client or PhoenixClient()
        self.test_data_path = test_data_path
        
        # Initialize components if not provided
        if not self.rag_engine:
            self._initialize_rag_engine()
        
        # Configure RAGAs metrics
        self._configure_metrics()
        
        logger.info("RAG Evaluator initialized")
    
    def _initialize_rag_engine(self):
        """Initialize RAG engine for evaluation"""
        database = Database()
        ollama_client = OllamaClient()
        memory = ConversationMemory()
        
        self.rag_engine = RAGEngine(
            database=database,
            phoenix_client=self.phoenix_client,
            ollama_client=ollama_client,
            memory=memory
        )
        
        logger.info("RAG Engine initialized for evaluation")
    
    def _configure_metrics(self):
        """Configure RAGAs evaluation metrics"""
        self.metrics = [
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
            answer_correctness,
            answer_similarity
        ]
        
        logger.info(f"Configured {len(self.metrics)} evaluation metrics")
    
    async def evaluate(
        self,
        test_queries: List[Dict[str, Any]] = None,
        save_results: bool = True,
        output_dir: str = "./evaluation_results"
    ) -> Dict[str, Any]:
        """
        Evaluate RAG system performance
        
        Args:
            test_queries: List of test queries with expected answers
            save_results: Whether to save results to file
            output_dir: Directory to save results
        
        Returns:
            Evaluation results with metrics
        """
        start_time = datetime.now()
        
        # Load test data if not provided
        if test_queries is None:
            test_queries = self._load_test_data()
        
        logger.info(f"Starting evaluation with {len(test_queries)} test queries")
        
        try:
            with self.phoenix_client.trace_span("rag_evaluation") as span:
                span.set_attribute("num_queries", len(test_queries))
                
                # Prepare evaluation samples
                evaluation_samples = []
                
                for i, test_item in enumerate(test_queries):
                    logger.info(f"Processing test query {i+1}/{len(test_queries)}")
                    
                    # Extract test data
                    query = test_item.get("query", "")
                    expected_answer = test_item.get("expected_answer", "")
                    reference_contexts = test_item.get("reference_contexts", [])
                    
                    # Get RAG response
                    rag_response = await self.rag_engine.process_query(
                        query=query,
                        session_id=f"eval_{i}",
                        temperature=0.3,  # Lower temperature for consistent evaluation
                        top_k=5
                    )
                    
                    # Extract response components
                    generated_answer = rag_response.get("content", "")
                    retrieved_contexts = [
                        doc.get("content", "")
                        for doc in rag_response.get("metadata", {}).get("documents", [])
                    ]
                    
                    # Create RAGAs sample
                    sample = SingleTurnSample(
                        user_input=query,
                        response=generated_answer,
                        retrieved_contexts=retrieved_contexts,
                        reference=expected_answer,
                        reference_contexts=reference_contexts if reference_contexts else None
                    )
                    
                    evaluation_samples.append(sample)
                    
                    # Log individual result
                    logger.debug(f"Query: {query[:100]}...")
                    logger.debug(f"Generated: {generated_answer[:100]}...")
                    logger.debug(f"Expected: {expected_answer[:100]}...")
                
                # Run RAGAs evaluation
                logger.info("Running RAGAs evaluation...")
                
                # Create dataset
                from ragas import EvaluationDataset
                eval_dataset = EvaluationDataset(samples=evaluation_samples)
                
                # Configure LLM wrapper for evaluation (using LM Studio)
                from langchain.llms.base import LLM
                
                class OllamaLLM(LLM):
                    """Wrapper for Ollama as LangChain LLM"""
                    
                    @property
                    def _llm_type(self) -> str:
                        return "ollama"
                    
                    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
                        # Call Ollama synchronously
                        client = OllamaClient()
                        messages = [{"role": "user", "content": prompt}]
                        response = asyncio.run(client.chat_completion(
                            messages=messages,
                            temperature=0.3,
                            max_tokens=500
                        ))
                        
                        if "choices" in response and len(response["choices"]) > 0:
                            return response["choices"][0]["message"]["content"]
                        return ""
                
                # Wrap for RAGAs
                llm_wrapper = LangchainLLMWrapper(OllamaLLM())
                
                # Configure embeddings
                from langchain.embeddings import HuggingFaceEmbeddings
                embeddings = HuggingFaceEmbeddings(
                    model_name="all-MiniLM-L6-v2"
                )
                embeddings_wrapper = LangchainEmbeddingsWrapper(embeddings)
                
                # Run evaluation
                evaluation_results = evaluate(
                    dataset=eval_dataset,
                    metrics=self.metrics,
                    llm=llm_wrapper,
                    embeddings=embeddings_wrapper,
                    show_progress=True
                )
                
                # Process results
                results = self._process_evaluation_results(
                    evaluation_results,
                    test_queries,
                    evaluation_samples
                )
                
                # Calculate duration
                duration = (datetime.now() - start_time).total_seconds()
                results["evaluation_metadata"]["duration_seconds"] = duration
                
                span.set_attribute("evaluation_duration", duration)
                span.set_attribute("avg_answer_relevancy", results["metrics"]["answer_relevancy"]["mean"])
                span.set_attribute("avg_faithfulness", results["metrics"]["faithfulness"]["mean"])
                
                # Save results if requested
                if save_results:
                    self._save_results(results, output_dir)
                
                # Log summary
                logger.info("="*50)
                logger.info("EVALUATION SUMMARY")
                logger.info("="*50)
                logger.info(f"Total Queries: {len(test_queries)}")
                logger.info(f"Duration: {duration:.2f} seconds")
                logger.info("\nMetric Scores:")
                for metric_name, metric_data in results["metrics"].items():
                    logger.info(f"  {metric_name}: {metric_data['mean']:.3f} (±{metric_data['std']:.3f})")
                
                return results
                
        except Exception as e:
            logger.error(f"Error during evaluation: {str(e)}")
            raise
    
    def _load_test_data(self) -> List[Dict[str, Any]]:
        """
        Load test data from file
        
        Returns:
            List of test queries
        """
        if self.test_data_path:
            test_path = Path(self.test_data_path)
            
            if test_path.exists():
                with open(test_path, 'r') as f:
                    return json.load(f)
        
        # Default test data if no file provided
        return [
            {
                "query": "What is the main purpose of the RAG system?",
                "expected_answer": "The RAG system combines retrieval and generation to provide accurate answers from a knowledge base.",
                "reference_contexts": []
            },
            {
                "query": "How does the system handle document indexing?",
                "expected_answer": "The system uses Docling for document processing and LlamaIndex with PGVector for indexing.",
                "reference_contexts": []
            },
            {
                "query": "What are the key components of the architecture?",
                "expected_answer": "Key components include OpenWebUI frontend, FastAPI backend, CrewAI agents, Arize Phoenix for observability, and PostgreSQL with PGVector.",
                "reference_contexts": []
            }
        ]
    
    def _process_evaluation_results(
        self,
        raw_results,
        test_queries: List[Dict[str, Any]],
        samples: List[Any]
    ) -> Dict[str, Any]:
        """
        Process raw evaluation results
        
        Args:
            raw_results: Raw RAGAs evaluation results
            test_queries: Original test queries
            samples: Evaluation samples
        
        Returns:
            Processed results
        """
        results = {
            "evaluation_metadata": {
                "timestamp": datetime.now().isoformat(),
                "num_queries": len(test_queries),
                "metrics_used": [m.name for m in self.metrics]
            },
            "metrics": {},
            "detailed_results": [],
            "aggregated_scores": {}
        }
        
        # Extract metric scores
        for metric in self.metrics:
            metric_name = metric.name
            
            if hasattr(raw_results, metric_name):
                scores = getattr(raw_results, metric_name)
                
                # Calculate statistics
                import numpy as np
                results["metrics"][metric_name] = {
                    "mean": float(np.mean(scores)),
                    "std": float(np.std(scores)),
                    "min": float(np.min(scores)),
                    "max": float(np.max(scores)),
                    "scores": [float(s) for s in scores]
                }
        
        # Create detailed results for each query
        for i, (query_data, sample) in enumerate(zip(test_queries, samples)):
            detailed_result = {
                "query_id": i,
                "query": query_data["query"],
                "expected_answer": query_data["expected_answer"],
                "generated_answer": sample.response,
                "retrieved_contexts": sample.retrieved_contexts,
                "metrics": {}
            }
            
            # Add individual metric scores
            for metric_name in results["metrics"]:
                if i < len(results["metrics"][metric_name]["scores"]):
                    detailed_result["metrics"][metric_name] = results["metrics"][metric_name]["scores"][i]
            
            results["detailed_results"].append(detailed_result)
        
        # Calculate aggregated scores
        results["aggregated_scores"] = {
            "overall_score": np.mean([
                results["metrics"][m]["mean"]
                for m in results["metrics"]
            ]),
            "retrieval_quality": np.mean([
                results["metrics"].get("context_precision", {}).get("mean", 0),
                results["metrics"].get("context_recall", {}).get("mean", 0)
            ]),
            "generation_quality": np.mean([
                results["metrics"].get("answer_relevancy", {}).get("mean", 0),
                results["metrics"].get("faithfulness", {}).get("mean", 0)
            ])
        }
        
        return results
    
    def _save_results(self, results: Dict[str, Any], output_dir: str):
        """
        Save evaluation results to files
        
        Args:
            results: Evaluation results
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Generate timestamp for filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save JSON results
        json_path = output_path / f"evaluation_results_{timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Saved JSON results to: {json_path}")
        
        # Save CSV for metrics
        metrics_df = pd.DataFrame(results["metrics"]).T
        csv_path = output_path / f"evaluation_metrics_{timestamp}.csv"
        metrics_df.to_csv(csv_path)
        
        logger.info(f"Saved metrics CSV to: {csv_path}")
        
        # Save detailed results as CSV
        detailed_df = pd.DataFrame(results["detailed_results"])
        detailed_csv_path = output_path / f"evaluation_detailed_{timestamp}.csv"
        detailed_df.to_csv(detailed_csv_path, index=False)
        
        logger.info(f"Saved detailed CSV to: {detailed_csv_path}")
        
        # Create summary report
        report_path = output_path / f"evaluation_report_{timestamp}.md"
        self._create_report(results, report_path)
        
        logger.info(f"Saved report to: {report_path}")
    
    def _create_report(self, results: Dict[str, Any], report_path: Path):
        """
        Create markdown evaluation report
        
        Args:
            results: Evaluation results
            report_path: Path to save report
        """
        report = []
        
        report.append("# RAG System Evaluation Report")
        report.append(f"\n**Date**: {results['evaluation_metadata']['timestamp']}")
        report.append(f"**Queries Evaluated**: {results['evaluation_metadata']['num_queries']}")
        report.append(f"**Duration**: {results['evaluation_metadata'].get('duration_seconds', 'N/A')} seconds")
        
        report.append("\n## Overall Scores")
        report.append(f"- **Overall Score**: {results['aggregated_scores']['overall_score']:.3f}")
        report.append(f"- **Retrieval Quality**: {results['aggregated_scores']['retrieval_quality']:.3f}")
        report.append(f"- **Generation Quality**: {results['aggregated_scores']['generation_quality']:.3f}")
        
        report.append("\n## Metric Details")
        for metric_name, metric_data in results["metrics"].items():
            report.append(f"\n### {metric_name.replace('_', ' ').title()}")
            report.append(f"- Mean: {metric_data['mean']:.3f}")
            report.append(f"- Std Dev: {metric_data['std']:.3f}")
            report.append(f"- Min: {metric_data['min']:.3f}")
            report.append(f"- Max: {metric_data['max']:.3f}")
        
        report.append("\n## Sample Results")
        for i, result in enumerate(results["detailed_results"][:3], 1):
            report.append(f"\n### Query {i}")
            report.append(f"**Question**: {result['query']}")
            report.append(f"\n**Generated Answer**: {result['generated_answer'][:200]}...")
            report.append(f"\n**Expected Answer**: {result['expected_answer'][:200]}...")
            
            if result.get("metrics"):
                report.append("\n**Scores**:")
                for metric, score in result["metrics"].items():
                    report.append(f"- {metric}: {score:.3f}")
        
        # Write report
        with open(report_path, 'w') as f:
            f.write("\n".join(report))

async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="RAG System Evaluator using RAGAs"
    )
    
    parser.add_argument(
        "--test-data",
        "-t",
        type=str,
        help="Path to test data JSON file"
    )
    
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="./evaluation_results",
        help="Directory to save evaluation results"
    )
    
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to file"
    )
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = RAGEvaluator(test_data_path=args.test_data)
    
    try:
        # Run evaluation
        results = await evaluator.evaluate(
            save_results=not args.no_save,
            output_dir=args.output_dir
        )
        
        # Print summary
        print("\n" + "="*50)
        print("EVALUATION COMPLETE")
        print("="*50)
        print(f"Overall Score: {results['aggregated_scores']['overall_score']:.3f}")
        print(f"Results saved to: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
