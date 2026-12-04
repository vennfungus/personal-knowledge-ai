import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from app.rag.ingestion import ingest_document
from app.rag.embedding import EmbeddingEngine
from app.rag.vector_store import VectorStore
from app.rag.retriever import Retriever
from app.rag.prompt_builder import PromptBuilder
from app.rag.context_filter import ContextFilter
from app.rag.chunk_flow_diagnostic import (
    diagnose_chunk_flow,
    print_chunk_flow_diagnostic
)
from app.eval.citation_validator import CitationValidator
from app.eval.groundedness_evaluator import GroundednessEvaluator
from app.rag.pipeline import RAGPipeline
from app.llm.openrouter_client import OpenRouterLLMClient

from app.eval.keyword_evaluator import KeywordEvaluator
from app.eval.answer_quality_evaluator import AnswerQualityEvaluator


def run_pipeline_for_question(
    pipeline: RAGPipeline,
    question: str,
    top_k: int
) -> dict | None:

    try:
        return pipeline.run(
            query=question,
            top_k=top_k
        )

    except ValueError as error:
        print(f"  Pipeline error: {error}")
        return None

def evaluate_question(
    pipeline_result: dict | None,
    item: dict,
    keyword_evaluator: KeywordEvaluator,
    quality_evaluator: AnswerQualityEvaluator
) -> dict | None:

    if pipeline_result is None:
        return None

    answer = pipeline_result["answer"]
    answerable = bool(item.get("relevant_chunks"))

    # Handle unanswerable questions separately
    if not answerable:
        abstention_correct = len(pipeline_result["sources"]) == 0

        return {
            "question": item["question"],
            "answer": answer,
            "answerable": False,
            "sources": pipeline_result["sources"],
            "abstention_correct": abstention_correct,
            "quality": {
                "overall_score": None,
                "dimensions": {},
                "evaluated_dimensions": 0
            }
        }

    expected_keywords = item.get("expected_keywords") or []

    # 1. Keyword coverage
    keyword_result = keyword_evaluator.evaluate(
        answer=answer,
        expected_keywords=expected_keywords
    )

    # 4. Groundedness and citation results (when available)
    groundedness_result = None

    if pipeline_result.get("groundedness_evaluation") is not None:
        groundedness_result = {
            "score": pipeline_result["groundedness_evaluation"][
                "groundedness_score"
            ]
        }

    citation_result = None

    if pipeline_result.get("valid_citations") is not None:
        citation_result = {
            "is_valid": pipeline_result["valid_citations"].get(
                "is_valid", False
            )
        }

    # 5. Overall score
    quality_result = quality_evaluator.evaluate(
        keyword_result=keyword_result,
        groundedness_result=groundedness_result,
        citation_result=citation_result
    )

    return {
        "question": item["question"],
        "answer": answer,
        "answerable": True,
        "sources": pipeline_result["sources"],
        "keyword_evaluation": {
            "matched_keywords": keyword_result["matched_keywords"],
            "missing_keywords": keyword_result["missing_keywords"],
            "coverage": keyword_result["coverage"]
        },
        "citation_valid": (
            citation_result["is_valid"]
            if citation_result is not None
            else None
        ),
        "groundedness_score": (
            groundedness_result["score"]
            if groundedness_result is not None
            else None
        ),
        "quality": quality_result
    }

def aggregate_report(results: list[dict]) -> dict:

    # Separate answerable and unanswerable questions
    answerable_results = [
        entry for entry in results
        if entry["answerable"]
    ]

    unanswerable_results = [
        entry for entry in results
        if not entry["answerable"]
    ]

    # Calculate overall quality score for answerable questions
    scored = [
        entry["quality"]["overall_score"]
        for entry in answerable_results
        if entry["quality"]["overall_score"] is not None
    ]

    # Calculate abstention accuracy
    abstention_results = [
        entry for entry in unanswerable_results
        if entry.get("abstention_correct") is not None
    ]

    abstention_accuracy = (
        round(
            sum(
                entry["abstention_correct"]
                for entry in abstention_results
            ) / len(abstention_results) * 100,
            2
        )
        if abstention_results else None
    )

    # Calculate average score for each dimension
    dimension_averages = {}

    all_dimension_names = sorted({
        dimension
        for entry in answerable_results
        for dimension in entry["quality"]["dimensions"]
    })

    for name in all_dimension_names:
        values = [
            entry["quality"]["dimensions"][name]
            for entry in answerable_results
            if name in entry["quality"]["dimensions"]
        ]

        if values:
            dimension_averages[name] = round(
                sum(values) / len(values),
                2
            )

    return {
        "questions_run": len(results),
        "answerable_questions": len(answerable_results),
        "unanswerable_questions": len(unanswerable_results),
        "questions_scored": len(scored),
        "overall_average": (
            round(sum(scored) / len(scored), 2)
            if scored else None
        ),
        "dimension_averages": dimension_averages,
        "abstention_accuracy": abstention_accuracy
    }

def main():

    parser = argparse.ArgumentParser(
        description="Answer quality evaluation runner"
    )

    parser.add_argument(
        "--groundedness",
        choices=["on", "off"],
        default="off",
        help="Enable groundedness evaluation (default: off)"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of chunks to retrieve (default: 3)"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Custom report file path"
    )

    args = parser.parse_args()

    enable_groundedness = args.groundedness == "on"

    print("\n=== ANSWER QUALITY EVALUATION ===\n")

    backend_dir = Path(__file__).resolve().parents[1]

    document_path = backend_dir / "data" / "sample_rag.txt"
    questions_path = backend_dir / "data" / "evaluation_questions.json"

    output_path = (
        Path(args.output)
        if args.output
        else backend_dir / "data" / "quality_reports" / (
            "quality_report_"
            + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            + ".json"
        )
    )

    # 1. Load evaluation dataset
    with open(questions_path, "r", encoding="utf-8") as file:
        evaluation_questions = json.load(file)

    print(f"Loaded {len(evaluation_questions)} evaluation questions.")

    # Build pipeline (isolated evaluation database)
    chunks = ingest_document(
        file_path=document_path,
        chunk_size=80,
        overlap=15
    )

    embedding_engine = EmbeddingEngine()

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_engine.embed_texts(texts)

    eval_db_path = backend_dir / "chroma_quality_eval_db"

    if eval_db_path.exists():
        shutil.rmtree(eval_db_path)

    vector_store = VectorStore(
        persist_directory=str(eval_db_path),
        collection_name="quality_evaluation_documents"
    )

    vector_store.add_chunks(chunks, embeddings)

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    llm_client = OpenRouterLLMClient()

    pipeline = RAGPipeline(
        retriever=retriever,
        prompt_builder=PromptBuilder(),
        context_filter=ContextFilter(),
        citation_validator=CitationValidator(),
        llm_client=llm_client,
        enable_groundedness=enable_groundedness,
        groundedness_evaluator=(
            GroundednessEvaluator(llm_client=llm_client)
            if enable_groundedness else None
        )
    )

    keyword_evaluator = KeywordEvaluator()
    quality_evaluator = AnswerQualityEvaluator()

    print(
        f"Groundedness: {'ENABLED' if enable_groundedness else 'disabled'}\n"
    )

    # 2-5. Run and evaluate every question
    results = []

    for index, item in enumerate(evaluation_questions, start=1):
        question = item["question"]

        print(f"[{index}/{len(evaluation_questions)}] {question}")

        if index == 1:
            diagnostic = diagnose_chunk_flow(
                retriever=retriever,
                context_filter=pipeline.context_filter,
                query=question,
                top_k=args.top_k
            )
            print_chunk_flow_diagnostic(diagnostic)

        pipeline_result = run_pipeline_for_question(
            pipeline=pipeline,
            question=question,
            top_k=args.top_k
        )

        entry = evaluate_question(
            pipeline_result=pipeline_result,
            item=item,
            keyword_evaluator=keyword_evaluator,
            quality_evaluator=quality_evaluator
        )

        if entry is None:
            continue

        quality = entry["quality"]

        if entry["answerable"]:

            print(
                f"  Keyword coverage: "
                f"{entry['keyword_evaluation']['coverage']}"
            )

            print(f"  Citation valid:   {entry['citation_valid']}")

            if entry["groundedness_score"] is not None:
                print(
                    f"  Groundedness:     "
                    f"{entry['groundedness_score']}"
                )

            print(f"  Overall score:    {quality['overall_score']}\n")

        else:

            print("  Answerable:       False")
            print(
                f"  Abstention correct: "
                f"{entry['abstention_correct']}"
            )
            print(f"  Sources found:    {len(entry['sources'])}")
            print("  Overall score:    N/A (unanswerable question)\n")

        results.append(entry)

    # 6. Export JSON report
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "top_k": args.top_k,
            "groundedness_enabled": enable_groundedness
        },
        "summary": aggregate_report(results),
        "results": results
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    summary = report["summary"]

    print("=== SUMMARY ===")
    print(f"Questions run:          {summary['questions_run']}")
    print(f"Answerable questions:   {summary['answerable_questions']}")
    print(f"Unanswerable questions: {summary['unanswerable_questions']}")
    print(f"Questions scored:       {summary['questions_scored']}")
    print(f"Overall average:        {summary['overall_average']}")
    print(f"Abstention accuracy:    {summary['abstention_accuracy']}")

    for name, average in summary["dimension_averages"].items():
        print(f"  {name}: {average}")

    print(f"\nReport saved to: {output_path}")
    print("\nAnswer quality evaluation completed!")


if __name__ == "__main__":
    main()
