

import os
from rag_pipeline import SimpleRAG


def main():
    rag = SimpleRAG(docs_path="part3_rag/docs", chunk_size=350, overlap=50)
    rag.build_knowledge_base()

    queries = [
        "How should the robot handle fragile items?",
        "What's the maximum weight capacity for gripper arm?",
        "What safety checks are needed before moving hazardous materials?",
        "How should pallets be handled?",
        "What to do if camera feed is noisy?"
    ]

    output_dir = "part3_rag/results"
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, "rag_demo_answers.txt")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("RAG DEMO OUTPUT (Queries + Answers)\n")
        f.write("=" * 90 + "\n\n")

        for i, q in enumerate(queries, start=1):

            result = rag.ask(q, top_k=1)

            f.write(f"Q{i}: {result['query']}\n")
            f.write("-" * 90 + "\n")

            # Final answer
            f.write("FINAL ANSWER:\n")
            f.write(result["final_answer"] + "\n\n")

            # # Retrieved evidence
            # f.write("RETRIEVED CONTEXT (EVIDENCE):\n")

            # for j, item in enumerate(result["retrieved_chunks"], start=1):
            #     f.write(f"\n--- Context {j} (Source: {item['source']}) ---\n")
            #     f.write(item["chunk"] + "\n")

            f.write("\n" + "=" * 90 + "\n\n")

    print(f"✅ All query answers saved in: {output_file}")


if __name__ == "__main__":
    main()
