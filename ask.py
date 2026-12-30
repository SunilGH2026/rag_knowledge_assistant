import argparse
from rag_core import answer
p = argparse.ArgumentParser()
p.add_argument("question")
a = p.parse_args()
result = answer(a.question)
print(result["answer"])
print("\nRetrieved sources:")
for s in result["sources"]:
    print(f"- {s['filename']} chunk {s['chunk_index']} similarity={s['similarity']}")
