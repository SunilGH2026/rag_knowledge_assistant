import argparse
from rag_core import ingest
p = argparse.ArgumentParser()
p.add_argument("file")
a = p.parse_args()
print(ingest(a.file))
