from config import collection

print("Фрагментів у базі:", collection.count())
data = collection.get(limit=3, include=["documents", "metadatas"])
for doc_id, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
    print(f"\n[{doc_id}] {meta}\n{doc[:150]}...")
