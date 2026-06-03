from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

texts = [
    "what is your model?",
    "hello i am shubham",
    "bas aise hi"
]

vectors = embedding.embed_documents(texts)

print(len(vectors))      # 3
print(len(vectors[0]))   # 384 dimensions
print(vectors[0][:5])    # first 5 values