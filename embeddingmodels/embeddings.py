from langchain_openai import OpenAIEmbeddings


from dotenv import load_dotenv
load_dotenv()

embeddings = OpenAIEmbeddings(
    model = "text-embedding-3-large",
    dimensions=64
)

texts = [
    "what is your model?",
    "helo i am shubham",
    "bas aise hi"
]


# vector = embeddings.embed_query("you are going to learn Gen AI.")
vector = embeddings.embed_documents(texts)


print(vector)