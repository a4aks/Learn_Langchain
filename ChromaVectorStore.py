from dotenv import load_dotenv
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=True)

embeddings = OpenAIEmbeddings( model = "text-embedding-3-small")

documents = [
    Document(page_content="Python is used in AI and Data Science.", metadata={"course": "Python"}),
    Document(page_content="java is used for enterprise applications.", metadata={"course": "Java"}),
    Document(page_content="SQL manages relational databases.", metadata={"course": "SQL"}),
    Document(page_content="Langchain helps build LLM Application.", metadata={"course": "Langchain"}),
    Document(page_content="AWS provides cloud computing services", metadata={"course": "AWS"})
    ]


vector_store = Chroma.from_documents(  # pyright: ignore[reportUnknownMemberType]
    documents=documents,
    embedding=embeddings,
    collection_name="day5_similarity_search"
)

query = "Which technology is used for AI development?"

results = vector_store.similarity_search(query=query, k=2)

print("Query:", query)
print("\n Search Results")

for index, doc in enumerate(results, start =1):
    print(f"\n Result {index}:")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)