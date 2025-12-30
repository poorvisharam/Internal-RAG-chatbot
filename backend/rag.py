from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

CHROMA_PATH = "chroma_db"

def get_rag_chain():
    # Embedding model (must match ingestion)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Persistent Chroma vector store
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    # LLM for answer generation
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )
    
    # Prompt template
    prompt = PromptTemplate.from_template(
"""Answer the question based only on the following context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{input}

Answer:
"""
    )

    # Retriever (top-k preserved)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # docs = retriever.invoke(RunnablePassthrough())
    # context_text = "\n\n".join([doc.page_content for doc in docs])
    # sources = [doc.metadata.get("source", "Unknown") for doc in docs]


    # Retrieval chain (modern RAG)
    chain = (
        {"context": retriever, "input": RunnablePassthrough()}
        | DebugDocuments()
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

from langchain_core.runnables import Runnable

class DebugDocuments(Runnable):
    """Custom Runnable to inspect documents in the chain."""
    def invoke(self, input, run_manager=None):
        docs = input.get("context", [])
        print("=== Debug Documents in Runnable ===")
        for i, doc in enumerate(docs, 1):
            print(f"Document {i}: {doc.page_content} ...")
            print("Metadata:", doc.metadata)
        return input  # Pass it forward
