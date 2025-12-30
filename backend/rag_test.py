

from rag import get_rag_chain
from dotenv import load_dotenv
import os

load_dotenv()
print(os.getenv("OPENAI_API_KEY"))

chain = get_rag_chain()
result = chain.invoke("Your question here?")
print(result)