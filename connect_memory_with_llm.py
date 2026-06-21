import os
from dotenv import load_dotenv

# -----------------------------
# Load .env
# -----------------------------
load_dotenv()
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("Please set HF_TOKEN in your .env file.")

# -----------------------------
# Imports
# -----------------------------
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS

# -----------------------------
# HuggingFace LLM setup
# -----------------------------
HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"

llm = HuggingFaceEndpoint(
    repo_id=HUGGINGFACE_REPO_ID,
    task="conversational",  # <-- changed from text-generation
    temperature=0.5,
    max_new_tokens=512
)


# -----------------------------
# Load FAISS vectorstore
# -----------------------------
DB_FAISS_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# -----------------------------
# Custom prompt
# -----------------------------
CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Don't provide anything outside of the given context.

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""

prompt_template = PromptTemplate(
    template=CUSTOM_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

# -----------------------------
# User query input
# -----------------------------
user_query = input("Write your query here: ")

# Retrieve top 3 relevant chunks from FAISS
docs = db.similarity_search(user_query, k=3)
context_text = "\n\n".join([doc.page_content for doc in docs])

# Format prompt
prompt_text = prompt_template.format(context=context_text, question=user_query)

response = llm.generate([prompt_text])
response_text = response[0].text


# -----------------------------
# Print results
# -----------------------------
print("\nRESULT:\n", response_text)
print("\nSOURCE DOCUMENTS:\n")
for i, doc in enumerate(docs):
    print(f"Document {i+1}:\n{doc.page_content}\n{'-'*50}")
