import os
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS

# -----------------------------
# Step 0: HuggingFace setup
# -----------------------------
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("Please set HF_TOKEN in your environment variables.")

HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"

# -----------------------------
# Step 1: Load LLM
# -----------------------------
def load_llm(repo_id):
    llm = HuggingFaceEndpoint(
        repo_id=repo_id,
        task="text-generation",
        model_kwargs={
            "use_auth_token": HF_TOKEN,
            "temperature": 0.5,
            "max_new_tokens": 512
        }
    )
    return llm

# -----------------------------
# Step 2: Setup prompt
# -----------------------------
CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer. 
Don't provide anything outside of the given context.

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""

def set_custom_prompt(template):
    return PromptTemplate(template=template, input_variables=["context", "question"])

# -----------------------------
# Step 3: Load FAISS vectorstore
# -----------------------------
DB_FAISS_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# -----------------------------
# Step 4: Create QA chain
# -----------------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(HUGGINGFACE_REPO_ID),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)}
)

# -----------------------------
# Step 5: Run query
# -----------------------------
user_query = input("Write your query here: ")
response = qa_chain.run(user_query)

print("\nRESULT:\n", response)
