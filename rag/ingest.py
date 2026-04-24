from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 🔥 Load embedding model
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

docs = []

files = [
    "docs/Workout_Guide.pdf",
    "docs/Diet.pdf",
    "docs/Motivation_QA.pdf"
]

# =========================
# 📄 LOAD PDFs
# =========================
for file in files:
    loader = PyPDFLoader(file)
    docs.extend(loader.load())

# =========================
# ✂️ SPLIT TEXT (VERY IMPORTANT)
# =========================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

split_docs = text_splitter.split_documents(docs)

# =========================
# 💾 STORE IN CHROMA DB
# =========================
db = Chroma.from_documents(
    split_docs,
    embedding,
    persist_directory="db"
)

db.persist()

print("✅ RAG Successfully Created!")