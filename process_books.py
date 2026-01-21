from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
import os

with open("/mt/data/file-F25bbcqPc8wqLrfU6rR3XW", "r", encoding="utf-8") as f:
    book_text = f.read()


splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = splitter.split_text(book_text)


vectorstore = FAISS.from_text(texts, embedding=OpenAIEmbeddings())


vectorstore.save_local("faiss_index")
print("✅ Book data stored successfully!")