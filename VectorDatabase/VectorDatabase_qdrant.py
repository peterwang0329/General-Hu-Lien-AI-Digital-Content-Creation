import os
import numpy as np
import logging
from datetime import datetime
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredWordDocumentLoader, JSONLoader
from qdrant_client import QdrantClient, models
from langchain_core.documents import Document

# 自定義 E5 嵌入模型
class CustomE5Embedding(HuggingFaceEmbeddings):
    def embed_documents(self, texts):
        texts = [f"passage: {t}" for t in texts]
        return super().embed_documents(texts)
    def embed_query(self, text):
        return super().embed_query(f"query: {text}")
    
class VectorDB:
    def __init__(self, model_name = None):
        if model_name is None:
            self.embedding_model = CustomE5Embedding( 
                model_name="intfloat/multilingual-e5-small"
            )
        else:
            self.embedding_model = model_name
        
        # 初始化 Qdrant 客戶端
        self.client = QdrantClient(path="VectorDatabase/qdrant_db")
        self.collection_name = "vector_db"

    # 載入文件
    def load_documents(self, directory): 
        directory = os.path.abspath(directory)
        print("Loading documents from directory:", directory)
        
        os.makedirs(directory, exist_ok=True)
        if not os.listdir(directory):
            print(f"請將你的 .txt, .pdf, .docx 檔案放到這個資料夾中： {directory}")
            raise ValueError(f"Directory {directory} does not contain any files.")

        loaders = []
        for file in os.listdir(directory):
            path = os.path.join(directory, file)
            if file.endswith('.txt'):
                loaders.append(TextLoader(path))
            elif file.endswith('.pdf'):
                loaders.append(PyPDFLoader(path))
            elif file.endswith('.docx'):
                loaders.append(UnstructuredWordDocumentLoader(path))
            elif file.endswith('.json'):
                loaders.append(JSONLoader(path, jq_schema='.[] | .answer', text_content=False))
            else:
                continue

        return loaders

    # 創建 Qdrant 向量資料庫
    def create_vectorstore(self, directory):
        """別名方法，為了相容性"""
        self.create_qdrant_vectorstore(directory)

    def create_qdrant_vectorstore(self, directory):
        os.makedirs(directory, exist_ok=True)
        loaders = self.load_documents(directory)
        documents = [loader.load() for loader in loaders]
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        split_docs = [text_splitter.split_documents(doc) for doc in documents]
        all_docs = [doc for sublist in split_docs for doc in sublist]

        if not all_docs:
            print("No documents found.")
            return

        # 獲取嵌入向量維度
        print("Detecting embedding dimension...")
        sample_embedding = self.embedding_model.embed_query("test")
        vector_size = len(sample_embedding)
        print(f"Vector size: {vector_size}")

        # 重新創建集合
        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )

        # 批量處理和上傳
        batch_size = 64
        print(f"Starting upload of {len(all_docs)} documents...")
        for i in range(0, len(all_docs), batch_size):
            batch_docs = all_docs[i:i + batch_size]
            texts = [doc.page_content for doc in batch_docs]
            metadatas = [doc.metadata for doc in batch_docs]
            
            # 生成嵌入
            embeddings = self.embedding_model.embed_documents(texts)
            
            # 準備 Points
            points = [
                models.PointStruct(
                    id=i + j,
                    vector=embedding,
                    payload={"page_content": text, **metadata}
                )
                for j, (text, metadata, embedding) in enumerate(zip(texts, metadatas, embeddings))
            ]
            
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            print(f"Uploaded batch {i // batch_size + 1}/{len(all_docs) // batch_size + 1}")
            
        print(f"Successfully created Qdrant vectorstore in '{self.collection_name}' collection via local path 'qdrant_db'")

    def load_vectorstore(self):
        """
        對於 Qdrant，這主要是檢查 Collection 是否存在。
        修改返回值以返回可操作的物件 (self 或 client 封裝)，而不是 boolean。
        這裡我們返回 self，因為 Qdrant 的操作是透過 client 直接進行的，而不是像 FAISS 那樣有一個單獨的 vectorstore 物件。
        為了兼容性，我們讓它看起來像是 FAISS 的 retriever。
        """
        try:
            self.client.get_collection(self.collection_name)
            # 返回 self 作為 vectorstore，以便 LLM 類可以呼叫 as_retriever (我們會模擬它)
            return self
        except Exception as e:
            print(f"Failed to load collection: {e}")
            return None
