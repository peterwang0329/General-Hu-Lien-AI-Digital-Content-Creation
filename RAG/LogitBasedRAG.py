import logging
import os
import math
import re
import numpy as np
import ollama
from langchain_core.documents import Document

# 配置日誌
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
log_path = os.path.join(base_dir, 'Debug', 'debug_rag.log')
os.makedirs(os.path.dirname(log_path), exist_ok=True)

logger = logging.getLogger('rag_debugger')
if not logger.handlers:
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)

class LogitBasedRAG:
    """
    Logit-based RAG 實現
    
    此方法結合了向量檢索與 LLM 的 Logits (對數機率) 評分機制。
    流程:
    1. 初步檢索: 使用向量搜尋獲取較多數量的候選文檔 (例如 k*2 或 k*3)。
    2. Logit 評分: 將每個候選文檔與查詢一起輸入 LLM，詢問其相關性。
       通過檢查 "是"(Yes) 或 "高"(High) 等 Token 的 Logits (機率) 來計算相關性分數。
    3. 重排序: 根據 Logit 分數對文檔進行重新排序，返回前 k 個最佳結果。
    
    優點: 利用 LLM 強大的語意理解能力來過濾不相關的檢索結果，提高準確度。
    """
    def __init__(self, vector_db):
        self.vector_db = vector_db
        self.client = vector_db.client
        self.embedding_model = vector_db.embedding_model
        self.collection_name = vector_db.collection_name
        
        # 使用 Ollama
        self.model = "llama3.1:8b" # 默認使用 llama3.1
        self.temperature = 0.1

    def search(self, query, k=5, initial_k=10, **kwargs):
        """
        執行 Logit-based RAG 搜尋
        
        Args:
            query: 使用者查詢
            k: 最終返回的文檔數量
            initial_k: 初步檢索的文檔數量 (通常大於 k)
            
        Returns:
            List[Document]: 排序後的文檔列表
        """
        logger.info("="*80)
        logger.info(f"搜尋算法: LogitBasedRAG (Ollama)")
        logger.info(f"查詢語句: {query}")
        
        # 1. 執行標準向量搜尋獲取候選集
        candidates = self._vector_search(query, k=initial_k)
        logger.info(f"初步檢索獲得 {len(candidates)} 個候選文檔")
        
        if not candidates:
            return []
            
        # 2. 為每個文檔計算 Logit 分數 (實際上是 LLM 評分)
        scored_docs = []
        for doc in candidates:
            score = self._calculate_score(query, doc.page_content) # 改名為 _calculate_score 
            doc.metadata['logit_score'] = score
            scored_docs.append((doc, score))
            logger.info(f"文檔片段 (前30字): {doc.page_content[:30]}... | 評分: {score:.4f}")
            
        # 3. 根據分數排序 (降序)
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # 4. 選擇前 k 個 best key
        final_docs = [doc for doc, score in scored_docs[:k]]
        
        logger.info(f"Logit 重排序完成，返回 {len(final_docs)} 個文檔")
        for i, (doc, score) in enumerate(scored_docs[:k]):
            logger.info(f"第 {i+1} 名 | 分數: {score:.2f} | 文檔片段: {doc.page_content[:50]}...")

        return final_docs

    def _vector_search(self, query, k):
        """執行基礎向量搜尋"""
        query_vector = self.embedding_model.embed_query(query)
        
        try:
            if hasattr(self.client, 'search'):
                search_result = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    limit=k
                )
            else:
                search_result = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=k
                ).points
                
            # 轉換為 Document 對象
            docs = []
            for hit in search_result:
                payload = hit.payload
                text = payload.get("page_content", "")
                metadata = {k: v for k, v in payload.items() if k != "page_content"}
                # 保存原始向量分數
                metadata["vector_score"] = hit.score 
                docs.append(Document(page_content=text, metadata=metadata))
                
            return docs
            
        except Exception as e:
            logger.error(f"向量搜尋失敗: {e}")
            return []

    def _calculate_score(self, query, content):
        """
        利用 LLM 直接評分計算文檔與查詢的相關性分數
        """
        # 使用 Chain of Thought Prompting (CoT) 來避免 <think> 標籤干擾
        # 並且放寬解析邏輯，不要被 <think> 影響
        prompt = f"""
        任務：評估文檔與問題的相關性。
        範圍：0-100分。(分數越高,資料相關性越高)
        
        問題: {query}
        文檔片段: {content[:1000]}
        
        請*直接*輸出分數數字，例如: 87
        """
        
        try:
            response = ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一個評估*文檔*與*問題*間的*相關性*的機器。只輸出一個數字。"},
                    {"role": "user", "content": prompt}
                ],
                options={
                    "temperature": self.temperature,
                     "num_predict": 1024 # 限制輸出長度，Ollama 使用 num_predict
                }
            )
            
            content = response['message']['content'].strip()
            
            # 清理可能的 <think> 標籤內容
            content_clean = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
            
            # 嘗試提取數字
            matches = re.findall(r'\d+', content_clean)
            if matches:
                score = int(matches[-1]) # 取最後一個數字
                # 確保分數在範圍內
                score = max(0, min(100, score))
                return score / 100.0 # 正規化到 0-1
            else:
                logger.warning(f"無法從回應中提取數字 (原始): {content}")
                return 0.0
            
        except Exception as e:
            logger.error(f"評分計算失敗: {e}")
            return 0.0
