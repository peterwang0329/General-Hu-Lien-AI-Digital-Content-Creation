import logging
import os
from langchain_core.documents import Document

# 配置日誌
# 建立 Debug 資料夾與 log 檔案路徑
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
log_path = os.path.join(base_dir, 'Debug', 'debug_rag.log')
os.makedirs(os.path.dirname(log_path), exist_ok=True)

# 設定專屬的 rag_debugger logger
logger = logging.getLogger('rag_debugger')
# 避免重複添加 handler
if not logger.handlers:
    logger.setLevel(logging.INFO)
    # 使用 mode='a' 附加模式，或是 'w' 覆蓋模式，視需求而定。這裡使用 'a' 保留歷史
    fh = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)

class StandardRAG:
    def __init__(self, vector_db):
        self.vector_db = vector_db
        self.client = vector_db.client
        self.embedding_model = vector_db.embedding_model
        self.collection_name = vector_db.collection_name

    def search(self, query, k=5, **kwargs):
        """執行標準向量搜尋"""
        logger.info("="*80)
        logger.info(f"搜尋算法: StandardRAG")
        logger.info(f"查詢語句: {query}")
        
        query_vector = self.embedding_model.embed_query(query)
        
        try:
            if hasattr(self.client, 'search'):
                search_result = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    limit=k
                )
            else:
                # Fallback for older qdrant-client versions
                search_result = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=k
                ).points
        except Exception as e:
            logger.error(f"Qdrant 搜尋失敗: {e}")
            return []

        results = []
        logger.info(f"共找到 {len(search_result)} 筆結果 (Top {k}):")
        
        for i, res in enumerate(search_result):
            doc = Document(
                page_content=res.payload.get("page_content", ""),
                metadata=res.payload
            )
            # 直接使用原始分數
            similarity_score = res.score
            doc.metadata["score"] = similarity_score
            
            content_preview = doc.page_content.replace('\n', ' ')
            
            logger.info(f"結果 #{i+1}")
            logger.info(f"  內容: {content_preview}")
            logger.info(f"  分數 (Cosine similarity): {res.score:.6f}")
            
            results.append(doc)
            
        return results
