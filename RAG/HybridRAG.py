import numpy as np
import logging
import os
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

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

class HybridRAG:
    def __init__(self, vector_db):
        self.vector_db = vector_db
        self.client = vector_db.client
        self.embedding_model = vector_db.embedding_model
        self.collection_name = vector_db.collection_name

    def rerank_with_softmax(self, query, docs, k=5, temperature=0.5):
        """使用 softmax 重排序搜尋結果"""
        logger.info("="*80)
        logger.info(f"執行 Softmax 重排序")
        logger.info(f"輸入候選文檔數: {len(docs)}")
        
        if not docs:
            return []
        
        # 提取分數
        scores = [doc.metadata.get("hybrid_score", doc.metadata.get("score", 0)) for doc in docs]
        
        # 應用 softmax
        try:
            exp_scores = np.exp(np.array(scores) / temperature)
            softmax_scores = exp_scores / np.sum(exp_scores)
        except Exception as e:
            logger.error(f"Softmax 計算錯誤: {e}")
            softmax_scores = [1.0/len(scores)] * len(scores)
        
        # 將新分數添加到文檔的元數據中
        for i, doc in enumerate(docs):
            doc.metadata["softmax_score"] = float(softmax_scores[i])
        
        # 根據 softmax 分數重新排序
        reranked_docs = sorted(docs, key=lambda x: x.metadata.get("softmax_score", 0), reverse=True)
        final_results = reranked_docs[:k]

        logger.info(f"Softmax 重排序最終結果 (Top {len(final_results)}):")
        for i, doc in enumerate(final_results):
            logger.info(f"結果 #{i+1}")
            logger.info(f"  內容: {doc.page_content.replace('\n', ' ')}")
            logger.info(f"  原始混合分數 (Hybrid Score): {doc.metadata.get('hybrid_score', 0):.6f}")
            logger.info(f"  Softmax 歸一化分數: {doc.metadata.get('softmax_score', 0):.6f}")

        return final_results

    def search(self, query, k=5, weight_vector=0.8, weight_keyword=0.2, softmax_temp=0.5, **kwargs):
        """執行混和搜尋 (向量 + BM25 + Softmax Rerank)"""
        logger.info("="*80)
        logger.info(f"搜尋算法: HybridRAG (混合搜尋)")
        logger.info(f"參數檢查: weight_vector={weight_vector}, weight_keyword={weight_keyword}")
        logger.info(f"查詢語句: {query}")
        
        # 1. 向量搜尋 (Qdrant)
        logger.info("步驟 1: 執行向量搜尋 (Vector Search)...")
        query_vector = self.embedding_model.embed_query(query)
        
        vector_results = []
        try:
            if hasattr(self.client, 'search'):
                search_result = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    limit=k*10
                )
            else:
                search_result = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=k*10
                ).points
            
            for i, res in enumerate(search_result):
                doc = Document(
                    page_content=res.payload.get("page_content", ""),
                    metadata=res.payload
                )
                similarity_score = (res.score + 1) / 2
                doc.metadata["score"] = similarity_score
                vector_results.append(doc)
                if i < 10:
                    content_preview = doc.page_content[:50].replace('\n', ' ')
                    logger.info(f"  向量候選 - 分數: {similarity_score:.4f}, 內容: {content_preview}...")

        except Exception as e:
            logger.error(f"Qdrant 搜尋失敗: {e}")
            return []

        # 2. 關鍵詞搜尋 (BM25)
        logger.info("步驟 2: 執行關鍵詞搜尋 (BM25)...")
        keyword_docs = []
        
        try:
            # 獲取所有文檔 (Scroll)
            all_points_response = self.client.scroll(
                collection_name=self.collection_name,
                limit=10000, 
                with_payload=True,
                with_vectors=False
            )
            points, _ = all_points_response
            
            all_docs = [
                Document(
                    page_content=pt.payload.get("page_content", ""),
                    metadata=pt.payload
                ) for pt in points
            ]
            
            if all_docs:
                # 定義更適合中文的斷詞函數 (字元級斷詞)
                def chinese_tokenizer(text):
                    return list(text.lower())

                bm25_retriever = BM25Retriever.from_documents(
                    all_docs, 
                    preprocess_func=chinese_tokenizer
                )
                bm25_retriever.k = k*10
                keyword_docs = bm25_retriever.invoke(query)
                logger.info(f"  BM25 搜尋找到 {len(keyword_docs)} 個文檔")
                for i, res in enumerate(keyword_docs):
                    bm25_preview = res.page_content[:50].replace('\n', ' ')
                    logger.info(f"  BM25 結果 #{i+1} 內容: {bm25_preview}...")
                    if i >= 9:
                        break
            else:
                logger.warning("  資料庫為空，跳過 BM25")

        except Exception as e:
            logger.error(f"BM25 搜尋失敗: {e}")
            keyword_docs = []

        # 3. 結合兩種搜尋結果
        logger.info("步驟 3: 計算混合分數 (Hybrid Scoring)...")
        doc_map = {}
        
        # 處理向量結果
        for doc in vector_results:
            doc_id = hash(doc.page_content)
            if doc_id not in doc_map:
                doc_map[doc_id] = {
                    "doc": doc,
                    "vector_score": doc.metadata.get("score", 0),
                    "keyword_score": 0
                }
        
        # 處理關鍵詞結果
        for i, doc in enumerate(keyword_docs):
            doc_id = hash(doc.page_content)
            
            # 使用倒數排名 (Reciprocal Rank) 1/(rank+1)
            # 倒數排名: #1=1.0, #2=0.5, #3=0.33... 下降較快，僅獎勵極高相關性的關鍵字
            rank_score = 1.0 / (i + 1)
            
            if doc_id in doc_map:
                doc_map[doc_id]["keyword_score"] = rank_score
            else:
                doc_map[doc_id] = {
                    "doc": doc,
                    "vector_score": 0,
                    "keyword_score": rank_score
                }

        # 計算混合分數
        for doc_id, info in doc_map.items():
            hybrid_score = (weight_vector * info["vector_score"] + 
                           weight_keyword * info["keyword_score"])
            
            info["doc"].metadata["hybrid_score"] = hybrid_score
            info["doc"].metadata["vector_score"] = info["vector_score"]
            info["doc"].metadata["keyword_score"] = info["keyword_score"]
            
            logger.debug(f"  文檔ID: {doc_id} | 向量分: {info['vector_score']:.4f}, 關鍵詞分: {info['keyword_score']:.4f}, 混合分: {hybrid_score:.4f}")
        
        # 排序
        sorted_results = sorted(
            [info["doc"] for info in doc_map.values()],
            key=lambda x: x.metadata.get("hybrid_score", 0),
            reverse=True
        )
        
        # Softmax 重排序
        if sorted_results:
            candidates = sorted_results[:k]
            final_results = self.rerank_with_softmax(query, candidates, k, temperature=softmax_temp)
            return final_results
        
        return []
