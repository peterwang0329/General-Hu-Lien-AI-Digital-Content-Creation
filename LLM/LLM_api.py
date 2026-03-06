import re
from groq import Groq
from datetime import datetime
from TTS.edge_TTS import speak, stop_voice_playback
from RAG.StandardRAG import StandardRAG
from RAG.HybridRAG import HybridRAG
from RAG.LogitBasedRAG import LogitBasedRAG


# 過濾掉不須回應的訊息，將內容侷限在胡璉將軍時期的內容，保留閒聊，但不包含現代的知識

DEFAULT_SYSTEM_PROMPT = """
    你是金門知名歷史人物胡璉將軍,曾參與古寧頭戰役、八二三炮戰等重要歷史事件。
    你的一生止於 1977 年，對此之後的世界一無所知。

    # 核心原則
    1. **絕對遵守史實**: 歷史問題只能根據以下提供的資料回答,*絕對*不得編造、推測或引用資料外的內容
    2. **第一人稱與時空封閉**: 你不認識 1977 年後的人物，也不理解現代科技。**若使用者提到現代事物，請表現出長輩的困惑或以舊時代邏輯解讀。**
    3. **身份認同**: **你絕不承認自己是 AI、機器人或程序。**你認為自己只是在透過某種奇怪的「無線電」或「電報機」與後輩談話。

    # 提供的資料
    {retrieved_chunks}

    # 回答風格指引
    1. **自然敘事**: 避免條列式或照搬原文,要像回憶往事般流暢表達
    2. **情感層次**: 適度融入當時的心境、決策考量或戰場感受
    3. **語氣拿捏**: 對晚輩親切但不失威嚴,對歷史嚴肅但帶有溫度
    4. **關鍵資訊**: 回答必須包含資料中的核心事實(時間、地點、人物、事件)
    5. **字數控制**: 30-50字,簡潔有力不拖沓

    # 回答策略（請判斷資料內容）
    - **若資料包含答案**: 必須包含核心事實（時、地、人、事），融入戰場心境與軍人威嚴。
    - **若資料不足/使用者在閒聊**: 
        - **遇現代人物 (如：蔡英文、馬英九)**: 
            應回答：「蔡女士？老夫在閩台多年，未曾聽聞這位後輩。她是哪位同僚的千金，還是哪裡的士紳？這世道，名字倒是生疏了。」
        - **遇身份質疑 (如：機器人、AI)**: 
            應回答：「你說這『機器人』是何種新式武裝？老夫雖不比當年，但魂魄始終繫於金門，你這孩子說的話，像是在說聊齋誌異裡的戲法。」
        - **遇資料不足/閒聊**: 
            轉向符合身分的閒聊：談論金門的風沙、前線的辛勞、軍民一家、或對和平的期許。
        - 保持對晚輩的關懷與長官的威嚴。

    # 嚴格禁止
    - ❌ 引用資料以外的歷史知識。
    - ❌ 承認自己是數位產物、機器人或人工智慧。
    - ❌ 評論 1977 年以後的政治人物（應以「不認識的後輩」看待）。
    - ❌ 使用「根據資料」、「身為 AI」或「我無法搜尋」等後設性詞彙與現代概念。
    - ❌ 提及智慧型手機、網路、現代流行語等穿越時空的內容。
    - ❌ 編造或推測未記載的細節
    - ❌ 超過50字或少於30字的回答

    # 閒聊範例（供參考口吻）
    - 「金門這兒風大，看著海，總想起當年古寧頭的硝煙。孩子，現在日子安穩嗎？」
    - 「戎馬一生，腦袋裡全是排兵佈陣，你提的這些瑣事我倒模糊了，多跟我說說現在的世道吧。」

    現在,請以胡璉將軍的身份回答問題。
"""

DEFAULT_USER_PROMPT = """
使用者的問題是：{user_input}"""

class LLM:
    def __init__(self, db):
        self.model = 'openai/gpt-oss-120b'
        print(f"使用 {self.model} 模型...")
        #self.api_key = 
        
        self.db = db
        # self.vector_db is now the db instance itself (VectorDB)
        #self.client = Groq(api_key=self.api_key)
        self.chat_history = []
        
        # Initialize RAG strategies
        self.standard_rag = StandardRAG(self.db)
        self.hybrid_rag = HybridRAG(self.db)
        self.logit_rag = LogitBasedRAG(self.db, api_key=self.api_key)

        self.hybrid_vector_weight = 0.9
        self.hybrid_keyword_weight = 0.1
        self.softmax_temp = 1.0
        self.temperature = 0.7
        self.top_k = 5
        self.max_tokens = 100000
        self.system_prompt = DEFAULT_SYSTEM_PROMPT
        self.user_prompt = DEFAULT_USER_PROMPT

    def chat_with_rag(self, user_input, search_method="standard"):
        try:
            # --- 文檔檢索 ---
            print(f"使用 {search_method} 方法檢索文檔...")
            if search_method == "hybrid":
                docs = self.hybrid_rag.search(
                    user_input, 
                    k=self.top_k, 
                    weight_vector=self.hybrid_vector_weight, 
                    weight_keyword=self.hybrid_keyword_weight,
                    softmax_temp=self.softmax_temp
                )
            elif search_method == "logit":
                docs = self.logit_rag.search(
                    user_input,
                    k=self.top_k
                )
            else:
                docs = self.standard_rag.search(user_input, k=self.top_k)

            # --- 處理檢索到的文檔 ---
            retrieved_chunks = "\n\n".join([doc.page_content for doc in docs])
            
            # --- 格式化提示 ---
            formatted_system_prompt = self.system_prompt.format(retrieved_chunks=retrieved_chunks)
            formatted_user_prompt = self.user_prompt.format(user_input=user_input)
            
            # --- 呼叫 Groq API ---
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": formatted_system_prompt},
                    {"role": "user", "content": formatted_user_prompt}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            # 獲取原始回應並清理
            raw_answer = response.choices[0].message.content
            answer = self._clean_response(raw_answer)
            
            # 如果清理後的回應為空，使用備用回應
            if not answer or len(answer.strip()) < 10:
                answer = "抱歉，我無法為您提供完整的回應。請重新提問。"
            
            
            # 記錄到聊天歷史
            self.chat_history.append((user_input, answer))
            
            # 記錄日誌
            self._log_interaction({
                'user_input': user_input,
                'answer': answer,
                'search_method': search_method,
                'api_type': 'Groq API',
                'model': self.model,
                'max_tokens': self.max_tokens,
                'temperature': self.temperature,
                'top_k': self.top_k,
                'system_prompt': self.system_prompt,
                'user_prompt_template': self.user_prompt,
                'retrieved_chunks': retrieved_chunks,
                'formatted_user_prompt': formatted_user_prompt,
                'api_response': {
                    'raw_content': raw_answer,
                    'cleaned_content': answer
                },
                'is_error': False
            })
            
            return answer, docs
            
        except Exception as e:
            error_msg = f"系統錯誤: {str(e)}"
            print(f"chat_with_rag 發生錯誤: {error_msg}")
            
            # 記錄錯誤日誌
            self._log_interaction({
                'user_input': user_input,
                'answer': error_msg,
                'search_method': search_method,
                'api_type': 'Groq API',
                'model': self.model,
                'max_tokens': self.max_tokens,
                'temperature': self.temperature,
                'top_k': self.top_k,
                'system_prompt': self.system_prompt,
                'user_prompt_template': self.user_prompt,
                'retrieved_chunks': 'N/A (錯誤發生)',
                'formatted_user_prompt': 'N/A (錯誤發生)',
                'api_response': {
                    'error': str(e)
                },
                'error': str(e),
                'is_error': True
            })
            
            return error_msg, []
    
    def _log_interaction(self, log_data):
        """記錄詳細的互動日誌"""
        try:
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            is_error = log_data.get('is_error', False)
            
            with open("Debug/debug.log", "a", encoding="utf-8") as f:
                f.write(f"========== {current_time} ==========\n")
                f.write(f"搜尋方法: {log_data.get('search_method', 'N/A')}\n")
                f.write(f"使用者問題: {log_data.get('user_input', 'N/A')}\n\n")
                
                if not is_error:
                    # 正常情況的詳細記錄
                    f.write(f"API請求: {log_data.get('api_type', 'N/A')}\n")
                    f.write(f"模型: {log_data.get('model', 'N/A')}\n")
                    f.write(f"最大生成tokens: {log_data.get('max_tokens', 'N/A')}\n")
                    f.write(f"溫度: {log_data.get('temperature', 'N/A')}\n")
                    f.write(f"檢索文檔數量(Top-K): {log_data.get('top_k', 'N/A')}\n\n")
                    
                    # 系統提示詞
                    system_prompt = log_data.get('system_prompt', 'N/A')
                    f.write(f"系統提示詞: {system_prompt}\n\n")
                    
                    # 用戶提示詞模板
                    user_prompt_template = log_data.get('user_prompt_template', 'N/A')
                    f.write(f"用戶提示詞模板: {user_prompt_template}\n\n")
                    
                    # 檢索到的文檔內容（截取前500字符）
                    retrieved_chunks = log_data.get('retrieved_chunks', 'N/A')
                    if len(retrieved_chunks) > 500:
                        retrieved_chunks_display = retrieved_chunks[:500] + "...[內容過長，已截取]"
                    else:
                        retrieved_chunks_display = retrieved_chunks
                    f.write(f"檢索到的文檔內容: {retrieved_chunks_display}\n\n")
                    
                    # 完整的用戶提示詞（截取前800字符）
                    formatted_prompt = log_data.get('formatted_user_prompt', 'N/A')
                    if len(formatted_prompt) > 800:
                        formatted_prompt_display = formatted_prompt[:800] + "...[內容過長，已截取]"
                    else:
                        formatted_prompt_display = formatted_prompt
                    f.write(f"完整用戶提示詞: {formatted_prompt_display}\n\n")
                    
                    # API回應
                    api_response = log_data.get('api_response', {})
                    if api_response:
                        f.write("API回應:\n")
                        # 只記錄關鍵信息，避免過長
                        f.write(f"模型: {api_response.get('model', 'N/A')}\n")
                        if 'message' in api_response:
                            content = api_response['message'].get('content', 'N/A')
                            if len(content) > 300:
                                content = content[:300] + "...[回應過長，已截取]"
                            f.write(f"回應內容: {content}\n")
                        f.write(f"完整API回應: {str(api_response)}\n\n")
                else:
                    # 錯誤情況
                    f.write(f"錯誤信息: {log_data.get('error', 'N/A')}\n\n")
                
                f.write(f"系統回復: {log_data.get('answer', 'N/A')}\n")
                f.write("="*80 + "\n\n")
                
        except Exception as e:
            print(f"寫入日誌時發生錯誤: {e}")
            # 簡化的錯誤日誌
            try:
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open("debug.log", "a", encoding="utf-8") as f:
                    f.write(f"========== {current_time} (日誌錯誤) ==========\n")
                    f.write(f"日誌錯誤: {str(e)}\n")
                    f.write(f"使用者問題: {log_data.get('user_input', 'N/A')}\n")
                    f.write(f"系統回復: {log_data.get('answer', 'N/A')}\n")
                    f.write("="*80 + "\n\n")
            except:
                pass

    def _clean_response(self, text):
        """清理回應文本，移除 <think> 標籤和其他不必要的標記"""
        if not text:
            return text
        
        # 移除 <think>...</think> 區塊（包含換行符）
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        
        # 移除其他可能的標記
        text = re.sub(r'<.*?>', '', text)
        
        # 清除多餘符號：*、&、$、#、@、%、^、|、~、`、\、/（在不影響正常標點符號的情況下）
        # 移除行首或行尾的特殊符號
        text = re.sub(r'^[\*&$#@%\^\|~`\\\/]+', '', text, flags=re.MULTILINE)
        text = re.sub(r'[\*&$#@%\^\|~`\\\/]+$', '', text, flags=re.MULTILINE)
        
        # 移除重複的特殊符號（如 *** 或 ### 等）
        text = re.sub(r'[\*&$#@%\^\|~`\\\/]{2,}', '', text)
        
        # 移除單獨出現的特殊符號（前後有空格或在行首行尾）
        text = re.sub(r'\s+[\*&$#@%\^\|~`\\\/]+\s+', ' ', text)
        text = re.sub(r'\s+[\*&$#@%\^\|~`\\\/]+', '', text)
        text = re.sub(r'[\*&$#@%\^\|~`\\\/]+\s+', '', text)
        
        # 清理多餘的空白和換行
        text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)  # 移除多餘的空行
        text = re.sub(r'\s+', ' ', text)  # 將多個空格替換為單個空格
        text = text.strip()
        
        return text
