import os
import time
import logging
import threading
import sys
import pygame
import msvcrt 

# Components
from VectorDatabase.VectorDatabase_qdrant import VectorDB
from LLM.LLM_ollama import LLM
from STT.fasterwhisper import STTProcessor
from TTS.edge_TTS import speak, stop_voice_playback

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('Debug/main_process.log', encoding='utf-8')
    ]
)
logger = logging.getLogger('MainProcess')

rag_logger = logging.getLogger('rag_debugger')
rag_logger.propagate = False

# 降低其他第三方套件的日誌級別，避免刷屏
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("fsspec").setLevel(logging.WARNING)

def flush_input():
    """清除輸入緩衝區，避免誤觸"""
    while msvcrt.kbhit():
        msvcrt.getch()

def main():
    try:
        print("\n" + "="*50)
        print("正在啟動胡璉將軍對話系統...")
        print("="*50 + "\n")

        # 1. 優先載入資料庫與 LLM
        logger.info("正在初始化向量資料庫...")
        print("1/3 正在載入向量資料庫 (VectorDB)...")
        db = VectorDB()
        
        logger.info("正在初始化 LLM...")
        print("2/3 正在載入語言模型 (LLM)...")
        # Initialize LLM with the database
        llm_model = LLM(db)

        # 2. 載入 STT (可能較慢)
        logger.info("正在初始化 STT...")
        print("3/3 正在載入語音辨識模型 (STT)...")
        stt = STTProcessor()

        print("\n系統初始化完成！")
        print("說明: 系統將自動錄音、轉錄、回答並朗讀。請在提示後說話。")
        print("操作指令:")
        print(" - 說出「結束」或「再見」離開")
        print(" - 播放時按 'x': 停止播放並刪除暫存檔")
        print(" - 播放時按 'z': 重播目前語音")
        print(" - 按 Ctrl+C 可隨時強制結束\n")

        # Main Loop
        while True:
            try:
                # --- STT Stage ---
                flush_input() # 開始錄音前清空輸入
                print("\n" + "-"*30)
                print(">> 正在聆聽... (請說話)")
                
                # 錄音
                audio_file, cancelled = stt.record_audio(duration=8)
                
                if cancelled or not audio_file:
                    print("(未檢測到有效輸入，重新聆聽)")
                    continue

                print(">> 正在轉錄語音...")
                raw_text = stt.transcribe_audio(audio_file)
                
                if not raw_text or len(raw_text.strip()) == 0:
                    print("(未能識別到文字)")
                    try:
                        os.remove(audio_file)
                    except:
                        pass
                    continue
                
                print(f"   原始識別: {raw_text}")
                
                 # 校正文字 (Optional)
                print(">> 正在校正文字...")
                try:
                    user_input = stt.correct_text(raw_text)
                    user_input = user_input.replace('\n', ' ').strip()
                    print(f"   校正後: {user_input}")
                except Exception as e:
                    logger.warning(f"文字校正失敗，使用原始文字: {e}")
                    user_input = raw_text

                # 關鍵字中斷檢查
                if any(word in user_input for word in ["結束", "再見", "退出", "離開"]):
                    print(">> 收到結束指令。")
                    goodbye_text = "後會有期，這得先走了。"
                    print(f"Hu Lian: {goodbye_text}")
                    speak(goodbye_text)
                    time.sleep(3)
                    break

                # --- LLM Stage ---
                print(">> 正在思考回應...")
                response, docs = llm_model.chat_with_rag(user_input, search_method="hybrid") # logit
                print(f"Hu Lian: {response}")

                # --- TTS Stage (含控制邏輯) ---
                print(">> 正在講述... (按 'x' 停止, 'z' 重播)")
                
                should_replay = True
                while should_replay:
                    should_replay = False # 預設不重播，除非按下 z
                    
                    # 取得播放執行緒
                    tts_thread = speak(response)
                    
                    # 等待並監控播放狀態
                    while tts_thread.is_alive():
                        if msvcrt.kbhit():
                            try:
                                key = msvcrt.getch().decode('utf-8').lower()
                                if key == 'x':
                                    stop_voice_playback()
                                    time.sleep(0.2) # 等待 pygame 真正停止
                                    print("\n(使用者中斷播放)")
                                    # 等待線程結束
                                    tts_thread.join(timeout=1.0)
                                    break # 退出播放監控
                                elif key == 'z':
                                    stop_voice_playback()
                                    time.sleep(0.2)
                                    print("\n(正在重播...)")
                                    # 等待線程結束
                                    tts_thread.join(timeout=1.0)
                                    should_replay = True # 設定重播旗標
                                    time.sleep(0.5) 
                                    break # 退出播放監控，重新進入 speak
                            except UnicodeDecodeError:
                                pass # 忽略非字元按鍵
                        
                        # 稍微暫停釋放 CPU
                        time.sleep(0.1)

                    # 確保播放完全停止後再離開 (若非中斷情況)
                    if tts_thread.is_alive():
                         tts_thread.join()

                # --- Cleanup Stage ---
                # 刪除錄音原始檔
                try:
                    if os.path.exists(audio_file):
                        os.remove(audio_file)
                except Exception as e:
                    logger.warning(f"無法刪除暫存檔 {audio_file}: {e}")

                # 小暫停，避免立即開始錄音
                time.sleep(0.5)

            except KeyboardInterrupt:
                print("\n程式已手動停止")
                break
            except Exception as e:
                logger.error(f"對話循環錯誤: {e}")
                print(f"發生錯誤: {e}")
                stop_voice_playback() # 確保發生錯誤時停止語音
                time.sleep(2)

    except KeyboardInterrupt:
        print("\n系統關閉。")
    except Exception as e:
        logger.critical(f"Main Process Crash: {e}", exc_info=True)
        print(f"嚴重錯誤: {e}")
        input("按 Enter 鍵退出...")

if __name__ == "__main__":
    main()
