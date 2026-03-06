import threading
import pygame
import edge_tts
import os
import tempfile
import time
import uuid

pygame.mixer.init()
_temp_audio_file = os.path.join(tempfile.gettempdir(), "edge_tts_audio.mp3")

# 全域變數
stop_playback = False
current_thread = None

def speak(text: str):
    global _temp_audio_file, stop_playback, current_thread

    # 重置停止標誌
    stop_playback = False

    # 如果正在播放，先停止
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()
        time.sleep(0.5)

    # 嘗試刪除舊音檔
    try:
        if os.path.exists(_temp_audio_file):
            os.remove(_temp_audio_file)
            time.sleep(0.1)
    except Exception:
        _temp_audio_file = os.path.join(
            tempfile.gettempdir(), f"edge_tts_audio_{uuid.uuid4()}.mp3"
        )

    # 使用 edge-tts 產生語音
    communicate = edge_tts.Communicate(text=text, voice="zh-TW-YunJheNeural")
    
    def generate_and_play():
        try:
            # 檢查是否在生成過程中被停止
            if stop_playback:
                return
                
            # 使用 asyncio.run() 來執行異步的 save 方法
            import asyncio
            asyncio.run(communicate.save(_temp_audio_file))
            time.sleep(0.2)

            # 檢查是否在載入前被停止
            if stop_playback:
                return
                
            # 播放語音
            pygame.mixer.music.load(_temp_audio_file)
            pygame.mixer.music.play()

            # 等待播放完成或被中斷
            while pygame.mixer.music.get_busy() and not stop_playback:
                time.sleep(0.1)
                
            # 如果被停止，確保音樂停止
            if stop_playback:
                pygame.mixer.music.stop()
                
        except Exception as e:
            print(f"語音播放錯誤: {e}")
    
    # 在背景執行緒中執行
    current_thread = threading.Thread(target=generate_and_play)
    current_thread.daemon = True
    current_thread.start()
    return current_thread

def stop_voice_playback():
    """終止語音播放"""
    global stop_playback, current_thread
    stop_playback = True
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()
    
    # 等待執行緒結束
    if current_thread and current_thread.is_alive():
        current_thread.join(timeout=1.0)
