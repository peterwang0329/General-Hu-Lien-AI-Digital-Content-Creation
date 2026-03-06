from faster_whisper import WhisperModel
from groq import Groq
import pyaudio
import wave
import time
import tempfile
import os
import logging
import numpy as np
import msvcrt
from datetime import datetime

class STTProcessor:
    def __init__(self):
        """初始化 STT 處理器"""
        self.model_size = "small"
        self.whisper_model = None
        self.groq_client = None
        
        # 錄音參數
        self.chunk = 1024
        self.sample_format = pyaudio.paInt16
        self.channels = 1
        self.fs = 16000
        
        # 設定日誌記錄器
        self.logger = logging.getLogger('STTProcessor')
        self.logger.setLevel(logging.INFO)
        
        # 創建文件處理器
        # file_handler = logging.FileHandler('Debug/debug.log', encoding='utf-8')
        # file_handler.setLevel(logging.INFO)
        
        # 創建格式器
        # formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        # file_handler.setFormatter(formatter)
        
        # 避免重複添加處理器
        # if not self.logger.handlers:
        #     self.logger.addHandler(file_handler)
        
        # 初始化模型
        self.init_models()
    
    def _log_interaction(self, log_data):
        """記錄詳細的互動日誌"""
        pass
        # current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # is_error = log_data.get('is_error', False)
        
        # with open("Debug/debug.log", "a", encoding="utf-8") as f:
        #     f.write(f"========== {current_time} ==========\n")
        #     f.write(f"語音轉文字處理: {'錯誤' if is_error else '成功'}\n")
        #     if not is_error:
        #         f.write(f"錄音檔案: {log_data.get('audio_file', 'N/A')}\n")
        #         f.write(f"原始轉錄文字: {log_data.get('raw_text', 'N/A')}\n")
        #         f.write(f"校正後文字: {log_data.get('corrected_text', 'N/A')}\n\n")
    
    def init_models(self):
        """初始化 Whisper 和 Groq 模型"""
        try:
            print("正在載入 Faster-Whisper 模型...")
            self.whisper_model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            print("Faster-Whisper 模型載入完成")
            
            #self.groq_client = Groq(api_key=)
            
        except Exception as e:
            print(f"模型初始化錯誤: {e}")
            raise e
    
    def record_audio(self, duration=15, is_recording_callback=None, silence_threshold=500, silence_limit=2.0):
        """錄製音頻 (具備自動語音檢測 VAD 功能)
        
        Args:
            duration: 最大錄音時長（秒），預設 15 秒（作為保險上限）
            is_recording_callback: 檢查是否繼續錄音的回調函數
            silence_threshold: 靜音閾值 (RMS)，低於此值視為靜音
            silence_limit: 持續靜音多久後停止錄音 (秒)
            
        Returns:
            tuple: (錄音檔案路徑, 是否被用戶取消)
        """
        try:
            p = pyaudio.PyAudio()
            frames = []
            was_cancelled = False
            
            stream = p.open(format=self.sample_format, 
                          channels=self.channels, 
                          rate=self.fs, 
                          frames_per_buffer=self.chunk, 
                          input=True)
            
            print(">> 等待語音輸入中... (請說話) [按 'z' 暫停錄音]")
            
            # VAD 狀態變數
            has_started_speaking = False
            silence_start_time = None
            start_time = time.time()
            total_pause_time = 0 # 記錄總暫停時間，用於修正 duration 判斷
            
            # 使用 Ring Buffer 儲存說話前的音訊 (0.5秒)
            pre_speech_biffer_size = int(0.5 * self.fs / self.chunk)
            pre_speech_buffer = []

            while (time.time() - start_time - total_pause_time) < duration:
                # 檢查鍵盤輸入 (暫停功能)
                if msvcrt.kbhit():
                    try:
                        key = msvcrt.getch().decode('utf-8').lower()
                        if key == 'z':
                            print("\n>> 錄音已暫停。按 'z' 繼續...")
                            pause_start = time.time()
                            # 暫停迴圈
                            while True:
                                if msvcrt.kbhit():
                                    try:
                                        resume_key = msvcrt.getch().decode('utf-8').lower()
                                        if resume_key == 'z':
                                            print(">> 錄音繼續...")
                                            # 清空串流緩衝區 (避免暫停期間累積的舊資料)
                                            try:
                                                stream.stop_stream()
                                                stream.close()
                                                stream = p.open(format=self.sample_format, 
                                                              channels=self.channels, 
                                                              rate=self.fs, 
                                                              frames_per_buffer=self.chunk, 
                                                              input=True)
                                            except:
                                                pass
                                            break
                                    except:
                                        pass
                                time.sleep(0.1)
                            total_pause_time += (time.time() - pause_start)
                    except:
                        pass

                # 檢查是否被外部中斷
                if is_recording_callback and not is_recording_callback():
                    was_cancelled = True
                    break
                
                try:
                    data = stream.read(self.chunk, exception_on_overflow=False)
                except IOError:
                    continue

                # 計算音量 (RMS)
                audio_data = np.frombuffer(data, dtype=np.int16)
                rms = np.sqrt(np.mean(audio_data.astype(np.float64)**2)) if len(audio_data) > 0 else 0
                
                if not has_started_speaking:
                    # 尚未開始說話：檢查是否超過閾值
                    pre_speech_buffer.append(data)
                    if len(pre_speech_buffer) > pre_speech_biffer_size:
                        pre_speech_buffer.pop(0)
                        
                    if rms > silence_threshold:
                        print(">> 偵測到語音，開始錄製...")
                        has_started_speaking = True
                        frames.extend(pre_speech_buffer) # 加入緩衝區的聲音
                        # frames.append(data) # 這行不需要重複，因為下面會持續錄製
                        silence_start_time = None # 重置靜音計時
                    else:
                        # 顯示等待指示 (可選)
                        pass
                else:
                    # 已開始說話：持續錄製並檢查靜音
                    frames.append(data)
                    
                    if rms < silence_threshold:
                        if silence_start_time is None:
                            silence_start_time = time.time()
                        elif (time.time() - silence_start_time) > silence_limit:
                            print(">> 偵測到對話結束。")
                            break
                    else:
                        silence_start_time = None # 重置靜音計時，因為還有聲音

                # 稍微 sleep 防止 CPU 占用過高 (但在實時音頻處理通常不需要，read 會阻塞)
                # time.sleep(0.001) 
            
            stream.stop_stream()
            stream.close()
            p.terminate()
            
            # 檢查是否有錄音內容
            if not has_started_speaking:
                print(">> 未偵測到語音輸入 (超時)。")
                return None, was_cancelled

            # 檢查錄音長度（至少錄音0.5秒有效語音）
            if len(frames) < int(0.5 * self.fs / self.chunk):
                print(">> 錄音時間過短，忽略。")
                return None, was_cancelled
            
            # 保存錄音檔案
            filename = tempfile.mktemp(suffix=".wav")
            wf = wave.open(filename, 'wb')
            wf.setnchannels(self.channels)
            wf.setsampwidth(p.get_sample_size(self.sample_format))
            wf.setframerate(self.fs)
            wf.writeframes(b''.join(frames))
            wf.close()
            
            return filename, was_cancelled
            
        except Exception as e:
            print(f"錄音錯誤: {e}")
            # 確保釋放資源
            try:
                if 'stream' in locals():
                    stream.stop_stream()
                    stream.close()
                if 'p' in locals():
                    p.terminate()
            except:
                pass
            raise e
    
    def transcribe_audio(self, audio_file):
        """語音轉文字
        
        Args:
            audio_file: 音頻檔案路徑
            
        Returns:
            str: 轉錄的文字
        """
        try:
            segments, info = self.whisper_model.transcribe(
                audio_file, 
                beam_size=3, 
                chunk_length=40,
                vad_parameters=dict(
                    use_vad=True, 
                    threshold=0.5, 
                    min_silence_duration_ms=500, 
                    min_speech_duration_ms=200, 
                    speech_pad_ms=800,
                    window_size=30
                ), 
                no_speech_threshold=0.4, 
                condition_on_previous_text=False,
                initial_prompt="內容是遊客對胡璉將軍說的話，請使用繁體中文"
            )
            
            print("Detected language '%s' with probability %f" % (info.language, info.language_probability))
            
            # 記錄語言檢測結果
            # self.logger.info(f"語言檢測結果: {info.language}, 信心度: {info.language_probability:.4f}")
            
            all_text = ""
            segment_details = []
            for segment in segments:
                all_text += segment.text + "\n"
                segment_details.append(f"[{segment.start:.2f}s → {segment.end:.2f}s] {segment.text}")
            
            # 記錄原始轉錄結果
            # self.logger.info("=== Whisper 原始轉錄結果 ===")
            # for detail in segment_details:
            #     self.logger.info(detail)
            # self.logger.info(f"完整原始轉錄文字: {all_text.strip()}")
            
            return all_text.strip()
            
        except Exception as e:
            # self.logger.error(f"語音轉錄錯誤: {e}")
            print(f"語音轉錄錯誤: {e}")
            raise e
    
    def correct_text(self, text):
        """使用 Groq 校正文字
        
        Args:
            text: 原始文字
            
        Returns:
            str: 校正後的文字
        """
        try:
            # 記錄開始校正
            # self.logger.info("=== 開始 Groq 文字校正 ===")
            # self.logger.info(f"校正前文字: {text}")
            prompt = f"""你是文本校正助手，請幫我校正原文中的文字，需做到：
            1. 改正錯別字
            2.文本內容是遊客對胡璉將軍說的話
            3.改成繁體中文
            4.忽免將軍改為胡璉將軍 // 戰士改為戰事
            5.不需顯示校正內容
            6.句尾標點符號請使用。、!或?
            7.按照句字原話，"絕對"不去修改

            原文：
            {text}
            """
            
            response = self.groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": "你是文本校正助手。"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=800,
                temperature=0.1
            )
            
            corrected_text = response.choices[0].message.content.strip()
            
            # 記錄校正結果
            # self.logger.info(f"校正後文字: {corrected_text}")
            # self.logger.info("=== Groq 文字校正完成 ===")
            
            return corrected_text
            
        except Exception as e:
            # self.logger.error(f"文字校正錯誤: {e}")
            # self.logger.info(f"校正失敗，返回原文: {text}")
            print(f"文字校正錯誤: {e}")
            return text  # 如果校正失敗，返回原文
    
    def process_voice_to_text(self, duration=10, is_recording_callback=None):
        """完整的語音轉文字處理流程
        
        Args:
            duration: 錄音時長（秒）
            is_recording_callback: 檢查是否繼續錄音的回調函數
            
        Returns:
            tuple: (處理後的文字, 是否被用戶取消)
            如果失敗返回 (None, False)
        """
        audio_file = None
        raw_text = None
        corrected_text = None
        was_cancelled = False
        
        try:
            # 記錄處理開始
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.logger.info(f"======== 語音轉文字處理開始 ({current_time}) ========")
            self.logger.info(f"錄音時長設定: {duration} 秒")
            
            # 1. 錄音
            self.logger.info("開始錄音...")
            audio_file, was_cancelled = self.record_audio(duration, is_recording_callback)
            
            if audio_file is None:  # 錄音失敗或內容太短
                if was_cancelled:
                    self.logger.info("錄音被用戶取消，且錄音時間太短，無法處理")
                else:
                    self.logger.info("錄音失敗或錄音時間太短")
                return None, was_cancelled
            
            if was_cancelled:
                self.logger.info(f"錄音被用戶取消，但已錄製 {audio_file}，將處理已錄製的內容")
            else:
                self.logger.info(f"錄音完成，檔案: {audio_file}")
            
            # 2. 語音轉文字
            self.logger.info("開始語音轉文字...")
            raw_text = self.transcribe_audio(audio_file)
            if not raw_text.strip():
                self.logger.warning("語音轉文字結果為空")
                return None, was_cancelled
            
            # 3. 文字校正
            self.logger.info("開始文字校正...")
            corrected_text = self.correct_text(raw_text)
            
            # 記錄最終結果
            self.logger.info(f"最終處理結果: {corrected_text}")
            if was_cancelled:
                self.logger.info("======== 語音轉文字處理完成 (用戶中斷但成功處理) ========\n")
            else:
                self.logger.info("======== 語音轉文字處理完成 ========\n")
            
            return corrected_text, was_cancelled
            
        except Exception as e:
            self.logger.error(f"語音處理錯誤: {e}")
            self.logger.info("======== 語音轉文字處理失敗 ========\n")
            print(f"語音處理錯誤: {e}")
            return None, was_cancelled
        finally:
            # 清理臨時檔案
            if audio_file and os.path.exists(audio_file):
                try:
                    os.remove(audio_file)
                    self.logger.info(f"已清理臨時檔案: {audio_file}")
                except Exception as e:
                    self.logger.warning(f"清理臨時檔案失敗: {e}")
            
            # 記錄互動日誌（只有在有有效數據時才記錄）
            if raw_text is not None or corrected_text is not None:
                self._log_interaction({
                    "audio_file": audio_file,
                    "raw_text": raw_text,
                    "corrected_text": corrected_text
                })

# 如果直接執行此檔案，則運行原有的功能
if __name__ == "__main__":
    import keyboard
    
    # 原有的鍵盤控制錄音功能
    chunk = 1024
    sample_format = pyaudio.paInt16
    channels = 1
    fs = 16000
    filename = "oxxostudio.wav"
    p = pyaudio.PyAudio()
    frames = []
     
    print("按 Z 開始錄音 , 按 X 結束")
    keyboard.wait('z')
    print("開始錄音")

    stream = p.open(format=sample_format, channels=channels, rate=fs, frames_per_buffer=chunk, input=True)

    while True:
        data = stream.read(chunk)
        frames.append(data)
        if keyboard.is_pressed('x'):   
            break

    stream.stop_stream()
    stream.close()
    p.terminate()

    print('錄音結束')

    wf = wave.open(filename, 'wb')
    wf.setnchannels(channels)
    wf.setsampwidth(p.get_sample_size(sample_format))
    wf.setframerate(fs)
    wf.writeframes(b''.join(frames))
    wf.close()

    model = WhisperModel("small", device="cpu", compute_type="int8")

    segments, info = model.transcribe("oxxostudio.wav", beam_size=3, chunk_length=40, vad_parameters = dict(use_vad=True, threshold=0.5, min_silence_duration_ms=500, min_speech_duration_ms =200, speech_pad_ms=800,window_size =30 ), no_speech_threshold =0.4, condition_on_previous_text=False, initial_prompt="內容是遊客對胡璉將軍說的話，請使用繁體中文，對日抗戰，胡璉將軍，有功不居，徐蚌，金門高粱酒，僑匯，怒潮學校，造林，<出使越南記>是一本書，範例:請問胡璉將軍在對日抗戰時有什麼重要貢獻嗎？您是什麼時候首次來金門的古寧頭戰役時，您扮演什麼角色？古寧頭戰役為什麼會勝利？")

    print("Detected language '%s' with probability %f" % (info.language, info.language_probability))
    all_text = ""
    with open("transcript.txt", "w", encoding="utf-8") as f:
        for segment in segments:
            line = f"[{segment.start:.2f}s → {segment.end:.2f}s] {segment.text}\n"
            all_text += segment.text + "\n"
            f.write(line)

    #client = Groq(api_key=)
    prompt = f"""你是文本校正助手，請幫我校正原文中的文字，需做到：
            1. 改正錯別字
            2.文本內容是遊客對胡璉將軍說的話
            3.改成繁體中文
            4.忽免將軍改為胡璉將軍 // 戰士改為戰事
            5.不需顯示校正內容
            6.句尾標點符號請使用。、!或?
            7.按照句字原話，"絕對"不去修改

            原文：
            {all_text}
            """

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "你是文本校正助手。"},
                {"role": "user", "content": prompt}
            ],
            max_tokens=800,
            temperature=0.1
        )
        corrected_text = response.choices[0].message.content.strip()
    except Exception as e:
        corrected_text = f"[Groq 校正失敗] {e}"

    print("\n=== 校正後文字 ===")
    print(corrected_text)