import cv2
import numpy as np
import requests
import json,io
import base64
import pygame
import threading
import time
import random
from collections import deque
from picamera2 import Picamera2


class StreamAudioPlayer:
    def __init__(self, sample_rate=24000):
        self.sample_rate = sample_rate
        self.audio_queue = deque()
        self.is_playing = False
        self.play_thread = None
        pygame.mixer.init(frequency=sample_rate)
    
    def add_audio_chunk(self, audio_data):
        """添加音频数据块到队列"""
        self.audio_queue.append(audio_data)
        if not self.is_playing:
            self.start_playback()
    
    def start_playback(self):
        """开始播放音频"""
        if self.play_thread is None or not self.play_thread.is_alive():
            self.play_thread = threading.Thread(target=self._playback_worker)
            self.play_thread.daemon = True
            self.play_thread.start()
    
    def _playback_worker(self):
        """音频播放工作线程"""
        self.is_playing = True
        try:
            while self.audio_queue or self.is_playing:
                if self.audio_queue:
                    audio_data = self.audio_queue.popleft()
                    
                    # 创建临时内存文件来播放音频
                    audio_buffer = io.BytesIO(audio_data)
                    try:
                        sound = pygame.mixer.Sound(audio_buffer)
                        sound.play()
                        
                        # 等待当前音频块播放完成
                        while pygame.mixer.get_busy():
                            pygame.time.wait(10)
                            
                    except pygame.error as e:
                        print(f"播放音频块时出错: {e}")
                    finally:
                        audio_buffer.close()
                else:
                    # 队列为空，短暂等待
                    pygame.time.wait(50)
        except Exception as e:
            print(f"音频播放线程错误: {e}")
        finally:
            self.is_playing = False
    
    def stop(self):
        """停止播放"""
        self.is_playing = False
        if self.play_thread and self.play_thread.is_alive():
            self.play_thread.join(timeout=1)
        pygame.mixer.quit()


class MotionDetectionSystem:
    def __init__(self):
        # 初始化参数
        self.camera = None
        self.is_running = False
        # 离开检测计数器
        self.leave_counter = 0
        self.leave_threshold_count = 100  # 连续10帧低运动认为人物已离开
        self.audio_player = StreamAudioPlayer(sample_rate=24000)

        self.tag = set()
        try:
            with open('tag.txt', 'r', encoding='utf-8') as f:
                tags = f.read().strip()
                if tags:
                    # 假设文件中标签以逗号分隔
                    self.tag = set(tag.strip() for tag in tags.split(',') if tag.strip())
        except FileNotFoundError:
            print("未找到tag.txt文件，使用空集合")
        except Exception as e:
            print(f"读取tag.txt文件时出错: {e}")

        # 状态管理
        self.state = "WAITING_FOR_PERSON"  # 状态: WAITING_FOR_PERSON, PERSON_ENTERED, PERSON_STILL, PROCESSING, WAITING_FOR_LEAVE
        
        # 运动检测参数
        self.previous_frame = None
        self.motion_threshold = 1000  # 运动检测阈值
        self.still_threshold = 10    # 静止阈值
        self.leave_threshold = 1    # 人物离开阈值
        self.motion_history = deque(maxlen=15)  # 运动历史记录
        self.captured_frame = None
        
        # TODO API配置
        self.doubao_api_key = "xxx"
        self.volcengine_api_key = "xxx"
        self.volcengine_appid = "xxx"
        self.preset_prompt = "请用很简短的话夸夸我的穿搭"

    def initialize_camera(self):
        """初始化摄像头"""
        self.camera = Picamera2()
        self.camera.start()
        print("摄像头初始化成功")
        return True
    
    def detect_motion(self, frame):
        """检测运动并返回运动量"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.previous_frame is None:
            self.previous_frame = gray
            return 0
            
        # 计算帧间差异
        frame_diff = cv2.absdiff(self.previous_frame, gray)
        _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
        
        # 形态学操作去除噪声
        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.dilate(thresh, kernel, iterations=2)
        
        # 计算运动量
        motion_level = cv2.countNonZero(thresh)
        self.previous_frame = gray
        
        return motion_level
    
    def check_person_entered(self):
        """检测是否有人进入画面"""
        if len(self.motion_history) < 5:
            return False
            
        recent_motions = list(self.motion_history)
        # 如果最近有大幅度运动
        return max(recent_motions) > self.motion_threshold
    
    def check_person_still(self):
        """检测人物是否静止"""
        if len(self.motion_history) < 8:
            return False
            
        recent_motions = list(self.motion_history)
        # 如果之前有大幅度运动，但现在运动量很小
        if max(recent_motions[:-5]) > self.motion_threshold and np.mean(recent_motions[-3:]) < self.still_threshold:
            return True
        return False
    
    def check_person_left(self):
        """检测人物是否已离开"""
        if len(self.motion_history) < 3:
            return False
            
        recent_motions = list(self.motion_history)[-3:]
        # 如果连续多帧运动量都很低
        if all(motion < self.leave_threshold for motion in recent_motions):
            self.leave_counter += 1
        else:
            self.leave_counter = 0
            
        return self.leave_counter >= self.leave_threshold_count
    
    def frame_to_base64(self, frame):
        """将帧转换为base64编码"""
        _, buffer = cv2.imencode('.jpg', frame)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        return image_base64
    
    def random_prompt(self):
        """生成随机提示语"""
        prompts = [
            "用简短的话夸夸我的穿搭",
            "用简洁幽默的方式评论我的服装",
            "用简洁诗意的语言描述我的装扮",
            "用一句话赞美我的时尚感",
            "用简单风趣的语气评价我的衣着",
        ]
        return "现在是{}，在南京玄武区。请根据现在的时间、节气、温度和我的表情，夸赞要求是{}，如果是节气或节日要有特别祝福，然后根据天气和这些偏好“{}”给我推荐穿搭，最后总结我的穿搭偏好为几个词语。输出为json，夸赞和推荐穿搭连贯成句并存入say字段，总结的穿搭偏好以列表形式存入tag字段".format(time.strftime("%Y年%m月%d日%H:%M:%S"),random.choice(prompts),",".join(list(self.tag)))

    def call_doubao_api(self, image_base64):
        """调用豆包大模型API"""
        self.preset_prompt = self.random_prompt()
        url = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.doubao_api_key}"
        }
        
        payload = {
            "model": "doubao-seed-1-6-flash-250828",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": self.preset_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            "stream": False
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            
            if 'choices' in result and len(result['choices']) > 0:
                content = result['choices'][0]['message']['content']
                
                # 解析返回的JSON字符串内容
                try:
                    content_json = json.loads(content)
                    # 将新的标签添加到self.tag集合中
                    if 'tag' in content_json and isinstance(content_json['tag'], list):
                        for tag in content_json['tag']:
                            self.tag.add(tag)
                        # 更新tag.txt文件
                        try:
                            with open('tag.txt', 'w', encoding='utf-8') as f:
                                f.write(','.join(self.tag))
                        except Exception as e:
                            print(f"保存标签到文件时出错: {e}")
                                        
                    return content_json['say'] if 'say' in content_json else "未获取到评价内容"
                except json.JSONDecodeError:
                    # 如果不是JSON格式，直接返回内容
                    return content
            else:
                return "未能获取有效响应"
                
        except Exception as e:
            print(f"调用豆包API失败: {e}")
            return f"API调用错误: {e}"
    
    def call_volcengine_tts_stream(self, text):
        """调用火山引擎TTS流式API并实时播放音频"""
        url = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
        headers = {
            "X-Api-App-Id": self.volcengine_appid,
            "X-Api-Access-Key": self.volcengine_api_key,
            "X-Api-Resource-Id": "seed-tts-1.0",
            "Content-Type": "application/json",
            "Connection": "keep-alive"
        }
        payload = {
            "req_params":{
                "text": text,
                "speaker": "zh_female_cancan_mars_bigtts",
                "audio_params": {
                    "format": "mp3",
                    "sample_rate": 24000,
                    "enable_timestamp": True
                },
                "additions": "{\"explicit_language\":\"zh\",\"disable_markdown_filter\":true, \"enable_timestamp\":true}\"}"
            }
        }

        session = requests.Session()
        try:
            print('开始TTS流式请求...')
            response = session.post(url, headers=headers, json=payload, stream=True, timeout=30)
            print(f"响应状态码: {response.status_code}")
            
            logid = response.headers.get('X-Tt-Logid')
            print(f"X-Tt-Logid: {logid}")

            # 实时处理音频流
            for chunk in response.iter_lines(decode_unicode=True):
                if not chunk:
                    continue
                    
                try:
                    data = json.loads(chunk)
                    
                    # 处理音频数据
                    if data.get("code", 0) == 0 and "data" in data and data["data"]:
                        chunk_audio = base64.b64decode(data["data"])
                        print(f"收到音频数据块，大小: {len(chunk_audio)} 字节")
                        self.audio_player.add_audio_chunk(chunk_audio)
                        
                    # 处理文本信息
                    elif data.get("code", 0) == 0 and "sentence" in data and data["sentence"]:
                        print(f"文本信息: {data['sentence']}")
                        
                    # 流结束
                    elif data.get("code", 0) == 20000000:
                        print("TTS流结束")
                        break
                        
                    # 错误处理
                    elif data.get("code", 0) > 0:
                        print(f"TTS错误响应: {data}")
                        break
                        
                except json.JSONDecodeError as e:
                    print(f"JSON解析错误: {e}")
                except Exception as e:
                    print(f"处理数据块时出错: {e}")

        except Exception as e:
            print(f"TTS请求失败: {e}")
        finally:
            response.close()
            session.close()
    
    def process_detection_cycle(self):
        """处理完整的检测周期"""
        print("检测到人物静止，开始处理...")
        
        # 转换图片为base64
        image_base64 = self.frame_to_base64(self.captured_frame)
        print("图片已编码")
        
        # 调用豆包API
        print("调用豆包大模型中...")
        doubao_response = self.call_doubao_api(image_base64)
        print(f"豆包返回: {doubao_response}")
        
        # 调用TTS API并播放
        print("生成语音并播放...")
        self.call_volcengine_tts_stream(doubao_response)
        
        # 处理完成，等待人物离开
        self.state = "WAITING_FOR_LEAVE"
        print("处理完成，等待人物离开...")
    
    def run(self):
        """主运行循环"""
        if not self.initialize_camera():
            return
        
        self.is_running = True
        print("系统启动，开始检测运动...")
        print("按 'q' 键退出程序")
        
        while self.is_running:
            frame = self.camera.capture_array()
            if not frame:
                print("无法读取帧")
                break
            
            # 检测运动
            motion_level = self.detect_motion(frame)
            self.motion_history.append(motion_level)
            
            # 状态机逻辑
            if self.state == "WAITING_FOR_PERSON":
                if self.check_person_entered():
                    self.state = "PERSON_ENTERED"
                    print("检测到人物进入画面")
            
            elif self.state == "PERSON_ENTERED":
                if self.check_person_still():
                    self.captured_frame = frame.copy()
                    self.state = "PROCESSING"
                    # 在新线程中处理API调用
                    processing_thread = threading.Thread(target=self.process_detection_cycle)
                    processing_thread.daemon = True
                    processing_thread.start()
            
            elif self.state == "WAITING_FOR_LEAVE":
                if self.check_person_left():
                    # 重置所有状态
                    self.state = "WAITING_FOR_PERSON"
                    self.captured_frame = None
                    self.leave_counter = 0
                    print("人物已离开，重置检测状态")
            
            # 显示运动信息和状态
            cv2.putText(frame, f"Motion: {motion_level}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # 显示状态
            status_text = f"Status: {self.state}"
            cv2.putText(frame, status_text, (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # 显示离开计数器（在等待离开状态时）
            if self.state == "WAITING_FOR_LEAVE":
                leave_text = f"Leave Counter: {self.leave_counter}/{self.leave_threshold_count}"
                cv2.putText(frame, leave_text, (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 显示帧
            cv2.imshow('Motion Detection', frame)
            
            # 按键退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # 清理资源
        self.camera.stop()
        cv2.destroyAllWindows()
        self.is_running = False
        self.audio_player.stop()
        print("系统已关闭")

# 运行程序
if __name__ == "__main__":
    system = MotionDetectionSystem()
    system.run()