# Smart Outfit Advisor (ROS Robot)

A voice-interactive robot that checks whether your outfit suits a scenario such as an interview, a lab session or sport. You say the scenario, the camera captures your outfit, Gemini judges the fit, and the robot speaks its feedback back to you. Built on ROS Noetic and the Juno robot.

Autonomous Robot group project. 

**Tech:** ROS Noetic, Python, YOLOv8, Gemini 2.5 Flash, Google Speech Recognition, gTTS, OpenCV

![Architecture](architecture.png)

## Nodes
| Node | Role |
|---|---|
| `google_stt.py` | Turns speech into text (Google STT) and publishes `/outfit_scenario_input` |
| `yolo_outfit_detector.py` | Detects the person with YOLOv8, crops the outfit on SPACE and publishes `/outfit_image_path` |
| `gemini_llm.py` | Judges the outfit against the scenario (Gemini 2.5 Flash) and publishes `/outfit_feedback_response` |
| `google_tts.py` | Speaks the feedback (gTTS) and pauses STT through `/stt_control` |

- **Follow-ups:** `/session_control` lets you ask follow-up questions that reuse the cached image and chat history.
- **Ethics:** each input is shown for a Y/N confirmation before it is sent to the LLM. The prompt judges only the outfit, never the person.

## Setup
Requires Ubuntu 20.04 and ROS Noetic.
```bash
cd ~/catkin_ws/src && git clone https://github.com/chizhenn/smart-outfit-advisor-ros outfit_advisor
pip install SpeechRecognition gTTS pyaudio ultralytics opencv-python requests
sudo apt install mpg321 portaudio19-dev ros-noetic-cv-bridge ros-noetic-usb-cam
export GEMINI_API_KEY='your-key'
chmod +x ~/catkin_ws/src/outfit_advisor/*.py
cd ~/catkin_ws && catkin_make && source devel/setup.bash
```

## Run
Run each command in its own terminal:
```bash
roscore
rosrun usb_cam usb_cam_node _video_device:=/dev/video0 _pixel_format:=yuyv
rosrun outfit_advisor google_stt.py
rosrun outfit_advisor yolo_outfit_detector.py
rosrun outfit_advisor gemini_llm.py
rosrun outfit_advisor google_tts.py
```
