#!/usr/bin/env python3
"""
google_stt.py - Speech-to-Text node using Google Speech Recognition API.

Captures the user's spoken scenario from the microphone, transcribes it
into English text, and publishes it after Y/N confirmation. Stops listening
during TTS playback to avoid hearing the robot's own voice. Supports
continuous interaction via /session_control.

ROS Topics:
- Subscribes to: /stt_control            (String) -> "stop" / "start"
- Subscribes to: /session_control        (String) -> "continue" / "end"
- Publishes to:  /outfit_scenario_input  (String) -> transcribed scenario

Example input  : audio of user saying "I will go to a presentation"
Example output : published String -> "I will go to a presentation"
"""

import rospy
import speech_recognition as sr
from std_msgs.msg import String

is_listening = True
waiting_for_speech = True   # True when STT should actively listen
shutdown = False

def control_callback(msg):
    global is_listening
    if msg.data == "stop":
        is_listening = False
    elif msg.data == "start":
        is_listening = True

def session_callback(msg):
    global waiting_for_speech, shutdown
    if msg.data == "continue":
        rospy.loginfo("[STT] Session continues. Listening for next question...")
        waiting_for_speech = True
    elif msg.data == "end":
        rospy.loginfo("[STT] Session ended by user.")
        shutdown = True
        rospy.signal_shutdown("Session ended")

def google_stt():
    global waiting_for_speech

    rospy.init_node('google_stt', anonymous=True)
    pub = rospy.Publisher('/outfit_scenario_input', String, queue_size=10, latch=True)
    rospy.Subscriber('/stt_control', String, control_callback)
    rospy.Subscriber('/session_control', String, session_callback)

    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 200
    recognizer.dynamic_energy_threshold = False
    recognizer.pause_threshold = 0.8

    rospy.sleep(2)

    with sr.Microphone() as source:
        rospy.loginfo("[STT] Calibrating ambient noise (1s)...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        rospy.loginfo("[STT] Ready. Speak your scenario.")

        while not rospy.is_shutdown() and not shutdown:
            if not is_listening or not waiting_for_speech:
                rospy.sleep(0.5)
                continue

            try:
                rospy.loginfo("[STT] Listening...")
                audio = recognizer.listen(source, timeout=10, phrase_time_limit=8)
                rospy.loginfo("[STT] Audio captured, sending to Google...")

                text = recognizer.recognize_google(audio, language="en-MY")

                # Show transcription
                print(f"\n[STT] Heard: \"{text}\"")
                print("[STT] Confirm? (y = use this, n = retry): ", end="", flush=True)
                choice = input().strip().lower()

                if choice == 'y':
                    pub.publish(text)
                    rospy.loginfo(f"[STT] *** CONFIRMED: '{text}' sent to LLM ***")
                    waiting_for_speech = False  # pause until session_control says "continue"
                else:
                    rospy.loginfo("[STT] Rejected. Listening again...")

            except sr.WaitTimeoutError:
                rospy.loginfo("[STT] No speech detected, listening again...")
            except sr.UnknownValueError:
                rospy.loginfo("[STT] Could not understand audio.")
            except sr.RequestError as e:
                rospy.logerr(f"[STT] Google API error: {e}")
                rospy.sleep(2)
            except Exception as e:
                rospy.logerr(f"[STT] Unexpected error: {e}")
                rospy.sleep(1)

    rospy.loginfo("[STT] Shutting down.")

if __name__ == '__main__':
    try:
        google_stt()
    except rospy.ROSInterruptException:
        pass