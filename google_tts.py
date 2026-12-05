#!/usr/bin/env python3
"""
google_tts.py - Text-to-Speech node using gTTS (Google Text-to-Speech).

Subscribes to the LLM feedback, synthesises it into an MP3 file using gTTS,
and plays it through the robot's speaker via mpg321. Publishes "stop" to
/stt_control before playback and "start" after, so the STT node does not
transcribe the robot's own voice. After playback, asks the user whether to
continue the session or end it, and publishes the result to /session_control.

ROS Topics:
- Subscribes to: /outfit_feedback_response  (String) -> feedback text from LLM
- Publishes to:  /stt_control               (String) -> "stop" / "start"
- Publishes to:  /tts_status                (String) -> "speaking" / "done"
- Publishes to:  /session_control           (String) -> "continue" / "end"

Example input  : "Nice shirt! Change the ripped jeans to plain pants to
                  look much better and more professional."
Example output : audio playback of the feedback through Juno's speaker
"""

import os
import rospy
from std_msgs.msg import String
from gtts import gTTS

stt_control_pub = None
tts_status_pub = None
session_control_pub = None

def feedback_callback(msg):
    text = msg.data
    rospy.loginfo(f"[TTS] Got feedback: {text}")

    if not text or text.strip() == "":
        rospy.logwarn("[TTS] Empty text, skipping.")
        return

    try:
        stt_control_pub.publish("stop")
        tts_status_pub.publish("speaking")

        # Convert text to speech
        tts = gTTS(text=text, lang="en", slow=False)
        audio_file = "/tmp/outfit_feedback.mp3"
        tts.save(audio_file)
        rospy.loginfo("[TTS] Playing audio...")

        os.system(f"mpg321 -q {audio_file}")
        rospy.loginfo("[TTS] *** FEEDBACK DELIVERED ***")

    except Exception as e:
        rospy.logerr(f"[TTS] Error: {e}")
        return

    finally:
        rospy.sleep(0.5)
        tts_status_pub.publish("done")
        stt_control_pub.publish("start")

    # Ask user whether to continue the session
    print("\n" + "=" * 60)
    print("[TTS] Continue with another question? (y = continue, n = end session): ", end="", flush=True)
    choice = input().strip().lower()

    if choice == 'y':
        rospy.loginfo("[TTS] User chose to continue. Notifying other nodes...")
        session_control_pub.publish("continue")
    else:
        rospy.loginfo("[TTS] User chose to end the session.")
        session_control_pub.publish("end")
        rospy.sleep(1)
        rospy.signal_shutdown("Session ended")

def google_tts():
    global stt_control_pub, tts_status_pub, session_control_pub

    rospy.init_node('google_tts', anonymous=True)
    stt_control_pub = rospy.Publisher('/stt_control', String, queue_size=10)
    tts_status_pub = rospy.Publisher('/tts_status', String, queue_size=10)
    session_control_pub = rospy.Publisher('/session_control', String, queue_size=10, latch=True)
    rospy.Subscriber('/outfit_feedback_response', String, feedback_callback)

    rospy.loginfo("[TTS] Ready. Waiting for LLM feedback...")
    rospy.spin()

if __name__ == '__main__':
    try:
        google_tts()
    except rospy.ROSInterruptException:
        pass