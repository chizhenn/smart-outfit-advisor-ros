#!/usr/bin/env python3
"""
gemini_llm.py - Multimodal reasoning node using the Gemini 2.5 Flash REST API.

Waits until both the scenario text (from STT) and the cropped outfit image
(from YOLO) are received, displays them for Y/N confirmation, then sends
both to Gemini 2.5 Flash in a single multimodal call and publishes the
generated feedback sentence. Thread-safe: only one prompt runs at a time.

Supports continuous interaction: after the first turn, the image is cached
so the user can ask follow-up questions without recapturing. The full
conversation history is sent to Gemini for context-aware replies.

ROS Topics:
- Subscribes to: /outfit_scenario_input     (String) -> scenario from STT
- Subscribes to: /outfit_image_path         (String) -> cropped image path from YOLO
- Subscribes to: /session_control           (String) -> "continue" / "end"
- Publishes to:  /outfit_feedback_response  (String) -> LLM-generated feedback

Example input  : scenario "I will go to a presentation" + image of person in T-shirt
Example output : published String -> "Nice shirt! Change the ripped jeans to plain
                                      pants to look much better and more professional."
"""

import os
import base64
import threading
import rospy
import requests
from std_msgs.msg import String

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set. Run: export GEMINI_API_KEY='your-key'")

API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={API_KEY}"

latest_scenario = None
latest_image_path = None
cached_image_b64 = None      # cached after first turn for follow-ups
conversation_history = []    # multi-turn context for Gemini
feedback_pub = None
analysis_lock = threading.Lock()

def scenario_callback(msg):
    global latest_scenario
    latest_scenario = msg.data
    rospy.loginfo(f"[LLM] Scenario received: {latest_scenario}")
    try_analyze()

def image_callback(msg):
    global latest_image_path, cached_image_b64
    latest_image_path = msg.data
    cached_image_b64 = None  # reset cache when a new image arrives
    rospy.loginfo(f"[LLM] Image received: {latest_image_path}")
    try_analyze()

def session_callback(msg):
    if msg.data == "end":
        rospy.loginfo("[LLM] Session ended by user.")
        rospy.signal_shutdown("Session ended")
    elif msg.data == "continue":
        rospy.loginfo("[LLM] Session continues. Ready for follow-up question.")

def try_analyze():
    global latest_scenario, latest_image_path, cached_image_b64, conversation_history

    # Only one thread can run analysis at a time
    if not analysis_lock.acquire(blocking=False):
        return

    try:
        # Determine if this is the first turn or a follow-up
        is_followup = len(conversation_history) > 0 and cached_image_b64 is not None

        if is_followup:
            if latest_scenario is None:
                return
            scenario = latest_scenario
            image_path = "(reusing previous capture)"
            latest_scenario = None
        else:
            if latest_scenario is None or latest_image_path is None:
                return
            # Snapshot and clear immediately to prevent duplicate prompt
            scenario = latest_scenario
            image_path = latest_image_path
            latest_scenario = None
            latest_image_path = None

        # Show inputs for confirmation
        print("\n" + "=" * 60)
        if is_followup:
            print("[LLM] Follow-up question received:")
        else:
            print("[LLM] Both inputs received and ready:")
        print(f"  Scenario : \"{scenario}\"")
        print(f"  Image    : {image_path}")
        print("=" * 60)
        print("[LLM] Send to Gemini? (y = process, n = cancel & reset): ", end="", flush=True)
        choice = input().strip().lower()

        if choice != 'y':
            rospy.loginfo("[LLM] Cancelled by user. Waiting for new inputs.")
            return

        rospy.loginfo("[LLM] Confirmed. Calling Gemini...")

        # Load and cache image on first turn
        if not is_followup:
            with open(image_path, "rb") as f:
                cached_image_b64 = base64.b64encode(f.read()).decode("utf-8")

        system_prompt = """You are Juno, a smart outfit advisor robot for university students.

TASK: Look at the person's outfit in the image and answer the user's question about whether it fits the occasion.

GROUNDING RULES (critical):
- ONLY describe clothing items you can clearly see in the image.
- If you cannot see something clearly (e.g. shoes are cut off, lighting is poor), DO NOT mention or guess it.
- DO NOT invent colors, patterns, brands, accessories, or details that are not visible.
- DO NOT assume the person's gender, age, body type, or identity.
- DO NOT comment on the person's face, skin, hair, or physical features — only clothing.
- If the image is too unclear to judge the outfit, reply exactly: "I can't see your outfit clearly. Please stand in better lighting and try again."
- If no person is visible, reply exactly: "I don't see anyone in the image. Please stand in front of the camera."

OUTPUT RULES:
- Speak directly to the user ("you", "your").
- Positive tone first, then ONE specific, practical suggestion if needed.
- No lists, no markdown, no emojis, no quotation marks around the reply.
- For follow-up questions, refer naturally to what you said before.

Style examples:
- "Nice shirt! Change the ripped jeans to plain pants to look more professional."
- "Casual is good! Just wear closed shoes instead of sandals for safety."
- "Great color! A simple shirt would look better than a hoodie for dinner."
- "Perfect! You're wearing the right sports clothes."
"""

        # Build the new user turn
        if not is_followup:
            # First turn: image + system prompt + scenario
            new_user_parts = [
                {"text": system_prompt + f"\n\nThe user said: \"{scenario}\""},
                {"inline_data": {"mime_type": "image/jpeg", "data": cached_image_b64}}
            ]
        else:
            # Follow-up: just the new question (history already has the image)
            new_user_parts = [{"text": f"The user now says: \"{scenario}\""}]

        conversation_history.append({"role": "user", "parts": new_user_parts})

        payload = {
            "contents": conversation_history,
            "generationConfig": {
                "temperature": 0.9,
                "topP": 0.95
            }
        }

        response = requests.post(API_URL, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()

        feedback = data["candidates"][0]["content"]["parts"][0]["text"].strip()

        # Save Gemini's reply to history for the next follow-up
        conversation_history.append({"role": "model", "parts": [{"text": feedback}]})

        rospy.loginfo(f"[LLM] *** Gemini feedback: {feedback} ***")
        feedback_pub.publish(feedback)

    except FileNotFoundError:
        rospy.logerr(f"[LLM] Image file not found.")
    except requests.exceptions.RequestException as e:
        rospy.logerr(f"[LLM] API request error: {e}")
        feedback_pub.publish("Sorry, I couldn't reach Gemini. Please try again.")
    except (KeyError, IndexError) as e:
        rospy.logerr(f"[LLM] Bad response: {e}")
    except Exception as e:
        rospy.logerr(f"[LLM] Error: {e}")
    finally:
        analysis_lock.release()

def llm_node():
    global feedback_pub
    rospy.init_node('gemini_llm', anonymous=True)
    rospy.Subscriber('/outfit_scenario_input', String, scenario_callback)
    rospy.Subscriber('/outfit_image_path', String, image_callback)
    rospy.Subscriber('/session_control', String, session_callback)
    feedback_pub = rospy.Publisher('/outfit_feedback_response', String, queue_size=10)
    rospy.loginfo("[LLM] Gemini (REST) ready. Waiting for inputs...")
    rospy.spin()

if __name__ == '__main__':
    try:
        llm_node()
    except rospy.ROSInterruptException:
        pass