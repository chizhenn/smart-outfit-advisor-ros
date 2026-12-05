#!/usr/bin/env python3
"""
yolo_outfit_detector.py - Person detection node using YOLOv8.

Subscribes to the live camera feed, runs YOLOv8 in real time to detect
the user as a "person", and on user trigger (SPACE + 10s countdown + Y/N
confirmation) saves the annotated frame and cropped outfit image, then
publishes the cropped image path for the LLM node. Supports continuous
interaction: on a new session, the user can press SPACE to recapture.

ROS Topics:
- Subscribes to: /usb_cam/image_raw   (sensor_msgs/Image) -> live camera frames
- Subscribes to: /session_control     (String)            -> "continue" / "end"
- Publishes to:  /outfit_image_path   (String)            -> path to cropped image

Controls (in the live window):
  SPACE - start 10s countdown
  Y     - confirm preview, send to LLM
  N     - reject preview, retry
  Q     - quit

Example input  : sensor_msgs/Image stream from /usb_cam/image_raw
Example output : published String -> "/tmp/outfit_capture_1.jpg"
"""

import time
import rospy
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO

# States
STATE_IDLE = "idle"
STATE_COUNTDOWN = "countdown"
STATE_PREVIEW = "preview"
STATE_DONE = "done"

state = STATE_IDLE
countdown_start = None
preview_frame = None       # annotated frame to display in preview
preview_raw = None         # raw frame for cropping
preview_detections = None  # detection list
image_path_pub = None
bridge = CvBridge()
model = YOLO('yolov8n.pt')

COUNTDOWN_SECONDS = 10

def session_callback(msg):
    global state
    if msg.data == "continue":
        rospy.loginfo("[YOLO] Session continues. Press SPACE to recapture, or stay idle to reuse last image.")
        state = STATE_IDLE
    elif msg.data == "end":
        rospy.loginfo("[YOLO] Session ended by user.")
        rospy.signal_shutdown("Session ended")

def image_callback(msg):
    global state, countdown_start, preview_frame, preview_raw, preview_detections

    try:
        frame = bridge.imgmsg_to_cv2(msg, "bgr8")

        # PREVIEW: show frozen frame with Y/N prompt
        if state == STATE_PREVIEW:
            display = preview_frame.copy()
            cv2.putText(display, "Use this image?  Y = Confirm   N = Retry",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
            cv2.imshow("Outfit Advisor - Live View", display)
            handle_key()
            return

        # DONE: keep showing live feed with overlay, no more processing
        if state == STATE_DONE:
            display = frame.copy()
            cv2.putText(display, "Image captured. Waiting for LLM...",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
            cv2.imshow("Outfit Advisor - Live View", display)
            handle_key()
            return

        # IDLE or COUNTDOWN: run YOLO detection
        results = model(frame, verbose=False)
        annotated = frame.copy()
        detections = []

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls)
                conf = float(box.conf)
                if cls_id == 0 and conf > 0.5:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append((x1, y1, x2, y2, conf))
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated, f"Person {conf:.2f}",
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 255, 0), 2)

        cv2.putText(annotated, f"People: {len(detections)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)

        # Warn the user on screen if no person is currently detected
        if len(detections) == 0:
            cv2.putText(annotated, "No person detected - please stand in view",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

        if state == STATE_COUNTDOWN:
            elapsed = time.time() - countdown_start
            remaining = COUNTDOWN_SECONDS - elapsed

            if remaining > 0:
                cv2.putText(annotated, "GET READY",
                            (annotated.shape[1] // 2 - 130, annotated.shape[0] // 2 - 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.putText(annotated, f"{int(remaining) + 1}",
                            (annotated.shape[1] // 2 - 50, annotated.shape[0] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 8)
            else:
                # Countdown finished — check if a person was actually captured
                if len(detections) == 0:
                    rospy.logwarn("[YOLO] No person detected at capture time. Press SPACE to retry.")
                    state = STATE_IDLE
                    countdown_start = None
                else:
                    # Capture done — freeze and move to preview
                    preview_frame = annotated.copy()
                    preview_raw = frame.copy()
                    preview_detections = detections
                    state = STATE_PREVIEW
                    rospy.loginfo("[YOLO] Captured. Press Y to confirm, N to retry.")
        else:
            cv2.putText(annotated, "Press SPACE to capture (10s countdown)",
                        (10, annotated.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Outfit Advisor - Live View", annotated)
        handle_key()

    except Exception as e:
        rospy.logerr(f"[YOLO] Frame error: {e}")

def handle_key():
    global state, countdown_start, preview_frame, preview_raw, preview_detections
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        rospy.signal_shutdown("User quit")
        return

    if state == STATE_IDLE and key == ord(' '):
        rospy.loginfo("[YOLO] SPACE pressed — starting 10s countdown")
        countdown_start = time.time()
        state = STATE_COUNTDOWN

    elif state == STATE_PREVIEW:
        if key == ord('y'):
            confirm_and_publish()
            state = STATE_DONE
            rospy.loginfo("[YOLO] Image confirmed. Waiting for next session...")
        elif key == ord('n'):
            rospy.loginfo("[YOLO] Rejected. Press SPACE to retry.")
            state = STATE_IDLE
            preview_frame = None
            preview_raw = None
            preview_detections = None

def confirm_and_publish():
    """Save and publish the confirmed capture for LLM."""
    if not preview_detections:
        rospy.logwarn("[YOLO] No people in confirmed frame.")
        return

    for i, (x1, y1, x2, y2, conf) in enumerate(preview_detections, start=1):
        cropped = preview_raw[y1:y2, x1:x2]
        cv2.imwrite(f"/tmp/outfit_capture_{i}.jpg", cropped)

    cv2.imwrite("/tmp/outfit_annotated.jpg", preview_frame)
    image_path_pub.publish("/tmp/outfit_capture_1.jpg")
    rospy.loginfo(f"[YOLO] *** CONFIRMED: {len(preview_detections)} person(s) sent to LLM ***")

def yolo_detector():
    global image_path_pub
    rospy.init_node('yolo_outfit_detector', anonymous=True)
    rospy.Subscriber('/usb_cam/image_raw', Image, image_callback)
    rospy.Subscriber('/session_control', String, session_callback)
    image_path_pub = rospy.Publisher('/outfit_image_path', String, queue_size=10, latch=True)
    rospy.loginfo("[YOLO] Ready. SPACE = capture, Y/N = confirm/retry, Q = quit.")
    rospy.spin()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        yolo_detector()
    except rospy.ROSInterruptException:
        pass