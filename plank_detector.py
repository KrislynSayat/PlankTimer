import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import subprocess # We will use this to run the Mac sound player
import os

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# --- Plank Logic Variables ---
# This variable will hold the state of the plank:
# None: Not in plank
# "Correct": In a good plank position
# "Low Hips": Hips are too low
# "High Hips": Hips are too high
plank_state = None
plank_start_time = 0
# total_plank_duration will store the accumulated time of correct planking
total_plank_duration = 0
# A flag to ensure the "incorrect form" sound plays only once per mistake
sound_played = False
# This is the angle threshold for a straight body in a plank
# You can adjust this value to make the detection stricter or more lenient
CORRECT_PLANK_ANGLE_THRESHOLD = 20  # In degrees

# --- IMPORTANT ---
# You must have these sound files in the same directory as this script.
LOW_HIPS_SOUND_PATH = 'low_hips.wav'
HIGH_HIPS_SOUND_PATH = 'high_hips.wav'


def play_sound_in_thread(sound_path):
    """Plays a sound in a separate thread to prevent video lag."""
    try:
        # On macOS, 'afplay' is built-in and works perfectly without extra libraries
        subprocess.run(['afplay', sound_path], check=True)
    except Exception as e:
        print(f"Error playing sound: {e}")
        print(f"Ensure you have a file named '{sound_path}' in the same folder.")


def calculate_angle(a, b, c):
    """Calculates the angle between three points (in degrees)."""
    a = np.array(a)  # First point
    b = np.array(b)  # Midpoint
    c = np.array(c)  # Endpoint

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])
    
    # Normalize angle to be between 0 and 360
    angle = (radians * 180.0 / np.pi + 360) % 360

    return angle

def main():
    """Main function to run the plank detector."""
    global plank_state, plank_start_time, total_plank_duration, sound_played

    # We need a 'feedback' variable to be defined at the start
    feedback = "Initializing..."
    display_duration = total_plank_duration

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # To improve performance, optionally mark the image as not writeable to
        # pass by reference.
        image.flags.writeable = False
        # Convert the BGR image to RGB.
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process the image and find pose landmarks.
        results = pose.process(image)

        # Convert the image back to BGR.
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Extract landmarks
        try:
            landmarks = results.pose_landmarks.landmark

            # Get landmark objects
            shoulder_lm = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            hip_lm = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
            ankle_lm = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]

            # --- NEW VISIBILITY CHECK ---
            # Check if all required landmarks are clearly visible
            min_visibility = 0.5 # You can adjust this threshold
            if (shoulder_lm.visibility < min_visibility or
                hip_lm.visibility < min_visibility or
                ankle_lm.visibility < min_visibility):
                
                # If landmarks are not visible, it's not a valid pose for planking.
                # Treat this as an exception/error case.
                raise ValueError("Required landmarks not visible")
            # --- END OF NEW CHECK ---

            # Get coordinates for shoulder, hip, and ankle
            shoulder = [shoulder_lm.x, shoulder_lm.y]
            hip = [hip_lm.x, hip_lm.y]
            ankle = [ankle_lm.x, ankle_lm.y]

            # Calculate the angle of the body
            body_angle = calculate_angle(shoulder, hip, ankle)

            # --- Plank Detection Logic ---
            current_time = time.time()
            display_duration = total_plank_duration

            # Check if the body is in a correct plank position
            if 180 - CORRECT_PLANK_ANGLE_THRESHOLD < body_angle < 180 + CORRECT_PLANK_ANGLE_THRESHOLD:
                if plank_state != "Correct":
                    # Switched to correct form, start/resume the timer
                    plank_state = "Correct"
                    plank_start_time = current_time
                    sound_played = False  # Reset sound flag for the next mistake
                
                # If timer is running, calculate the current session's time
                if plank_start_time > 0:
                    display_duration += (current_time - plank_start_time)
                
                feedback = "Correct Plank!"
            else:
                # Body is in an incorrect position
                # If we were just in a correct plank, pause the timer and store the duration
                if plank_state == "Correct":
                    total_plank_duration += (current_time - plank_start_time)
                    plank_start_time = 0 # Stop the timer

                # Determine error type and set sound file
                sound_to_play = None
                
                # --- LOGIC FIXED HERE ---
                # Angle < 180 means body is folding in (Piking/High Hips)
                if body_angle < 180 - CORRECT_PLANK_ANGLE_THRESHOLD:
                    plank_state = "High Hips"
                    feedback = "Hips are too high!"
                    sound_to_play = HIGH_HIPS_SOUND_PATH
                
                # Angle > 180 means body is folding out (Sagging/Low Hips)
                else: 
                    plank_state = "Low Hips"
                    feedback = "Hips are too low!"
                    sound_to_play = LOW_HIPS_SOUND_PATH
                # ----------------------

                # If the form is incorrect, play the specific sound once
                if not sound_played and sound_to_play:
                    # Run sound in a thread to avoid freezing the video feed
                    threading.Thread(target=play_sound_in_thread, args=(sound_to_play,)).start()
                    sound_played = True

            # Draw the pose annotation on the image.
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
            )

        except Exception as e:
            # This will catch errors if no person is detected in the frame
            # OR if our visibility check fails (the 'ValueError' we added)
            if plank_state == "Correct":
                total_plank_duration += (time.time() - plank_start_time)

            plank_state = None
            plank_start_time = 0
            
            # Set feedback to guide the user
            feedback = "Position sideways to camera"
            display_duration = total_plank_duration # Show the saved time
            
            # You can uncomment the line below to see any other errors
            # if not isinstance(e, ValueError): # Don't print our custom error
            #    print(f"Error: {e}")
            pass

        # Display feedback and timer on the screen
        h, w, _ = image.shape
        cv2.putText(image, feedback, (int(w*0.05), int(h*0.1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(image, f"Time: {int(display_duration)}s", (int(w*0.05), int(h*0.2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

        # Display the resulting frame
        cv2.imshow('Plank Detector', image)

        # Exit logic
        if cv2.waitKey(5) & 0xFF == 27:  # Press 'ESC' to exit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
