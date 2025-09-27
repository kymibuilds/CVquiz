import cv2
import time
import json
import random
import numpy as np
from handTrackingModule import HandDetector
from modules.utils import (
    overlay_image_alpha, is_pinch, check_bonds,
    draw_bonds, make_atom_image, evaluate_answer
)

# Load elements and questions
with open("elements.json", "r") as f:
    ELEMENTS = json.load(f)
with open("quizData.json", "r") as f:
    QUESTIONS = json.load(f)


def build_templates(question, elements, w, h):
    templates = []
    if question.get("atoms"):
        for i, atom in enumerate(question["atoms"]):
            elem = atom.get("element")
            if elem in elements:
                img = make_atom_image(elem, elements, 64)
                pos = [w - 100, h // 2 - (len(question["atoms"]) // 2 * 100) + i * 100]
                templates.append({'name': elem, 'image': img, 'pos': pos})
    return templates


def open_camera(cam_index=0):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_V4L2, cv2.CAP_AVFOUNDATION, 0]
    for backend in backends:
        cap = cv2.VideoCapture(cam_index, backend)
        if cap.isOpened():
            return cap
        cap.release()
    return None


def safe_brightness(base_color):
    r, g, b = [float(c) for c in base_color]
    return (r + g + b) / 3


def main():
    cap = open_camera(0)
    if cap is None or not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)

    detector = HandDetector(detection_confidence=0.6, tracking_confidence=0.6)

    dustbinImage = cv2.imread("assets/dustbin.png", cv2.IMREAD_UNCHANGED)
    dustbinImage = cv2.resize(dustbinImage, (64, 64))

    started = False
    score = 0
    current_question = None
    question_text = ""
    templates = []
    atoms = []
    selected_atom = None

    # Timing controls
    last_button_press = 0
    button_cooldown = 0.8
    last_submit_time = 0
    submit_feedback_duration = 2.0
    showing_feedback = False
    feedback_message = ""
    feedback_color = (0, 255, 0)

    # Fullscreen window
    cv2.namedWindow("Hand Tracking Test", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Hand Tracking Test", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while True:
        success, img = cap.read()
        if not success:
            print("Error: Failed to read from webcam.")
            break

        img = cv2.flip(img, 1)
        img = detector.findHands(img)
        lmList = detector.findPosition(img, draw=False)
        h, w = img.shape[:2]
        current_time = time.time()

        if not started:
            cv2.putText(img, "QUIZ GAME", (w // 2 - 200, h // 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4)

            btn_w, btn_h = 160, 45
            start_btn_pos = [w // 2 - btn_w // 2, h // 2]
            cv2.rectangle(img, tuple(start_btn_pos),
                          (start_btn_pos[0] + btn_w, start_btn_pos[1] + btn_h),
                          (50, 150, 250), -1)
            cv2.putText(img, "Start Quiz",
                        (start_btn_pos[0] + 20, start_btn_pos[1] + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            if lmList and is_pinch(lmList):
                x_pinch = (lmList[4][1] + lmList[8][1]) // 2
                y_pinch = (lmList[4][2] + lmList[8][2]) // 2
                if (start_btn_pos[0] <= x_pinch <= start_btn_pos[0] + btn_w and
                    start_btn_pos[1] <= y_pinch <= start_btn_pos[1] + btn_h):
                    started = True
                    current_question = random.choice(QUESTIONS)
                    question_text = current_question.get("question", "No question text")
                    templates = build_templates(current_question, ELEMENTS, w, h)
                    atoms.clear()
                    selected_atom = None
                    time.sleep(0.3)

            cv2.imshow("Hand Tracking Test", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Hide feedback if time passed
        if showing_feedback and current_time - last_submit_time > submit_feedback_duration:
            showing_feedback = False

        # HEADER
        cv2.putText(img, "Welcome Agni", (20, 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 200, 100), 3)
        cv2.rectangle(img, (w - 260, 20), (w - 40, 80), (0, 0, 0), -1)
        cv2.putText(img, f"Score: {score}", (w - 250, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)
        cv2.putText(img, question_text, (50, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 150, 0), 3)

        # Draw templates
        for t in templates:
            img = overlay_image_alpha(img, t['image'], t['pos'][0], t['pos'][1])

        # Dustbin
        dustbinPos = [10, h - 150]
        img = overlay_image_alpha(img, dustbinImage, dustbinPos[0], dustbinPos[1])
        cv2.putText(img, "Trash", (dustbinPos[0] - 5, dustbinPos[1] + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Buttons (only Next & Submit)
        button_width, button_height = 100, 35
        button_y = h - button_height - 15
        total_buttons_width = 2 * button_width + 50  # only 2 buttons
        start_x = (w - total_buttons_width) // 2
        next_btn_pos = [start_x, button_y]
        submit_btn_pos = [start_x + button_width + 50, button_y]

        # Draw Next
        next_color = (50, 150, 250) if current_time - last_button_press > button_cooldown else (100, 100, 150)
        cv2.rectangle(img, tuple(next_btn_pos),
                      (next_btn_pos[0] + button_width, next_btn_pos[1] + button_height),
                      next_color, -1)
        cv2.putText(img, "Next", (next_btn_pos[0] + 25, next_btn_pos[1] + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Draw Submit
        submit_color = (50, 200, 50) if current_time - last_button_press > button_cooldown else (100, 150, 100)
        cv2.rectangle(img, tuple(submit_btn_pos),
                      (submit_btn_pos[0] + button_width, submit_btn_pos[1] + button_height),
                      submit_color, -1)
        cv2.putText(img, "Submit", (submit_btn_pos[0] + 15, submit_btn_pos[1] + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # PINCH DETECTION
        if lmList and is_pinch(lmList) and not showing_feedback:
            x_pinch = (lmList[4][1] + lmList[8][1]) // 2
            y_pinch = (lmList[4][2] + lmList[8][2]) // 2

            # BUTTON INTERACTIONS
            if current_time - last_button_press > button_cooldown:
                # Next
                nx, ny = next_btn_pos
                if nx <= x_pinch <= nx + button_width and ny <= y_pinch <= ny + button_height:
                    new_question = random.choice(QUESTIONS)
                    while new_question == current_question and len(QUESTIONS) > 1:
                        new_question = random.choice(QUESTIONS)
                    current_question = new_question
                    question_text = current_question.get("question", "No question text")
                    templates = build_templates(current_question, ELEMENTS, w, h)
                    atoms.clear()
                    selected_atom = None
                    showing_feedback = False
                    last_button_press = current_time
                    print("Next question loaded")

                # Submit
                sx, sy = submit_btn_pos
                if sx <= x_pinch <= sx + button_width and sy <= y_pinch <= sy + button_height:
                    if atoms:
                        bonds = check_bonds(atoms)
                        correct = evaluate_answer(atoms, bonds, current_question)
                        if correct:
                            feedback_message = "CORRECT!"
                            feedback_color = (0, 255, 0)
                            score += 1
                            print(f"Correct answer! Score: {score}")
                        else:
                            feedback_message = "WRONG!"
                            feedback_color = (0, 0, 255)
                            print("Wrong answer!")
                        showing_feedback = True
                        last_submit_time = current_time
                        last_button_press = current_time
                        atoms.clear()
                        templates = build_templates(current_question, ELEMENTS, w, h)
                    else:
                        print("No atoms placed - cannot submit empty answer")

            # ATOM DRAGGING
            if selected_atom is None and not showing_feedback:
                for atom in reversed(atoms):
                    x_a, y_a = atom['pos']
                    if x_a < x_pinch < x_a + 64 and y_a < y_pinch < y_a + 64:
                        selected_atom = atom
                        break
                if selected_atom is None:
                    for t in templates:
                        tx, ty = t['pos']
                        if tx < x_pinch < tx + 64 and ty < y_pinch < ty + 64:
                            new_atom = {
                                'image': t['image'],
                                'pos': [x_pinch - 32, y_pinch - 32],
                                'center': [x_pinch, y_pinch],
                                'element': t['name']
                            }
                            atoms.append(new_atom)
                            selected_atom = new_atom
                            break
            elif selected_atom is not None:
                selected_atom['pos'] = [x_pinch - 32, y_pinch - 32]
                selected_atom['center'] = [x_pinch, y_pinch]

                dx, dy = dustbinPos
                if dx <= x_pinch <= dx + 64 and dy <= y_pinch <= dy + 64:
                    if selected_atom in atoms:
                        atoms.remove(selected_atom)
                        print("Atom deleted")
                    selected_atom = None
        else:
            selected_atom = None

        # Draw atoms and bonds
        for atom in atoms:
            img = overlay_image_alpha(img, atom['image'], atom['pos'][0], atom['pos'][1])
        if atoms:
            bonds = check_bonds(atoms)
            img = draw_bonds(img, atoms, bonds)

        # Feedback overlay
        if showing_feedback:
            overlay = img.copy()
            cv2.rectangle(overlay, (w//4, h//3), (3*w//4, 2*h//3), (0, 0, 0), -1)
            img = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
            text_size = cv2.getTextSize(feedback_message, cv2.FONT_HERSHEY_SIMPLEX, 2, 4)[0]
            text_x = (w - text_size[0]) // 2
            text_y = h // 2
            cv2.putText(img, feedback_message, (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, feedback_color, 4)
            remaining_time = submit_feedback_duration - (current_time - last_submit_time)
            time_text = f"Next action in {remaining_time:.1f}s"
            time_x = (w - cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]) // 2
            cv2.putText(img, time_text, (time_x, text_y + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            cv2.putText(img, "Drag atoms to build molecules | Submit your answer | Next for new question",
                        (20, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Hand Tracking Test", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Final Score: {score}")


if __name__ == "__main__":
    main()
