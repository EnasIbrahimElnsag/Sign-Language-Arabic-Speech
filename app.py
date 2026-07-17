import cv2
import pickle
import numpy as np
from cvzone.HandTrackingModule import HandDetector
import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont
import os
from gtts import gTTS
import pygame
import threading
import time
import streamlit as st

st.set_page_config(page_title="Sign Language Translator", layout="centered")

st.markdown("""
    <style>
    .stApp { 
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%); 
    }
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 0rem !important;
        max-width: 800px;
    }
    h1 { 
        color: #1e3c72; 
        text-align: center; 
        font-family: 'Segoe UI', sans-serif; 
        font-size: 32px !important;
        margin-bottom: 5px !important;
        padding-bottom: 0px !important;
    }
    .stCheckbox {
        background-color: #ffffff;
        padding: 10px 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #e0e0e0;
        margin-bottom: 10px;
    }
    .status-box {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #e0e0e0;
        margin-top: 10px;
        text-align: right;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("Sign Language Translator")

run_app = st.checkbox("تشغيل الكاميرا والمترجم فوراً")

col1, col2, col3 = st.columns([1, 4, 1])
with col2:
    FRAME_WINDOW = st.image([])

status_area = st.empty()

with open('sign_language_model.p', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
label_encoder = model_data['label_encoder']

detector = HandDetector(maxHands=1, detectionCon=0.7)
pygame.mixer.init()

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

arabic_map = {
    'hello': 'السلام عليكم',
    'how_are': 'عامل ايه',
    'mram': 'انا مرام صابر ',
    'college': 'انا في كليه حاسبات وذكاء اصطناعي ',
    'ahmed': 'انا احمد فرغلي',
    'proud':'انا فخور جدا ببلادي',
    'happy': 'انا سعيد ',
    'training': 'اني كنت موجود في التدريب ده'
}

if 'current_word' not in st.session_state:
    st.session_state.current_word = ""
if 'sentence' not in st.session_state:
    st.session_state.sentence = ""

def draw_arabic_text(img, text, position, font_size=32, color=(0, 255, 0)):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(img_pil)
    
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()
        
    reshaped_text = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped_text)
    
    draw.text(position, bidi_text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def play_audio_thread(text_to_speak):
    try:
        unique_filename = f"temp_voice_{int(time.time())}.mp3"
        tts = gTTS(text=text_to_speak, lang='ar', slow=False)
        tts.save(unique_filename)
        
        pygame.mixer.music.load(unique_filename)
        pygame.mixer.music.play()
        
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
            
        pygame.mixer.music.unload()
        if os.path.exists(unique_filename):
            os.remove(unique_filename)
    except Exception as e:
        print("Audio Error:", e)

def speak_text(text_to_speak):
    threading.Thread(target=play_audio_thread, args=(text_to_speak,), daemon=True).start()

if run_app:
    cap = cv2.VideoCapture(0)
    
    predicted_letter = ""
    last_added_letter = ""
    stable_counter = 0
    STABILITY_THRESHOLD = 15

    btn_cols = st.columns(4)
    with btn_cols[0]:
        add_space = st.button("مسافة [Space]", use_container_width=True)
    with btn_cols[1]:
        backspace = st.button("مسح [Backspace]", use_container_width=True)
    with btn_cols[2]:
        speak_btn = st.button("نطق [Enter]", use_container_width=True)
    with btn_cols[3]:
        clear_all = st.button("تصفير [R]", use_container_width=True)

    while run_app:
        if add_space:
            if st.session_state.current_word != "":
                st.session_state.sentence += st.session_state.current_word + " "
                st.session_state.current_word = ""
                last_added_letter = ""
            add_space = False

        if backspace:
            st.session_state.current_word = ""
            backspace = False

        if speak_btn:
            final_phrase = st.session_state.sentence + st.session_state.current_word
            if final_phrase.strip() != "":
                speak_text(final_phrase)
            speak_btn = False

        if clear_all:
            st.session_state.current_word = ""
            st.session_state.sentence = ""
            last_added_letter = ""
            stable_counter = 0
            clear_all = False

        success, img = cap.read()
        if not success:
            break

        img_output = img.copy()
        
        try:
            hands, _ = detector.findHands(img, draw=False)
        except Exception:
            continue

        prediction_to_show = ""

        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']
            lmList = hand['lmList']
            
            h_img, w_img, _ = img.shape
            ymin, ymax = max(0, y - 20), min(h_img, y + h + 20)
            xmin, xmax = max(0, x - 20), min(w_img, x + w + 20)

            for p1, p2 in connections:
                pt1 = (lmList[p1][0], lmList[p1][1])
                pt2 = (lmList[p2][0], lmList[p2][1])
                cv2.line(img_output, pt1, pt2, (255, 120, 0), 2)

            for lm in lmList:
                cx, cy = lm[0], lm[1]
                cv2.circle(img_output, (cx, cy), 6, (255, 255, 0), -1)
                cv2.circle(img_output, (cx, cy), 2, (255, 255, 255), -1)

            cv2.rectangle(img_output, (xmin, ymin), (xmax, ymax), (255, 120, 0), 2)

            data_aux = []
            x_origin = lmList[0][0]
            y_origin = lmList[0][1]
            for lm in lmList:
                data_aux.append(lm[0] - x_origin)
                data_aux.append(lm[1] - y_origin)

            if len(data_aux) == 42:
                pred_idx = model.predict([data_aux])[0]
                raw_prediction = label_encoder.inverse_transform([pred_idx])[0]
                
                prediction = arabic_map.get(raw_prediction, raw_prediction)
                prediction_to_show = prediction
                
                if prediction == predicted_letter:
                    stable_counter += 1
                else:
                    predicted_letter = prediction
                    stable_counter = 0

                if stable_counter == STABILITY_THRESHOLD:
                    if prediction != last_added_letter:
                        st.session_state.current_word = prediction
                        last_added_letter = prediction

            if prediction_to_show != "":
                img_output = draw_arabic_text(img_output, prediction_to_show, (x, y - 40), font_size=40, color=(0, 255, 0))
        else:
            stable_counter = 0
            last_added_letter = ""

        img_display = cv2.cvtColor(img_output, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_display, (480, 360))
        FRAME_WINDOW.image(img_resized)

        status_area.markdown(f"""
            <div class="status-box">
                <div style="font-size: 20px; color: #e74c3c; font-weight: bold; margin-bottom: 5px;">
                    الكلمة الحالية: <span style="color: #2c3e50;">{st.session_state.current_word}</span>
                </div>
                <div style="font-size: 20px; color: #3498db; font-weight: bold;">
                    الجملة الكاملة: <span style="color: #2c3e50;">{st.session_state.sentence}</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            if st.session_state.current_word != "":
                st.session_state.sentence += st.session_state.current_word + " "
                st.session_state.current_word = ""
                last_added_letter = ""
        elif key == 13:
            final_phrase = st.session_state.sentence + st.session_state.current_word
            if final_phrase.strip() != "":
                speak_text(final_phrase)
        elif key == ord('r'):
            st.session_state.current_word = ""
            st.session_state.sentence = ""
            last_added_letter = ""
            stable_counter = 0
        elif key == 8:
            st.session_state.current_word = ""
        elif key == ord('q'):
            break
            
    cap.release()
else:
    st.info("قم بتفعيل الاختيار أعلاه لفتح الكاميرا وبدء الترجمة.")