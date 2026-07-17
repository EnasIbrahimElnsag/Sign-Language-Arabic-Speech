import cv2
import csv
import os
from cvzone.HandTrackingModule import HandDetector

label = 'training' 
csv_file = 'hand_landmarks_data.csv'

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1, detectionCon=0.7)
count = 0

print(f"Ready to collect data for: {label}")
print("Press 's' to save landmarks. Press 'q' to quit.")

while True:
    success, img = cap.read()
    if not success:
        continue

    img_display = img.copy()
    
    try:
        hands, img = detector.findHands(img, draw=True)
    except Exception as e:
        continue
    
    data_aux = []

    if hands:
        hand = hands[0]
        lmList = hand['lmList']
        
        x_origin = lmList[0][0]
        y_origin = lmList[0][1]
        
        for lm in lmList:
            x = lm[0] - x_origin
            y = lm[1] - y_origin
            data_aux.append(x)
            data_aux.append(y)

    cv2.imshow("Collect Landmarks", img)
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('s'):
        if len(data_aux) == 42:
            data_row = data_aux + [label]
            
            with open(csv_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(data_row)
                
            count += 1
            print(f"Saved sample {count} for '{label}'")
        else:
            print("Warning: Hand not fully visible. Try again!")
            
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Finished! Collected {count} samples for '{label}'.")