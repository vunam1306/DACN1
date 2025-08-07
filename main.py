import tkinter as tk
from tkinter import simpledialog, messagebox
import mysql.connector
import os
import cv2
import numpy as np
from PIL import Image

# Cấu hình MySQL
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="face_recognition"
)
cursor = db.cursor()

# Tạo bảng nếu chưa tồn tại
cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id VARCHAR(255) PRIMARY KEY,
    name VARCHAR(255),
    dataset_path VARCHAR(255)
)
""")

# Hàm thêm người dùng
def add_user():
    user_id = simpledialog.askstring("Input", "Enter user ID:")
    user_name = simpledialog.askstring("Input", "Enter user name:")
    
    if not user_id or not user_name:
        messagebox.showerror("Error", "ID and Name are required")
        return

    dataset_path = f"dataset/{user_id}"
    os.makedirs(dataset_path, exist_ok=True)

    # Capture images for the dataset
    cam = cv2.VideoCapture(0)
    face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    count = 0

    while True:
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            count += 1
            cv2.imwrite(f"{dataset_path}/User.{user_id}.{count}.jpg", gray[y:y + h, x:x + w])
            cv2.imshow('image', img)

        k = cv2.waitKey(100) & 0xff
        if k == 27:  # press 'ESC' to quit
            break
        elif count >= 30:  # Take 30 face sample and stop video
            break

    cam.release()
    cv2.destroyAllWindows()

    cursor.execute("INSERT INTO users (id, name, dataset_path) VALUES (%s, %s, %s)", (user_id, user_name, dataset_path))
    db.commit()

    # Train the model
    train_model()
    messagebox.showinfo("Info", "User added and model trained successfully")

# Hàm training model
def train_model():
    path = 'dataset'
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    def getImagesAndLabels(path):
        imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
        faceSamples = []
        ids = []
        for imagePath in imagePaths:
            PIL_img = Image.open(imagePath).convert('L')
            img_numpy = np.array(PIL_img, 'uint8')
            id = int(os.path.split(imagePath)[-1].split(".")[1])
            faces = detector.detectMultiScale(img_numpy)
            for (x, y, w, h) in faces:
                faceSamples.append(img_numpy[y:y + h, x:x + w])
                ids.append(id)
        return faceSamples, ids

    faces, ids = getImagesAndLabels(path)
    recognizer.train(faces, np.array(ids))
    recognizer.write('trainer/trainer.yml')

# Hàm kiểm tra người dùng
def check_user():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read('trainer/trainer.yml')
    cascadePath = "haarcascade_frontalface_default.xml"
    faceCascade = cv2.CascadeClassifier(cascadePath)

    cam = cv2.VideoCapture(0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    while True:
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            id, confidence = recognizer.predict(gray[y:y + h, x:x + w])

            cursor.execute("SELECT name FROM users WHERE id = %s", (id,))
            result = cursor.fetchone()

            if confidence < 100:
                name = result[0]
                confidence = "  {0}%".format(round(100 - confidence))
            else:
                name = "unknown"
                confidence = "  {0}%".format(round(100 - confidence))

            cv2.putText(img, str(name), (x + 5, y - 5), font, 1, (255, 255, 255), 2)
            cv2.putText(img, str(confidence), (x + 5, y + h - 5), font, 1, (255, 255, 0), 1)

        cv2.imshow('camera', img)
        k = cv2.waitKey(10) & 0xff
        if k == 27:  # press 'ESC' to quit
            break

    cam.release()
    cv2.destroyAllWindows()

# Giao diện chính
def main():
    root = tk.Tk()
    root.title("Face Recognition System")
    root.geometry('300x250')
    
    add_btn = tk.Button(root, text="Add User", command=add_user)
    add_btn.pack(pady=10)

    check_btn = tk.Button(root, text="Check User", command=check_user)
    check_btn.pack(pady=10)

    root.mainloop()

if __name__ == "__main__":
    main()
