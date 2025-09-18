import tkinter as tk
from tkinter import messagebox, ttk
import sqlite3
import datetime
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO
import time
from gpiozero import OutputDevice
from PIL import ImageGrab
import numpy as np

DB_NAME = "history.db"
RELAY_PIN = 17
light_on = False
current_balut_count = 0
current_penoy_count = 0
image = ""

relay = OutputDevice(RELAY_PIN, active_high=False, initial_value=False)

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS History (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            balut_count INTEGER,
            penoy_count INTEGER,
            total INTEGER,
            image BLOB,
            datetime TEXT
        )
    ''')
    conn.commit()
    conn.close()

def insert_record():
    global current_balut_count, current_penoy_count
    balut = current_balut_count
    penoy = current_penoy_count
    total = balut + penoy
    dt = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Capture current frame from video
    ret, frame = cap.read()
    if not ret:
        messagebox.showerror("Error", "Failed to capture image from camera.")
        return

    # Run YOLO prediction on the frame
    results = model.predict(source=frame, conf=0.30, verbose=False)
    annotated_frame = results[0].plot()

    # Encode annotated image (with bounding boxes) to PNG
    _, buffer = cv2.imencode('.png', annotated_frame)
    image_bytes = buffer.tobytes()

    # Insert record into DB
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO History (balut_count, penoy_count, total, image, datetime) VALUES (?, ?, ?, ?, ?)",
              (balut, penoy, total, image_bytes, dt))
    conn.commit()
    conn.close()
    
    messagebox.showinfo("Record", f"Saved to history:\nBalut: {balut}, Penoy: {penoy}, Total: {total}")

def fetch_history():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT id, balut_count, penoy_count, total, datetime, image FROM History ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def show_history():
    history_window = tk.Toplevel(root)
    history_window.title("History")
    history_window.geometry("600x400")
    style = ttk.Style()
    style.theme_use("clam")

    tree = ttk.Treeview(history_window, columns=("balut", "penoy", "total", "datetime"), show="headings")
    for col in tree["columns"]:
        tree.heading(col, text=col.title(), anchor=tk.CENTER)
        tree.column(col, anchor=tk.CENTER, width=120)

    scrollbar = ttk.Scrollbar(history_window, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    tree.pack(expand=True, fill="both", padx=10, pady=10)

    records = fetch_history()

    for i, row in enumerate(records):
        tree.insert("", "end", iid=i, values=row[1:5])  # Skip ID and image when inserting

    def on_row_double_click(event):
        item_id = tree.focus()
        if not item_id:
            return
        index = int(item_id)
        image_data = records[index][5]
        if image_data:
            show_image_window(image_data)

    tree.bind("<Double-1>", on_row_double_click)

def show_image_window(image_data):
    image_window = tk.Toplevel(root)
    image_window.title("Captured Image")
    image_window.geometry("400x400")
    
    # Convert byte data to image
    image_array = np.frombuffer(image_data, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)
    image_pil = image_pil.resize((380, 300), Image.ANTIALIAS)
    image_tk = ImageTk.PhotoImage(image_pil)

    img_label = tk.Label(image_window, image=image_tk)
    img_label.image = image_tk  # Keep reference
    img_label.pack(padx=10, pady=10)

def toggle_light():
    global light_on
    light_on = not light_on
    if light_on:
        relay.on()
        light_button.config(text="Light ON", style="On.TButton")
    else:
        relay.off()
        light_button.config(text="Light OFF", style="Off.TButton")

model = YOLO("V4epoch25.pt")
cap = cv2.VideoCapture(0)
time.sleep(2)

init_db()
root = tk.Tk()
root.title("Egg Classifier Control Panel")
root.geometry("700x500")
root.configure(bg="#2e2e2e")

style = ttk.Style()
style.theme_use("clam")
style.configure("TButton", font=("Segoe UI", 10), padding=6)
style.configure("On.TButton", background="#4caf50", foreground="white")
style.configure("Off.TButton", background="#f44336", foreground="white")
style.configure("TLabel", background="#2e2e2e", foreground="white", font=("Segoe UI", 11))

top_frame = tk.Frame(root, bg="#2e2e2e")
top_frame.pack(fill="x", pady=10, padx=10)

light_button = ttk.Button(top_frame, text="Light OFF", style="Off.TButton", width=12, command=toggle_light)
light_button.pack(side="right", padx=5)

record_button = ttk.Button(top_frame, text="Record", width=12, command=insert_record)
record_button.pack(side="left", padx=5)

history_button = ttk.Button(top_frame, text="History", width=12, command=show_history)
history_button.pack(side="left", padx=5)

video_label = tk.Label(root, bg="#2e2e2e")
video_label.pack(pady=10)

bottom_frame = tk.Frame(root, bg="#2e2e2e")
bottom_frame.pack(pady=10)

balut_count_label = ttk.Label(bottom_frame, text="Balut: 0")
balut_count_label.pack(side="left", padx=20)

penoy_count_label = ttk.Label(bottom_frame, text="Penoy: 0")
penoy_count_label.pack(side="left", padx=20)

def update_video():
    global current_balut_count, current_penoy_count
    ret, frame = cap.read()
    if not ret:
        return
    results = model.predict(source=frame, conf=0.30, verbose=False)
    annotated_frame = results[0].plot()
    balut_count = 0
    penoy_count = 0
    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls == 0:
            balut_count += 1
        elif cls == 1:
            penoy_count += 1
    current_balut_count = balut_count
    current_penoy_count = penoy_count
    balut_count_label.config(text=f"Balut: {balut_count}")
    penoy_count_label.config(text=f"Penoy: {penoy_count}")
    frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.config(image=imgtk)
    video_label.after(10, update_video)

update_video()
root.mainloop()
