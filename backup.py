import tkinter as tk
from tkinter import messagebox, ttk
import sqlite3
import datetime
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO
import time
from gpiozero import OutputDevice  # Import gpiozero

# --- Constants ---
DB_NAME = "history.db"
RELAY_PIN = 17  # GPIO17, active-low relay
light_on = False
current_balut_count = 0
current_penoy_count = 0

# --- GPIO Setup ---
relay = OutputDevice(RELAY_PIN, active_high=False, initial_value=False)  # Use gpiozero

# --- Database Setup ---
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS History (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            balut_count INTEGER,
            penoy_count INTEGER,
            total INTEGER,
            datetime TEXT
        )
    ''')
    conn.commit()
    conn.close()

def insert_record():
    balut = current_balut_count
    penoy = current_penoy_count
    total = balut + penoy
    dt = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO History (balut_count, penoy_count, total, datetime) VALUES (?, ?, ?, ?)",
              (balut, penoy, total, dt))
    conn.commit()
    conn.close()
    messagebox.showinfo("Record", f"Saved to history:\nBalut: {balut}, Penoy: {penoy}, Total: {total}")

def fetch_history():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT balut_count, penoy_count, total, datetime FROM History ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def show_history():
    history_window = tk.Toplevel(root)
    history_window.title("History")
    history_window.geometry("500x300")
    
    tree = ttk.Treeview(history_window)
    tree['columns'] = ("balut", "penoy", "total", "datetime")

    tree.column("#0", width=0, stretch=tk.NO)
    tree.column("balut", anchor=tk.CENTER, width=80)
    tree.column("penoy", anchor=tk.CENTER, width=80)
    tree.column("total", anchor=tk.CENTER, width=80)
    tree.column("datetime", anchor=tk.CENTER, width=200)

    tree.heading("#0", text="", anchor=tk.CENTER)
    tree.heading("balut", text="Balut Count", anchor=tk.CENTER)
    tree.heading("penoy", text="Penoy Count", anchor=tk.CENTER)
    tree.heading("total", text="Total", anchor=tk.CENTER)
    tree.heading("datetime", text="Datetime", anchor=tk.CENTER)

    for row in fetch_history():
        tree.insert("", "end", values=row)

    tree.pack(expand=True, fill="both", padx=10, pady=10)

def toggle_light():
    global light_on
    light_on = not light_on

    if light_on:
        relay.on()  # Relay ON (active-low)
        light_button.config(text="Light ON")
    else:
        relay.off()  # Relay OFF
        light_button.config(text="Light OFF")

# --- YOLO Model Setup ---
model = YOLO("V4epoch25.pt")
cap = cv2.VideoCapture(0)
time.sleep(2)

# --- GUI Setup ---
init_db()
root = tk.Tk()
root.title("Control Panel with Camera")
root.geometry("680x480")
root.configure(bg="#f0f0f0")

# Video display area
video_label = tk.Label(root)
video_label.pack()

# Buttons
light_button = tk.Button(root, text="Light OFF", font=("Arial", 8), width=10, height=2, command=toggle_light)
light_button.place(x=580, y=10)

record_button = tk.Button(root, text="Record", font=("Arial", 8), width=10, height=2, command=insert_record)
record_button.place(x=10, y=10)

history_button = tk.Button(root, text="History", font=("Arial", 8), width=10, height=2, command=show_history)
history_button.place(x=10, y=60)

# Labels for object count
balut_count_label = tk.Label(root, text="Balut: 0", font=("Arial", 12), bg="#f0f0f0")
balut_count_label.place(x=10, y=420)

penoy_count_label = tk.Label(root, text="Penoy: 0", font=("Arial", 12), bg="#f0f0f0")
penoy_count_label.place(x=120, y=420)

# --- Update Loop for Camera Feed ---
def update_video():
    global current_balut_count, current_penoy_count

    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        return

    results = model.predict(source=frame, conf=0.1, verbose=False)
    annotated_frame = results[0].plot()

    # Count objects
    balut_count = 0
    penoy_count = 0
    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls == 0:
            balut_count += 1
        elif cls == 1:
            penoy_count += 1

    # Update current counts and labels
    current_balut_count = balut_count
    current_penoy_count = penoy_count
    balut_count_label.config(text=f"Balut: {balut_count}")
    penoy_count_label.config(text=f"Penoy: {penoy_count}")

    # Display video
    frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk  # Keep reference to avoid garbage collection
    video_label.config(image=imgtk)

    # Repeat the update after 10 ms
    video_label.after(10, update_video)

# Start video update loop
update_video()

# Start GUI loop
root.mainloop()
