import tkinter as tk
from tkinter import scrolledtext
import json
import pickle
import random
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- Load artifacts ---
model = keras.models.load_model("chat_model.keras")
with open("tokenizer.pickle", "rb") as f:
    tokenizer = pickle.load(f)
with open("label_encoder.pickle", "rb") as f:
    lbl_encoder = pickle.load(f)
with open("intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)

# --- Params (match training) ---
max_len = 25
CONFIDENCE_THRESHOLD = 0.5

def fallback_text():
    return "Sorry, I didn't understand that. Could you rephrase?"

def get_response(user_input: str) -> str:
    text = user_input.strip().lower()
    seq = tokenizer.texts_to_sequences([text])
    if not seq or not seq[0]:
        return fallback_text()

    x = pad_sequences(seq, truncating="post", maxlen=max_len)
    probs = model.predict(x, verbose=0)[0]
    prob = float(np.max(probs))
    cls = int(np.argmax(probs))
    tag = lbl_encoder.inverse_transform([cls])[0]

    if prob < CONFIDENCE_THRESHOLD:
        return fallback_text()

    for intent in intents["intents"]:
        if intent["tag"] == tag and intent.get("responses"):
            return random.choice(intent["responses"])
    return fallback_text()

# --- GUI ---
def send_message(event=None):
    user_input = entry.get()
    if not user_input.strip():
        return
    chat_area.insert(tk.END, f"You: {user_input}\n", "user")
    chat_area.see(tk.END)
    entry.delete(0, tk.END)

    reply = get_response(user_input)
    chat_area.insert(tk.END, f"Bot: {reply}\n", "bot")
    chat_area.see(tk.END)

root = tk.Tk()
root.title("Chatbot")
root.geometry("520x520")

chat_area = scrolledtext.ScrolledText(root, wrap=tk.WORD, state="normal")
chat_area.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
chat_area.tag_config("user", foreground="blue")
chat_area.tag_config("bot", foreground="green")

entry = tk.Entry(root, font=("Segoe UI", 12))
entry.pack(padx=10, pady=(0,6), fill=tk.X)
entry.bind("<Return>", send_message)

send_btn = tk.Button(root, text="Send", command=send_message)
send_btn.pack(pady=(0,10))

chat_area.insert(tk.END, "Bot: Hello! How can I help you today?\n", "bot")
entry.focus_set()

root.mainloop()
