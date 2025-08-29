import os
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # optional: quieter CPU math

import json
import pickle
import random
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- Load model & preprocessors ---
model = keras.models.load_model("chat_model.keras")
with open("tokenizer.pickle", "rb") as f:
    tokenizer = pickle.load(f)
with open("label_encoder.pickle", "rb") as f:
    lbl_encoder = pickle.load(f)
with open("intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)

# --- Inference params (MUST match training) ---
max_len = 25
CONFIDENCE_THRESHOLD = 0.5

def get_fallback():
    return "Sorry, I didn't understand that. Could you rephrase?"

def get_bot_response(user_input: str) -> str:
    text = user_input.strip().lower()
    seq = tokenizer.texts_to_sequences([text])
    if not seq or not seq[0]:
        return get_fallback()

    x = pad_sequences(seq, truncating="post", maxlen=max_len)
    probs = model.predict(x, verbose=0)[0]
    prob = float(np.max(probs))
    cls = int(np.argmax(probs))
    tag = lbl_encoder.inverse_transform([cls])[0]

    if prob < CONFIDENCE_THRESHOLD:
        return get_fallback()

    for intent in intents["intents"]:
        if intent["tag"] == tag and intent.get("responses"):
            return random.choice(intent["responses"])
    return get_fallback()

def chat():
    print("Start messaging with the bot (type quit to stop)!")
    while True:
        inp = input("You: ")
        if inp.lower().strip() == "quit":
            break
        print("Bot:", get_bot_response(inp))

if __name__ == "__main__":
    chat()
