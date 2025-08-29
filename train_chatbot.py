import json
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, GlobalAveragePooling1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
import pickle
import os
import random
import tensorflow as tf

# Optional: reduce TF logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# --- Reproducibility (optional) ---
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# --- Load intents ---
with open("intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)

training_sentences = []
training_labels = []
labels = []
responses = {}

for intent in data["intents"]:
    for pattern in intent.get("patterns", []):
        training_sentences.append(pattern)
        training_labels.append(intent["tag"])
    responses[intent["tag"]] = intent.get("responses", [])
    if intent["tag"] not in labels:
        labels.append(intent["tag"])

num_classes = len(labels)

# --- Encode labels ---
lbl_encoder = LabelEncoder()
lbl_encoder.fit(training_labels)
y = lbl_encoder.transform(training_labels)

# --- Tokenize & pad ---
vocab_size = 2000
embedding_dim = 32
max_len = 25           # <- keep this number consistent everywhere
oov_token = "<OOV>"

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
tokenizer.fit_on_texts(training_sentences)
seqs = tokenizer.texts_to_sequences(training_sentences)
X = pad_sequences(seqs, truncating="post", maxlen=max_len)

# --- Build model ---
model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_len),
    GlobalAveragePooling1D(),
    Dense(32, activation="relu"),
    Dense(32, activation="relu"),
    Dense(num_classes, activation="softmax")
])

model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.summary()

# --- Train ---
epochs = 300
history = model.fit(X, np.array(y), epochs=epochs, verbose=1)

# --- Save artifacts ---
model.save("chat_model.keras")  # Keras v3 format
with open("tokenizer.pickle", "wb") as f:
    pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)
with open("label_encoder.pickle", "wb") as f:
    pickle.dump(lbl_encoder, f, protocol=pickle.HIGHEST_PROTOCOL)

print("Training complete. Saved: chat_model.keras, tokenizer.pickle, label_encoder.pickle")
