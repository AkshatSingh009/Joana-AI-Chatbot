import json
import numpy as np
import pickle
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
import random

print("=== CHATBOT TEST SCRIPT ===")

# Load everything
model = load_model("chat_model.keras")
with open("tokenizer.pickle", "rb") as f:
    tokenizer = pickle.load(f)
with open("label_encoder.pickle", "rb") as f:
    lbl_encoder = pickle.load(f)
with open("intents.json") as f:
    intents = json.load(f)

max_len = 20

print(f"Model loaded: {model is not None}")
print(f"Available classes: {list(lbl_encoder.classes_)}")
print(f"Number of intents: {len(intents['intents'])}")

# Test specific inputs that should work
test_cases = [
    "hello",
    "hi", 
    "hey",
    "goodbye",
    "bye",
    "thanks",
    "thank you",
    "what is your name",
    "who are you",
    "help me",
    "what can you do",
    "tell me a joke",
    "how are you"
]

print("\n=== TESTING PREDICTIONS ===")

for test_input in test_cases:
    print(f"\nTesting: '{test_input}'")
    
    # Tokenize
    seq = tokenizer.texts_to_sequences([test_input.lower()])
    print(f"  Tokenized: {seq}")
    
    if not seq or not seq[0]:
        print("  ❌ TOKENIZATION FAILED")
        continue
    
    # Predict
    padded = pad_sequences(seq, truncating="post", maxlen=max_len)
    result = model.predict(padded, verbose=0)
    
    # Get results
    prob = np.max(result)
    predicted_class = np.argmax(result)
    tag = lbl_encoder.inverse_transform([predicted_class])[0]
    
    print(f"  Predicted: {tag}")
    print(f"  Confidence: {prob:.4f}")
    
    # Find matching intent
    found_intent = False
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            response = random.choice(intent["responses"])
            print(f"  Response: {response}")
            found_intent = True
            break
    
    if not found_intent:
        print(f"  ❌ TAG '{tag}' NOT FOUND IN INTENTS")

print("\n=== CHECKING FOR ISSUES ===")

# Check model vs intents consistency
model_classes = len(lbl_encoder.classes_)
intent_count = len(intents["intents"])
print(f"Model classes: {model_classes}")
print(f"Intent count: {intent_count}")

if model_classes != intent_count:
    print("❌ MISMATCH: Model classes != Intent count")
    print("You may need to retrain the model!")
else:
    print("✓ Model classes match intent count")

# Check if all intent tags are in label encoder
missing_tags = []
for intent in intents["intents"]:
    if intent["tag"] not in lbl_encoder.classes_:
        missing_tags.append(intent["tag"])

if missing_tags:
    print(f"❌ Missing tags in label encoder: {missing_tags}")
else:
    print("✓ All intent tags found in label encoder")

print("\n=== TEST COMPLETE ===")