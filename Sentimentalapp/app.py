import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pickle
from PIL import Image
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------------------------------
# Load Text Sentiment Model + Tokenizer
# ---------------------------------------------------
text_model = tf.keras.models.load_model("sentiment_model.h5")
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))
sent_length = 100   # SAME as used in training

# ---------------------------------------------------
# Load Image Emotion Model
# ---------------------------------------------------
img_model = tf.keras.models.load_model("emotion_model.h5")

emotion_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# ---------------------------------------------------
# Streamlit UI
# ---------------------------------------------------
st.title("🧠 Sentiment & Emotion Detection App")
st.write("Predict sentiment from **text** or emotion from **images**")

option = st.radio("Choose Input Type:", ["Text Sentiment", "Image Emotion"])

# ---------------------------------------------------
# TEXT SENTIMENT SECTION
# ---------------------------------------------------
if option == "Text Sentiment":
    st.header("📝 Text Sentiment Analysis")

    user_text = st.text_area("Enter text here")

    if st.button("Predict Sentiment"):
        if user_text.strip() == "":
            st.warning("Please enter some text.")
        else:
            seq = tokenizer.texts_to_sequences([user_text])
            padded = pad_sequences(seq, maxlen=sent_length)
            pred = text_model.predict(padded)[0][0]

            sentiment = "Positive 😀" if pred > 0.5 else "Negative 😢"
            st.success(f"**Sentiment:** {sentiment}")
            st.info(f"Model Confidence: {pred:.3f}")

# ---------------------------------------------------
# IMAGE EMOTION SECTION
# ---------------------------------------------------
elif option == "Image Emotion":
    st.header("🖼 Image Emotion Recognition")

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        img_np = np.array(img)
        gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)

        # Face Detection
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            st.warning("No face detected! Try another image.")
        else:
            for (x, y, w, h) in faces:
                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, (48, 48))
                face = face / 255.0
                face = np.expand_dims(face, axis=-1)
                face = np.expand_dims(face, axis=0)

                pred = img_model.predict(face)[0]
                idx = np.argmax(pred)

                emotion = emotion_labels[idx]
                confidence = pred[idx] * 100

                st.success(f"### Emotion: **{emotion.upper()}**")
                st.info(f"Confidence: {confidence:.2f}%")
