import streamlit as st
from transformers import pipeline, CLIPProcessor, CLIPModel
from openai import OpenAI
from PIL import Image
import torch
import io
import soundfile as sf

# Load pipelines
@st.cache_resource
def load_pipelines():
    return {
        "sentiment": pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        ),
        "generator": pipeline(
            "text-generation",
            model="gpt2"
        ),
        "image_classifier": pipeline(
            "image-classification",
            model="google/vit-base-patch16-224"
        ),
        "asr": pipeline(
            "automatic-speech-recognition",
            model="facebook/wav2vec2-base-960h"
        ),
    }

# Load CLIP
@st.cache_resource
def load_clip():
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor

pipelines = load_pipelines()
clip_model, clip_processor = load_clip()

# UI
st.title("🤖 Multi-Modal AI Playground")

task = st.sidebar.selectbox(
    "Choose a task",
    ["Sentiment Analysis", "Text Generation", "Image Classification", "Speech Recognition"]
)

# ------------------ SENTIMENT ------------------
if task == "Sentiment Analysis":
    text = st.text_area("Enter text", "I love using transformers!")

    if st.button("Analyze"):
        result = pipelines["sentiment"](text)[0]
        st.write(f"**Sentiment:** {result['label']}")
        st.write(f"**Score:** {result['score']:.4f}")

# ------------------ TEXT GENERATION ------------------
elif task == "Text Generation":
    prompt = st.text_area("Enter prompt", "Once upon a time")

    if st.button("Generate"):
        import time
        from openai import OpenAI, RateLimitError, NotFoundError

       import os

        client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model="openrouter/free",
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a creative text completion assistant. "
                                       "When given any text, continue it naturally and creatively. "
                                       "Do NOT ask questions. Just continue writing from where the text left off."
                        },
                        {
                            "role": "user",
                            "content": f"Continue this text:\n\n{prompt}"
                        }
                    ],
                    max_tokens=1024
                )

                if response and response.choices:
                    choice = response.choices[0]
                    message = choice.message
                    content = message.content

                    if not content:
                        raw = response.model_dump()
                        reasoning = raw["choices"][0]["message"].get("reasoning", "")
                        if reasoning:
                            content = reasoning
                        else:
                            reasoning_details = raw["choices"][0]["message"].get("reasoning_details", [])
                            if reasoning_details:
                                content = reasoning_details[0].get("text", "")

                    if content:
                        st.write(content)
                        st.caption(f"Tokens used: {response.usage.total_tokens}")
                    else:
                        st.error("Could not extract any content from response.")
                else:
                    st.error("Empty response from API.")
                break

            except RateLimitError:
                if attempt < max_retries - 1:
                    st.warning(f"Rate limited, retrying in 10s... ({attempt+1}/{max_retries})")
                    time.sleep(10)
                else:
                    st.error("Still rate limited. Try again in a minute.")

            except NotFoundError:
                st.error("Model not found.")
                break

            except Exception as e:
                st.error(f"Unexpected error: {e}")
                break
# ------------------ IMAGE CLASSIFICATION ------------------
elif task == "Image Classification":
    uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file)

        st.image(image, caption="Uploaded Image", use_column_width=True)

        if st.button("Classify"):
            result = pipelines["image_classifier"](image)
            for res in result[:3]:
                st.write(f"{res['label']} : {res['score']:.4f}")

# ------------------ SPEECH RECOGNITION (FINAL FIX) ------------------
elif task == "Speech Recognition":
    uploaded_audio = st.file_uploader("Upload audio file", type=["wav", "mp3"])

    if uploaded_audio:
        if st.button("Transcribe"):
            import librosa
            import numpy as np

            # Read file properly and resample to 16kHz
            audio_bytes = uploaded_audio.read()
            audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)

            # Ensure audio is valid
            if len(audio) < 1000:
                st.error("Audio too short or invalid. Please upload a proper audio file.")
            else:
                result = pipelines["asr"](audio)
                st.write(result["text"])