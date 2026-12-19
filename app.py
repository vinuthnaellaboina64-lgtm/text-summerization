
"""
Text Summarization App
Summarizes long text, TXT and PDF files using BART models.
Runs locally. No API key required.
"""

import streamlit as st
from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Text Summarizer",
    page_icon="📝",
    layout="wide"
)

MODELS = {
    "DistilBART (faster, lighter)": "sshleifer/distilbart-cnn-12-6",
    "BART Large (better quality)": "facebook/bart-large-cnn"
}

LENGTHS = {
    "Short": (30, 80),
    "Medium": (60, 150),
    "Long": (100, 250)
}

CHUNK_SIZE = 900


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model(model_id):

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

    model.eval()

    return tokenizer, model


# ---------------- SPLIT TEXT INTO CHUNKS ----------------

def chunk_text(text, tokenizer, chunk_size=CHUNK_SIZE):

    words = text.split()
    chunks = []
    current_chunk = []

    for word in words:

        current_chunk.append(word)

        current_text = " ".join(current_chunk)

        tokens = tokenizer(
            current_text,
            add_special_tokens=True
        )["input_ids"]

        if len(tokens) > chunk_size:

            last_word = current_chunk.pop()

            chunks.append(" ".join(current_chunk))

            current_chunk = [last_word]

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ---------------- SUMMARIZE ONE CHUNK ----------------

def summarize_chunk(text, tokenizer, model, min_len, max_len):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    input_length = inputs["input_ids"].shape[1]

    actual_min = min(min_len, max(5, input_length // 3))
    actual_max = min(max_len, input_length - 1)

    actual_max = max(actual_max, actual_min + 1)

    with torch.inference_mode():

        summary_ids = model.generate(
            **inputs,
            min_length=actual_min,
            max_length=actual_max,
            num_beams=4,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    return tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )


# ---------------- SUMMARIZE COMPLETE TEXT ----------------

def summarize(text, tokenizer, model, min_len, max_len):

    chunks = chunk_text(text, tokenizer)

    if not chunks:
        return ""

    progress = st.progress(0, text="Starting summarization...")

    summaries = []

    for i, chunk in enumerate(chunks, 1):

        summary = summarize_chunk(
            chunk,
            tokenizer,
            model,
            min_len,
            max_len
        )

        summaries.append(summary)

        progress.progress(
            i / len(chunks),
            text=f"Summarizing chunk {i}/{len(chunks)}"
        )

    progress.empty()

    combined_summary = " ".join(summaries)

    # Merge summaries if necessary
    while len(chunks) > 1 and len(
        tokenizer.encode(combined_summary)
    ) > CHUNK_SIZE:

        chunks = chunk_text(combined_summary, tokenizer)

        summaries = []

        for i, chunk in enumerate(chunks, 1):

            summary = summarize_chunk(
                chunk,
                tokenizer,
                model,
                min_len,
                max_len
            )

            summaries.append(summary)

        combined_summary = " ".join(summaries)

    return combined_summary


# ---------------- READ PDF ----------------

def read_pdf(file):

    reader = PdfReader(file)

    text = "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )

    return text


# ---------------- SIDEBAR SETTINGS ----------------

st.sidebar.header("⚙️ Settings")

model_name = st.sidebar.selectbox(
    "Choose Model",
    list(MODELS.keys())
)

length = st.sidebar.radio(
    "Summary Length",
    list(LENGTHS.keys()),
    index=1
)


# ---------------- MAIN APPLICATION ----------------

st.title("📝 Text Summarizer")

st.write(
    "Paste long text or upload a TXT/PDF file "
    "to generate an automatic summary."
)

source = st.radio(
    "Select Input Type",
    ["Paste text", "Upload file"],
    horizontal=True
)

text = ""

# ---------------- TEXT INPUT ----------------

if source == "Paste text":

    text = st.text_area(
        "Enter your text",
        height=300,
        placeholder="Paste your article, notes or document here..."
    )

# ---------------- FILE UPLOAD ----------------

else:

    file = st.file_uploader(
        "Upload TXT or PDF file",
        type=["txt", "pdf"]
    )

    if file is not None:

        try:

            if file.name.lower().endswith(".pdf"):

                text = read_pdf(file)

            else:

                text = file.getvalue().decode(
                    "utf-8",
                    errors="ignore"
                )

            with st.expander("Preview Extracted Text"):

                st.write(text[:3000])

        except Exception as e:

            st.error(f"File reading error: {e}")


# ---------------- SUMMARIZE BUTTON ----------------

if st.button("⚡ Summarize", type="primary"):

    word_count = len(text.split())

    if word_count < 50:

        st.warning(
            "Please provide at least 50 words of text."
        )

    else:

        try:

            with st.spinner("Loading AI model..."):

                tokenizer, model = load_model(
                    MODELS[model_name]
                )

            min_len, max_len = LENGTHS[length]

            summary = summarize(
                text,
                tokenizer,
                model,
                min_len,
                max_len
            )

            if not summary.strip():

                st.error("Could not generate a summary.")

            else:

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader("📄 Original Text")

                    st.caption(f"{word_count} words")

                    st.write(
                        text[:5000] +
                        ("..." if len(text) > 5000 else "")
                    )

                with col2:

                    st.subheader("✨ Summary")

                    summary_count = len(summary.split())

                    reduction = max(
                        0,
                        100 - summary_count * 100 // word_count
                    )

                    st.caption(
                        f"{summary_count} words | "
                        f"{reduction}% shorter"
                    )

                    st.success(summary)

                    st.download_button(
                        "⬇️ Download Summary",
                        data=summary,
                        file_name="summary.txt",
                        mime="text/plain"
                    )

        except Exception as e:

            st.error(f"An error occurred: {e}")
