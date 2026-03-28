import os
import warnings
from io import BytesIO

import fitz
import faiss
import numpy as np
import streamlit as st
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import BlipProcessor, BlipForConditionalGeneration
from groq import Groq

import os

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("❌ GROQ_API_KEY not set. Please set it in environment variables.")
    st.stop()

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")


# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="PDF QA with Vision + Retrieval + Groq",
    page_icon="📄",
    layout="wide",
)

st.title("📄 PDF Question Answering App")
st.caption("Upload a PDF, enrich pages with image captions, build a semantic index, and ask questions.")


# -----------------------------
# Cached model loaders
# -----------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embed_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Loading image caption model...")
def load_blip_models():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model


# -----------------------------
# Core agents
# -----------------------------
class DocumentAgent:
    def __init__(self):
        self.name = "Document Agent"

    def load_pdf(self, pdf_bytes: bytes, max_pages: int = 30, zoom: float = 1.5):
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = []
        total_pages = min(len(doc), max_pages)

        for i in range(total_pages):
            page = doc[i]
            text = page.get_text("text", sort=True)

            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            img = Image.open(BytesIO(pix.tobytes("png"))).convert("RGB")

            pages.append(
                {
                    "page": i + 1,
                    "text": text,
                    "image": img,
                }
            )

        doc.close()
        return pages


class VisionAgent:
    def __init__(self, processor, model):
        self.name = "Vision Agent"
        self.processor = processor
        self.model = model

    def describe_image(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        output = self.model.generate(**inputs, max_new_tokens=60)
        caption = self.processor.decode(output[0], skip_special_tokens=True)
        return caption

    def enrich_pages(self, pages):
        enriched = []

        for p in pages:
            try:
                caption = self.describe_image(p["image"])
            except Exception as e:
                caption = f"Image caption unavailable: {str(e)}"

            enriched.append(
                {
                    "page": p["page"],
                    "text": p["text"],
                    "image": p["image"],
                    "image_caption": caption,
                    "combined": (
                        f"Page {p['page']}\n\n"
                        f"Extracted text:\n{p['text']}\n\n"
                        f"Image/diagram description:\n{caption}"
                    ),
                }
            )

        return enriched


class RetrievalAgent:
    def __init__(self, embed_model):
        self.name = "Retrieval Agent"
        self.embed_model = embed_model
        self.chunks = []
        self.index = None

    def chunk_text(self, text, size=450, overlap=80):
        words = text.split()
        chunks = []
        step = max(1, size - overlap)

        for i in range(0, len(words), step):
            chunk = " ".join(words[i:i + size]).strip()
            if chunk:
                chunks.append(chunk)

        return chunks

    def build_chunks(self, pages):
        chunks = []

        for p in pages:
            full_text = p["text"] + "\n" + p["image_caption"]
            for ch in self.chunk_text(full_text):
                chunks.append({"page": p["page"], "text": ch})

        self.chunks = chunks
        return chunks

    def build_index(self):
        if not self.chunks:
            raise ValueError("No chunks available. Build chunks first.")

        texts = [c["text"] for c in self.chunks]
        embeddings = self.embed_model.encode(
            texts,
            batch_size=16,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embeddings = np.array(embeddings).astype("float32")

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def search(self, query, k=5):
        if self.index is None:
            raise ValueError("Index is not built yet.")

        q = self.embed_model.encode(
            [query], show_progress_bar=False, normalize_embeddings=True
        )
        q = np.array(q).astype("float32")

        scores, indices = self.index.search(q, min(k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.chunks[idx].copy()
            item["score"] = float(score)
            results.append(item)

        return results

    def multi_hop(self, query, k1=5, k2=5):
        first = self.search(query, k=k1)
        expanded_query = query + " " + " ".join([r["text"][:200] for r in first])
        second = self.search(expanded_query, k=k2)

        combined = first + second
        seen = set()
        final = []

        for r in combined:
            key = (r["page"], r["text"][:150])
            if key not in seen:
                seen.add(key)
                final.append(r)

        final = sorted(final, key=lambda x: x["score"], reverse=True)
        return final[:8]


class GroqAnswerAgent:
    def __init__(self, api_key: str, model_name: str = "llama-3.1-8b-instant"):
        self.name = "Groq Answer Agent"
        self.model_name = model_name
        self.client = Groq(api_key=api_key)

    def generate_answer(self, query, retrieved_results):
        context = "\n\n".join([r["text"] for r in retrieved_results])

        prompt = f"""
You are an expert in systems engineering.

Answer the question using only the given context.

Instructions:
- Write one clear paragraph
- Use 3 to 5 sentences
- Give a theoretical explanation
- Do not mention page numbers or references
- Do not repeat the question
- If the answer is unclear, say exactly: Answer not clearly found in context

Context:
{context}

Question:
{query}

Answer:
""".strip()

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
        )
        return response.choices[0].message.content.strip()


class TaskManager:
    def __init__(self, document_agent, vision_agent, retrieval_agent, answer_agent):
        self.document_agent = document_agent
        self.vision_agent = vision_agent
        self.retrieval_agent = retrieval_agent
        self.answer_agent = answer_agent
        self.pages = None

    def ingestion_task(self, pdf_bytes, max_pages=30):
        self.pages = self.document_agent.load_pdf(pdf_bytes, max_pages=max_pages)

    def vision_task(self):
        self.pages = self.vision_agent.enrich_pages(self.pages)

    def indexing_task(self):
        self.retrieval_agent.build_chunks(self.pages)
        self.retrieval_agent.build_index()

    def qa_task(self, query):
        results = self.retrieval_agent.multi_hop(query, k1=6, k2=6)
        answer = self.answer_agent.generate_answer(query, results)
        return answer, results


# -----------------------------
# Session state
# -----------------------------
if "ready" not in st.session_state:
    st.session_state.ready = False
if "task_manager" not in st.session_state:
    st.session_state.task_manager = None
if "pages" not in st.session_state:
    st.session_state.pages = None
if "results" not in st.session_state:
    st.session_state.results = None
if "answer" not in st.session_state:
    st.session_state.answer = None


# -----------------------------
# Sidebar controls
# -----------------------------
with st.sidebar:
    st.header("Settings")

    chunk_size = st.slider("Chunk Size", 200, 800, 450)

    model_name = st.selectbox(
        "Groq model",
        ["llama-3.1-8b-instant"],
        index=0,
    )

    max_pages = st.slider("Max pages to process", 1, 100, 30)

    zoom = st.slider("Render zoom", 1.0, 2.5, 1.5, 0.1)

    show_page_preview = st.checkbox("Show page previews", value=False)

# -----------------------------
# File upload and indexing flow
# -----------------------------
uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])

col1, col2 = st.columns([1, 1])

with col1:
    build_clicked = st.button("Build Knowledge Base", use_container_width=True, type="primary")
with col2:
    clear_clicked = st.button("Clear Session", use_container_width=True)

if clear_clicked:
    for key in ["ready", "task_manager", "pages", "results", "answer"]:
        st.session_state[key] = False if key == "ready" else None
    st.success("Session cleared.")

if build_clicked:
    if uploaded_pdf is None:
        st.error("Please upload a PDF first.")
    elif not groq_api_key:
        st.error("Please enter your Groq API key.")
    else:
        try:
            embed_model = load_embed_model()
            blip_processor, blip_model = load_blip_models()

            document_agent = DocumentAgent()
            vision_agent = VisionAgent(blip_processor, blip_model)
            retrieval_agent = RetrievalAgent(embed_model)
            answer_agent = GroqAnswerAgent(api_key=groq_api_key, model_name=model_name)
            task_manager = TaskManager(
                document_agent=document_agent,
                vision_agent=vision_agent,
                retrieval_agent=retrieval_agent,
                answer_agent=answer_agent,
            )

            pdf_bytes = uploaded_pdf.read()

            with st.status("Processing PDF...", expanded=True) as status:
                st.write("Loading PDF pages...")
                # pass zoom via monkey patching arg to keep original structure minimal
                task_manager.pages = document_agent.load_pdf(pdf_bytes, max_pages=max_pages, zoom=zoom)

                st.write("Generating image captions...")
                task_manager.vision_task()

                st.write("Building semantic index...")
                task_manager.indexing_task()

                status.update(label="Knowledge base ready", state="complete")

            st.session_state.task_manager = task_manager
            st.session_state.pages = task_manager.pages
            st.session_state.ready = True
            st.success("PDF processed successfully. You can now ask questions.")

        except Exception as e:
            st.exception(e)


# -----------------------------
# Page preview section
# -----------------------------
if st.session_state.ready and st.session_state.pages:
    st.subheader("Document Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pages processed", len(st.session_state.pages))
    c2.metric("Chunks indexed", len(st.session_state.task_manager.retrieval_agent.chunks))
    c3.metric("Groq model", model_name)

    if show_page_preview:
        st.subheader("Page Previews")
        preview_count = min(5, len(st.session_state.pages))
        for p in st.session_state.pages[:preview_count]:
            with st.expander(f"Page {p['page']} preview"):
                st.image(p["image"], use_container_width=True)
                st.text_area(
                    f"Extracted text - Page {p['page']}",
                    p["text"][:3000],
                    height=200,
                    key=f"text_{p['page']}",
                )
                st.write("**Image caption:**", p.get("image_caption", "Not available"))


# -----------------------------
# QA section
# -----------------------------
st.subheader("Ask Questions")
default_questions = [
    "What is the V-model in systems engineering?",
    "What is system verification?",
    "What is the role of validation in systems engineering?",
    "What are the major life cycle phases?",
]
selected_default = st.selectbox("Quick question", ["Custom question"] + default_questions)
query = st.text_input(
    "Your question",
    value="" if selected_default == "Custom question" else selected_default,
)

ask_clicked = st.button("Get Answer", use_container_width=True)

if ask_clicked:
    if not st.session_state.ready or st.session_state.task_manager is None:
        st.error("Please build the knowledge base first.")
    elif not query.strip():
        st.error("Please enter a question.")
    else:
        try:
            with st.spinner("Retrieving context and generating answer..."):
                answer, results = st.session_state.task_manager.qa_task(query.strip())
                st.session_state.answer = answer
                st.session_state.results = results
        except Exception as e:
            st.exception(e)


if st.session_state.answer:
    st.subheader("Answer")
    st.write(st.session_state.answer)

if st.session_state.results:
    st.subheader("Retrieved Context")
    for i, r in enumerate(st.session_state.results, start=1):
        with st.expander(f"Rank {i} | Score {r['score']:.4f} | Page {r['page']}"):
            st.write(r["text"])
