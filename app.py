import os
import sys
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from fpdf import FPDF
from huggingface_hub import InferenceClient
import gradio as gr
import tempfile
import shutil
from dotenv import load_dotenv 
load_dotenv()

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
K_RETRIEVE = 3
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
OUTPUT_PDF = "output_answer.pdf"

API_KEY = os.getenv("HF_API_KEY")
if not API_KEY:
    print("Error: HF_API_KEY is not set in environment variables.")
    sys.exit(1)
    

client = InferenceClient(provider="nscale", api_key=API_KEY)

def run_rag_from_pdf(pdf_path, question):
    if not os.path.exists(pdf_path):
        return "PDF file not found.", None

    try:
        reader = PdfReader(pdf_path)
        text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
    except Exception as e:
        return f"Error reading PDF: {e}", None

    if not text.strip():
        return "No text found in PDF.", None

    def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            chunks.append(text[start:end])
            start += size - overlap
        return chunks

    chunks = chunk_text(text)
    model = SentenceTransformer(EMBEDDING_MODEL)
    dim = model.get_sentence_embedding_dimension()
    embeddings = model.encode(chunks, show_progress_bar=False)
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype(np.float32))
    q_embedding = model.encode([question])
    _, I = index.search(np.array(q_embedding).astype(np.float32), k=K_RETRIEVE)
    context_str = "\n---\n".join([chunks[i] for i in I[0]])

    try:
        completion = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Answer only using the context. If not found, say it's unavailable."},
                {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {question}"},
            ],
            max_tokens=350,
            temperature=0.1,
        )
        answer = completion.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM Error: {e}", None

    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.multi_cell(0, 10, f"Question: {question}\n\n".encode('latin-1', 'replace').decode('latin-1'))
        pdf.multi_cell(0, 10, f"Answer:\n{answer}".encode('latin-1', 'replace').decode('latin-1'))
        pdf.output(OUTPUT_PDF)
    except Exception as e:
        return f"Failed to write PDF: {e}", None

    return answer, OUTPUT_PDF

def summarize_pdf(pdf_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfile(pdf_file.name, tmp.name)
        try:
            reader = PdfReader(tmp.name)
            full_text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
        except Exception as e:
            return f"Failed to read PDF: {e}", None

        if not full_text.strip():
            return "No text found in PDF.", None

        try:
            summary = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You are a summarization assistant."},
                    {"role": "user", "content": f"Content to summarize:\n{full_text[:10000]}"},
                ],
                max_tokens=400,
                temperature=0.5,
            ).choices[0].message.content.strip()
        except Exception as e:
            return f"Error summarizing: {e}", None

        try:
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=12)
            pdf.multi_cell(0, 10, f"Summary:\n{summary}".encode('latin-1', 'replace').decode('latin-1'))
            output_path = "summary_output.pdf"
            pdf.output(output_path)
        except Exception as e:
            return f"Failed to save summary PDF: {e}", None

        return summary, output_path

def gradio_interface(pdf_file, question):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfile(pdf_file.name, tmp.name)
        return run_rag_from_pdf(tmp.name, question)

with gr.Blocks() as demo:
    gr.Markdown("## Ask Questions from PDF Notes with LLaMA-3")

    with gr.Row():
        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
    
    with gr.Row():
        question_input = gr.Textbox(label="Your question (press Enter)", lines=1)
        submit_button = gr.Button("Get Answer")
        summarize_button = gr.Button("Summarize PDF")

    answer_output = gr.Textbox(label="Response", lines=10)
    download_output = gr.File(label="Download PDF")

    question_input.submit(fn=gradio_interface, inputs=[pdf_input, question_input], outputs=[answer_output, download_output])
    submit_button.click(fn=gradio_interface, inputs=[pdf_input, question_input], outputs=[answer_output, download_output])
    summarize_button.click(fn=summarize_pdf, inputs=[pdf_input], outputs=[answer_output, download_output])

demo.launch(share=True)
