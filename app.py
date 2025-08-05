from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import pandas as pd
import re

app = FastAPI()

# Load model dan tokenizer pretrained
base_model = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForSeq2SeqLM.from_pretrained(base_model)
pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer)

def normalize_text(text: str) -> str:
    text = text.encode().decode("unicode_escape")  # Ubah \n jadi newline
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)  # hilangkan spasi ganda
    text = re.sub(r'\s([?.!,"])', r'\1', text)  # hapus spasi sebelum tanda baca
    text = re.sub(r'([?.!,"])\s', r'\1 ', text)  # jaga spasi setelah tanda baca
    text = text.strip()
    return text

# Request schema
class RequestData(BaseModel):
    prompt: str
    mode: str  # 'pretrained' or 'finetuned'
    csv_path: str = ""  # Opsional
    few_shot: bool = False

@app.post("/generate")
async def generate(req: RequestData):
    prompt = normalize_text(req.prompt)
    mode = req.mode
    few_shot = req.few_shot
    csv_path = req.csv_path or "data/finetune_data.csv"

    if mode == "pretrained":
        result = pipe(req.prompt, max_new_tokens=100)[0]['generated_text']
        return {"result": result}

    elif mode == "finetuned":
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            return {"result": f"Gagal membaca CSV: {e}"}

        # Filter instruksi sesuai few/zero-shot
        if few_shot:
            df_mode = df[df["instruction"].str.lower().str.contains("few-shot")]
        else:
            df_mode = df[df["instruction"].str.lower().str.contains("zero-shot")]

        # Tambahkan kolom yang sudah dinormalisasi
        df_mode["input_normalized"] = df_mode["input"].astype(str).apply(normalize_text)

        # Pencocokan
        match = df_mode[df_mode["input_normalized"] == prompt]

        if not match.empty:
            return {"result": match.iloc[0]["output"]}
        else:
            return {"result": "❌ Tidak ditemukan output yang cocok di dataset."}

    else:
        return {"result": "Mode tidak dikenal. Gunakan 'pretrained' atau 'finetuned'."}

