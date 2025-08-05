from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

model_name = "google/flan-t5-small"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

pretrained_pipeline = pipeline("text2text-generation", model=model, tokenizer=tokenizer)

def infer_pretrained(prompt: str) -> str:
    result = pretrained_pipeline(prompt, max_new_tokens=100, do_sample=False)
    return result[0]["generated_text"]
