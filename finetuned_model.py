import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

# === Load base model ===
model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# === Prepare fine-tuning dataset from CSV ===
def prepare_dataset(csv_path):
    df = pd.read_csv(csv_path)
    ds = Dataset.from_pandas(df)
    ds = ds.map(lambda x: tokenizer(f"{x['instruction']}: {x['input']}", truncation=True, padding='max_length'), batched=False)
    ds = ds.map(lambda x: {"labels": tokenizer(x["output"], truncation=True, padding='max_length')["input_ids"]}, batched=False)
    return ds

def get_finetuned_model(csv_path):
    dataset = prepare_dataset(csv_path)
    
    # LoRA config
    lora_config = LoraConfig(
        r=8, lora_alpha=32, target_modules=["q", "v"],
        lora_dropout=0.05, bias="none", task_type=TaskType.SEQ_2_SEQ_LM
    )
    model = get_peft_model(base_model, lora_config)
    
    training_args = TrainingArguments(
        output_dir="./results",
        per_device_train_batch_size=4,
        num_train_epochs=3,
        logging_steps=5,
        save_strategy="no"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model)
    )
    trainer.train()
    
    return model
