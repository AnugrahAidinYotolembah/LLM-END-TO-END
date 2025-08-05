# import time
# import pandas as pd

# request_count = 0

# def log_response_time(func):
#     def wrapper(*args, **kwargs):
#         global request_count
#         start = time.time()
#         result = func(*args, **kwargs)
#         end = time.time()
#         duration = round(end - start, 2)
#         request_count += 1
#         print(f"[INFO] Request #{request_count} - Time: {duration}s")
#         return result
#     return wrapper

# def format_few_shot(current_question, csv_path, num_examples=2):
#     df = pd.read_csv(csv_path)
#     # Filter hanya baris zero-shot
#     zero_shot_df = df[df["instruction"].str.contains("zero-shot")].dropna()
    
#     # Ambil N contoh sebagai few-shot
#     examples = zero_shot_df.sample(n=min(num_examples, len(zero_shot_df)))
    
#     formatted_prompt = ""
#     for _, row in examples.iterrows():
#         formatted_prompt += f"Q: {row['input']}\nA: {row['output']}\n\n"
    
#     # Tambahkan pertanyaan akhir yang ingin dijawab
#     formatted_prompt += f"Q: {current_question}\nA:"
#     return formatted_prompt

import pandas as pd

def format_few_shot(current_question, csv_path, num_examples=2):
    df = pd.read_csv(csv_path)
    zero_shot_df = df[df["instruction"].str.contains("zero-shot", case=False)].dropna()

    examples = zero_shot_df.sample(n=min(num_examples, len(zero_shot_df)))

    formatted_prompt = "Answer the following questions:\n\n"

    for _, row in examples.iterrows():
        formatted_prompt += f"Q: {row['input']}\nA: {row['output']}\n\n"

    formatted_prompt += f"Q: {current_question}\nA:"
    return formatted_prompt
