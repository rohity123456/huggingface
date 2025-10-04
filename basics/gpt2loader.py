from transformers import AutoModelForCausalLM, AutoTokenizer

import torch

# # Load model + tokenizer
# model_name = "facebook/llama-7b"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(model_name)


# def generate_text(prompt):
#     inputs = tokenizer.encode(prompt, return_tensors="pt")
#     outputs = model.generate(inputs, max_length=100, num_return_sequences=1)
#     generated_tokens = outputs[0]
#     generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
#     return generated_text

# prompt = "Once upon a time"
# generated_text = generate_text(prompt)
# print(generated_text)


# Encode input
# input_text = "Hello, what the fuck you are doing ?"
# # tokenizer.pad_token = tokenizer.eos_token
# inputs = tokenizer(input_text, return_tensors="pt")
# attention_mask = torch.ones_like(inputs["input_ids"], dtype=torch.bool)
# pad_token_id = tokenizer.eos_token_id

# # Generate
# outputs = model.generate(
#     inputs["input_ids"], 
#     max_length=100, 
#     temperature=0.7,   # controls creativity
#     top_p=0.9, 
#     do_sample=True,
#     pad_token_id=pad_token_id,
#     attention_mask=attention_mask,
#     num_return_sequences=1
# )

# print(tokenizer.decode(outputs[0], skip_special_tokens=True))


from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Load tokenizer & model
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

# Encode text
text = "The movie was shit!"
inputs = tokenizer(text, return_tensors="pt")

# Forward pass
with torch.no_grad():
    outputs = model(**inputs)

logits = outputs.logits
pred = torch.argmax(logits, dim=1)
print("Prediction:", "Positive" if pred == 1 else "Negative")