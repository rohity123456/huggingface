# from datasets import load_dataset
# ds = load_dataset("ag_news")
# print(ds)
# print("Sample:", ds["train"][0]) # type: ignore

# from transformers import pipeline
# clf = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
# # Product review
# review = "The battery life of this laptop is amazing. I can use it all day without charging!"
# print(clf(review))

# # Tweet about a movie
# tweet = "Just watched the new sci-fi movie. The visuals were stunning, but the story was boring."
# print(clf(tweet))

# # Customer feedback
# feedback = "I had a terrible experience with the support team. They were slow and unhelpful."
# print(clf(feedback))

# # News headline
# headline = "Stock markets soar as investors show renewed confidence in the economy."
# print(clf(headline))

# # Multiple sentences (batch)
# texts = [
#     "The food was cold and tasteless.",
#     "Absolutely loved the new update! Everything works perfectly.",
#     "I'm not sure how I feel about this change.",
#     "Service was quick, but the staff seemed uninterested."
# ]
# print(clf(texts))


from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
name = "distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)
inputs = tok("Hugging Face makes NLP simple.", return_tensors="pt")
inputs = {k: v.cpu() for k, v in inputs.items()}
model = model.cpu()
with torch.no_grad():
    out = model(**inputs)
print("Logits:", out.logits.shape)  