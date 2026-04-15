# =========================
# IMPORTS
# =========================
import os
import tiktoken
import pandas as pd
from dotenv import load_dotenv
from datasets import load_dataset
from sklearn.metrics import f1_score
from langchain_openai import ChatOpenAI

# =========================
# LOAD ENV VARIABLES
# =========================
load_dotenv()

# =========================
# INIT MODEL
# =========================
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# =========================
# 1. TOKENIZER TEST
# =========================
def tokenizer_test():
    print("\n=== TOKENIZER TEST ===")

    encoding = tiktoken.encoding_for_model("gpt-4o")

    system_message = """Perform Sentiment analysis of the review presented in the user message.
    The result should be positive or negative. Do not justify your response."""

    tokens = encoding.encode(system_message)

    print("Encoding:", encoding.name)
    print("Num tokens:", len(tokens))
    print("Tokens:", tokens)


# =========================
# 2. LOAD DATASET
# =========================
def load_data():
    print("\n=== LOADING DATASET ===")

    dataset = load_dataset("imdb")
    df = dataset["train"].to_pandas()

    # convert labels
    df["sentiment"] = df["label"].apply(
        lambda x: "positive" if x == 1 else "negative"
    )

    print("Dataset loaded:", df.shape)

    return df


# =========================
# 3. CREATE FEW-SHOT EXAMPLES
# =========================
def create_examples(df, n=2):
    pos = df[df.sentiment == "positive"].sample(n)
    neg = df[df.sentiment == "negative"].sample(n)

    examples = pd.concat([pos, neg]).sample(frac=1)

    return examples[["text", "sentiment"]].to_dict(orient="records")


# =========================
# 4. CREATE PROMPT
# =========================
def create_prompt(system_message, examples, user_input):
    prompt = [{"role": "system", "content": system_message}]

    for ex in examples:
        prompt.append({"role": "user", "content": ex["text"]})
        prompt.append({"role": "assistant", "content": ex["sentiment"]})

    prompt.append({"role": "user", "content": user_input})

    return prompt


# =========================
# 5. RUN ZERO-SHOT
# =========================
def zero_shot_test():
    print("\n=== ZERO SHOT TEST ===")

    system_message = """
    Classify the sentiment as 'positive' or 'negative'.
    Answer ONLY with one word.
    """

    prompt = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": "This movie was terrible and boring"}
    ]

    response = model.invoke(prompt)

    print("Prediction:", response.content)


# =========================
# 6. RUN FEW-SHOT
# =========================
def few_shot_test(df):
    print("\n=== FEW SHOT TEST ===")

    system_message = """
    Classify the sentiment as 'positive' or 'negative'.
    Answer ONLY with one word.
    """

    examples = create_examples(df, n=2)

    prompt = create_prompt(
        system_message,
        examples,
        "I really loved this movie, amazing story!"
    )

    response = model.invoke(prompt)

    print("Prediction:", response.content)


# =========================
# 7. EVALUATION (F1 SCORE)
# =========================
def evaluate(model, df_sample):
    print("\n=== EVALUATION ===")

    y_true = []
    y_pred = []

    system_message = """
    Classify the sentiment as 'positive' or 'negative'.
    Answer ONLY with one word.
    """

    for _, row in df_sample.iterrows():
        prompt = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": row["text"]}
        ]

        response = model.invoke(prompt).content.lower()

        if "positive" in response:
            pred = "positive"
        else:
            pred = "negative"

        y_true.append(row["sentiment"])
        y_pred.append(pred)

    score = f1_score(y_true, y_pred, average="micro")

    print("F1 Score:", score)


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    tokenizer_test()

    df = load_data()

    zero_shot_test()

    few_shot_test(df)

    # evaluate on small sample (faster)
    sample_df = df.sample(20)
    evaluate(model, sample_df)