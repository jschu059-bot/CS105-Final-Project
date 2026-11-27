import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer
from IPython.display import HTML, display
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)
CAT_NAMES = {
    1: "News & Politics",
    2: "CS & Data Science",
    3: "Lit, Music & TV",
    4: "Health & Fitness",
    5: "Food, Home & Pets"
}

STOP_WORDS = ENGLISH_STOP_WORDS
stemmer = PorterStemmer()

def preprocess(text, stem=False):
    if pd.isna(text):
        return []
    tokens = re.findall(r"[a-z]+", str(text).lower())
    tokens = [
        t for t in tokens
        if t not in STOP_WORDS and len(t) > 1
    ]
    if stem:
        tokens = [stemmer.stem(t) for t in tokens]

    return tokens


def prepare_data():
    file_path = Path(__file__).resolve().parent / "Team 5.xlsx"
    df = pd.read_excel(file_path, sheet_name="Corpus")
    df["category_2"] = (
        df["category_2"]
        .fillna("none")
        .astype(str)
        .str.strip()
    )
    df["sentiment"] = df["sentiment"].str.strip()
    df["category"] = df["category_1"].map(CAT_NAMES)
    df["type"] = np.where(
        df["category_2"] == "none",
        "Single",
        "Mixed"
    )
    df["n_words"] = df["text"].str.split().str.len()
    df["tokens"] = df["text"].apply(preprocess)
    df["clean"] = df["tokens"].str.join(" ")

    return df

def show_tokens(tokens, color="steelblue"):
    chips = "".join(
        f'<span style="background-color:{color};'
        f'color:white;padding:3px 9px;margin:3px;'
        f'border-radius:12px;display:inline-block;'
        f'font-family:monospace;font-size:13px">'
        f'{t}</span>'
        for t in tokens
    )

    display(HTML(chips))

def main():
    df = prepare_data()
    corpus = df[ ["text", "category_1", "category_2", "sentiment"] ].copy()
    corpus.insert(0, "doc_id", range(1, len(corpus) + 1))
    output_path = Path(__file__).resolve().parent / "demo_corpus.csv"
    corpus.to_csv(output_path, index=False)

    print(f"Saved {len(corpus)} documents to demo_corpus.csv")
    print("Number of documents:", len(df))
    display(df.head(8))

    nltk.download("punkt_tab", quiet=True)
    raw = df.iloc[0]["text"]

    print("RAW:", raw)
    print("\nSENTS:")

    for s in sent_tokenize(raw):
        print(" -", s)

    print("\nWORDS:")
    show_tokens(word_tokenize(raw))
    example = df.iloc[min(60, len(df) - 1)]["text"]

    print("\nOriginal:", example)

    show_tokens(preprocess(example))
    show_tokens(preprocess(example, stem=True), color="blue")

    all_text = " ".join(df["text"].dropna().astype(str))

    steps = {
        "raw split()": set(all_text.split()),
        "lowercase + letters": set(
            re.findall(r"[a-z]+", all_text.lower())),
        "- stop words": {
            t for toks in df["tokens"] for t in toks
        },
        "+ stemming": {
            t
            for txt in df["text"]
            for t in preprocess(txt, stem=True)
        }
    }

    sizes = pd.Series({
        k: len(v) for k, v in steps.items()
    })

    ax = sizes.plot.bar(
        color=["paleturquoise", "turquoise",
               "teal", "darkslategray"],
        rot=0,
        width=0.65,
        figsize=(8, 4)
    )

    for i, v in enumerate(sizes):
        ax.text(i, v + 8, v, ha="center", fontweight="bold")

    ax.set_title("Unique words after each preprocessing step")
    ax.set_ylabel("Vocabulary size")
    plt.show()

    freq = Counter(
        t for toks in df["tokens"] for t in toks
    )

    top = pd.Series(dict(freq.most_common(15)))
    ax = top[::-1].plot.barh(
        color="navy",
        figsize=(8, 5)
    )

    ax.set_title("15 most frequent words (after cleaning)")
    ax.set_xlabel("Count")

    for i, v in enumerate(top[::-1]):
        ax.text(v + 0.1, i, v, va="center", fontsize=9)

    plt.show()
    bow_vectorizer = CountVectorizer()
    x_bow = bow_vectorizer.fit_transform(df["clean"])

    bow_df = pd.DataFrame(
        x_bow.toarray(),
        columns=bow_vectorizer.get_feature_names_out()
    )

    print("BoW Matrix Shape:", x_bow.shape)
    display(bow_df.head())
    tfidf_vectorizer = TfidfVectorizer()
    x_tfidf = tfidf_vectorizer.fit_transform(df["clean"])

    tfidf_df = pd.DataFrame(
        x_tfidf.toarray(),
        columns=tfidf_vectorizer.get_feature_names_out()
    )

    print("TF-IDF Matrix Shape:", x_tfidf.shape)
    display(tfidf_df.head())

    binary_vectorizer = CountVectorizer(binary=True)
    x_binary = binary_vectorizer.fit_transform(df["clean"])

    print("Binary Matrix Shape:", x_binary.shape)
    print("\nSentiment Distribution:")
    print(df["sentiment"].value_counts())
    print("\nDocument Type:")
    print(df["type"].value_counts())

    assert df["sentiment"].isin(
        ["Positive", "Negative", "Neutral"]
    ).all()

    print("\nPreprocessing and vectorization completed!")
if __name__ == "__main__":
    main()
