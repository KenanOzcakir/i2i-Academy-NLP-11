# sentiment_analysis.py
# Sentiment Analysis on Text Reviews
# A simple NLP pipeline, start to finish:
#   load -> clean text -> TextBlob score -> label Positive/Negative/Neutral -> stats -> save.
# I build it one step at a time and save the results into the outputs/ folder,
# so I can actually see what happened and drop the files into my submission.

import os
import re
import string
import pandas as pd
from textblob import TextBlob

# I keep my important values in one place at the top so they're easy to change later.
# I renamed the Kaggle file to reviews.csv to keep the path simple (no spaces).
DATA_PATH = os.path.join("data", "reviews.csv")
RESULTS_PATH = os.path.join("outputs", "sentiment_results.csv")
SUMMARY_PATH = os.path.join("outputs", "sentiment_summary.txt")

# This is the column in the dataset that actually holds the written review.
# For the Women's Clothing E-Commerce dataset it is called "Review Text".
REVIEW_COLUMN = "Review Text"

# A small list of common English stop words (words that don't carry much meaning).
# I keep this list right here in the file so I don't have to download an extra
# stopword pack - it keeps the project simple and works offline.
STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "while", "is", "are", "was",
    "were", "be", "been", "being", "to", "of", "at", "by", "for", "with",
    "about", "into", "this", "that", "these", "those", "i", "you", "he", "she",
    "it", "we", "they", "them", "my", "your", "our", "so", "then", "there",
    "here", "on", "in", "out", "up", "down", "as", "from", "me", "his", "her",
    "its", "their", "am", "do", "does", "did", "have", "has", "had", "will",
}


def load_data(path):
    """I load the CSV file into a Pandas DataFrame and show some basic info."""
    # First I check the file actually exists, so I can give a clear message
    # instead of a scary error if the dataset hasn't been downloaded yet.
    if not os.path.exists(path):
        print("Could not find the dataset at:", path)
        print("Please download it and place it in the data/ folder (see README).")
        return None

    # This dataset has an extra unnamed index column at the start, so I use
    # index_col=0 to treat that as the row index instead of a real column.
    df = pd.read_csv(path, index_col=0)

    # A quick look at what I loaded so I can confirm the file is correct.
    print("      Loaded:", path)
    print("      Rows and columns:", df.shape)   # (number of rows, number of columns)

    # I show a couple of real reviews so I can see the text looks right.
    if REVIEW_COLUMN in df.columns:
        print(f"      Review column found: '{REVIEW_COLUMN}'")
    else:
        print(f"\n[!] I could not find a column named '{REVIEW_COLUMN}'.")
        print("    Columns in the file:", list(df.columns))
        print("    Update REVIEW_COLUMN at the top of the file to match.")

    return df


def clean_text(text, remove_stopwords=False):
    """I clean one review string so it's easier to analyse.

    The steps, and why I do each one:
      1. Handle missing values safely - some rows have no review at all (NaN).
      2. Lowercase everything so "Good" and "good" count as the same word.
      3. Remove punctuation, because marks like ! or . don't add sentiment by themselves.
      4. Remove extra spaces so the text stays tidy and consistent.
      5. (Optional) drop common stop words like "the", "and", "is".
    """
    # Step 1: some reviews are empty (NaN). I catch those with pd.isna and just
    # return an empty string so the rest of the code doesn't crash.
    if pd.isna(text):
        return ""

    # I make sure I'm actually working with a string, just in case.
    text = str(text)

    # Step 2: lowercase the whole thing.
    text = text.lower()

    # Step 3: remove punctuation. string.punctuation is the set !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
    # and str.maketrans("", "", string.punctuation) builds a rule that deletes them all.
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Step 4: collapse any run of whitespace into a single space, then trim the ends.
    # \s+ means "one or more spaces/tabs/newlines".
    text = re.sub(r"\s+", " ", text).strip()

    # Step 5 (optional): remove stop words. I leave this OFF by default for
    # sentiment, because small words like "not" can flip the meaning of a
    # sentence (e.g. "not good"). I keep the option here in case I want it.
    if remove_stopwords:
        words = text.split()
        words = [w for w in words if w not in STOP_WORDS]
        text = " ".join(words)

    return text


def label_sentiment(score):
    """I turn a polarity score into a simple Positive / Negative / Neutral label."""
    # I use a small buffer of 0.05 around zero, so reviews that are only barely
    # positive or negative get called "Neutral" instead. That feels safer to me.
    if score > 0.05:
        return "Positive"
    elif score < -0.05:
        return "Negative"
    else:
        return "Neutral"


def analyze_sentiment(df):
    """I clean each review, score it with TextBlob, and add a sentiment label."""
    # I drop rows that have no review text at all - I can't score an empty review,
    # and keeping them would just inflate the "Neutral" count with blanks.
    df = df.dropna(subset=[REVIEW_COLUMN]).copy()

    # I clean every review with the function above and keep the result in a new
    # column, so the original text stays untouched.
    df["cleaned_review"] = df[REVIEW_COLUMN].apply(clean_text)

    # TextBlob gives a "polarity" score between -1.0 and +1.0:
    #   -1.0 = very negative, 0.0 = neutral, +1.0 = very positive.
    # I run it on the cleaned text so every review is scored the same way.
    df["sentiment_score"] = df["cleaned_review"].apply(
        lambda t: TextBlob(t).sentiment.polarity
    )

    # I turn each numeric score into an easy-to-read label.
    df["sentiment_label"] = df["sentiment_score"].apply(label_sentiment)

    return df


def build_summary_text(df):
    """I build the sentiment statistics as one text block.

    I return a string instead of just printing, so the exact same summary can be
    both shown in the terminal AND written to the summary file - no duplicated code.
    """
    total = len(df)

    # value_counts() counts how many rows have each label.
    counts = df["sentiment_label"].value_counts()

    # .get(label, 0) means "0 if that label never appears", so it can't crash.
    positive = counts.get("Positive", 0)
    negative = counts.get("Negative", 0)
    neutral = counts.get("Neutral", 0)

    lines = [
        "========================================",
        "  SENTIMENT STATISTICS",
        "========================================",
        "  Dataset       : Women's Clothing E-Commerce Reviews",
        f"  Total reviews : {total}",
        f"  Positive      : {positive}  ({positive / total * 100:.1f}%)",
        f"  Negative      : {negative}  ({negative / total * 100:.1f}%)",
        f"  Neutral       : {neutral}  ({neutral / total * 100:.1f}%)",
        "========================================",
    ]
    return "\n".join(lines)


def save_outputs(df, summary_text):
    """I save the processed dataset (CSV) and the statistics summary (txt) into outputs/."""
    # I make sure the outputs folder exists before I try to save anything into it.
    os.makedirs("outputs", exist_ok=True)

    # I save the full table: the original columns plus my new sentiment columns.
    df.to_csv(RESULTS_PATH, index=False)
    print("      Saved results to:", RESULTS_PATH)

    # I also save the summary text, so the stats can be read without running the code.
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write(summary_text + "\n")
    print("      Saved summary to:", SUMMARY_PATH)


def main():
    # Step 1: Load the dataset.
    print("[1/5] Loading the review dataset...")
    df = load_data(DATA_PATH)
    if df is None:
        return

    # Step 2: Quick cleaning preview, so I can see the cleaning actually works.
    print("\n[2/5] Cleaning preview (before -> after)...")
    for review in df[REVIEW_COLUMN].dropna().head(3):
        print("      BEFORE:", review[:80])
        print("      AFTER :", clean_text(review)[:80])

    # Step 3: Clean every review and run the TextBlob sentiment analysis.
    print("\n[3/5] Running sentiment analysis with TextBlob (this can take a few seconds)...")
    df = analyze_sentiment(df)
    print(f"      Scored {len(df)} reviews.")

    # Step 4: Show a few results, so I can sanity-check the labels by eye.
    # I shorten the review text to ~60 characters so the table stays readable.
    print("\n[4/5] Sample results (first 5)...")
    preview = df.head(5).copy()
    preview["review_preview"] = preview[REVIEW_COLUMN].str.slice(0, 60) + "..."
    print(preview[["review_preview", "sentiment_score", "sentiment_label"]].to_string(index=False))

    # Step 5: Save the processed dataset and the summary into outputs/.
    print("\n[5/5] Saving the results into outputs/...")
    summary_text = build_summary_text(df)
    save_outputs(df, summary_text)

    # I print the final statistics in a big, obvious banner so it's clear in the demo.
    print("\n" + summary_text)


if __name__ == "__main__":
    main()
