# Sentiment Analysis on Text Reviews

A small, beginner-friendly NLP project where I take a CSV of English customer
reviews, clean the text, score each review with a pre-trained sentiment library,
and label every one as **Positive**, **Negative**, or **Neutral**. The final
statistics are printed straight to the terminal and saved into `outputs/`.

![Python](https://img.shields.io/badge/Python-3-blue)
![Pandas](https://img.shields.io/badge/Pandas-3.0-green)
![TextBlob](https://img.shields.io/badge/TextBlob-0.20-orange)

## Assignment Objective

Build a sentiment analysis module that:

1. Loads a CSV dataset of English text reviews.
2. Cleans the review text (lowercase, remove punctuation, tidy up spaces).
3. Scores each review with a pre-trained NLP library (TextBlob).
4. Labels every review as Positive, Negative, or Neutral.
5. Prints the final sentiment statistics and saves the results.

The goal is to keep the whole thing simple and easy to explain, using a plain
Pandas + TextBlob pipeline instead of anything heavy like deep learning.

## What It Does

The program runs through the pipeline one step at a time:

1. **Load** the review dataset with Pandas (with a clear error if the file is missing).
2. **Clean** each review – lowercase it, strip punctuation, and squash extra spaces.
3. **Handle missing values** – empty reviews are dropped so they don't skew the results.
4. **Score** – TextBlob gives each review a polarity score between `-1.0` and `+1.0`.
5. **Label** – I turn that score into Positive / Negative / Neutral with simple thresholds.
6. **Report** – I print the statistics and save the full results plus a summary file.

## Tech Stack

| Tool | Version | What I use it for |
|------|---------|-------------------|
| **Python** | 3 | The language the whole project is written in |
| **pandas** | 3.0 | Loading the CSV and working with the reviews as a table |
| **TextBlob** | 0.20 | Pre-trained NLP library that gives each review a sentiment score |
| **re** / **string** / **os** | built-in | Text cleaning (regex + punctuation) and handling file paths |

## Requirements

- Python 3
- The packages listed in `requirements.txt`:
  - `pandas`
  - `textblob`

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install the packages
pip install -r requirements.txt
```

> This project only uses TextBlob's `polarity` score, which works right away —
> I don't need to download any extra TextBlob/NLTK corpora for it to run.

## Dataset

**Women's Clothing E-Commerce Reviews** (a public dataset from Kaggle).

- About **23,000** English customer reviews of clothing items.
- The review text lives in the column named `Review Text`.
- I renamed the downloaded file to `reviews.csv` and put it in `data/`.
- Download page: <https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews>

## How to Run

Make sure `data/reviews.csv` is in place, then run:

```bash
python sentiment_analysis.py
```

(If I'm not using the activated venv, I can run it directly with
`.venv/bin/python sentiment_analysis.py`.)

## Expected Output

The terminal shows each step and finishes with a clear banner:

```
[1/5] Loading the review dataset...
...
[5/5] Saving the results into outputs/...

========================================
  SENTIMENT STATISTICS
========================================
  Dataset       : Women's Clothing E-Commerce Reviews
  Total reviews : 22641
  Positive      : 20210  (89.3%)
  Negative      : 746  (3.3%)
  Neutral       : 1685  (7.4%)
========================================
```

## Sentiment Labels

TextBlob returns a **polarity** score from `-1.0` (very negative) to `+1.0`
(very positive). I turn that number into a label with simple thresholds:

| Polarity score        | Label      |
|-----------------------|------------|
| greater than `0.05`   | Positive   |
| less than `-0.05`     | Negative   |
| between the two       | Neutral    |

The small `0.05` buffer around zero means reviews that are only *barely*
positive or negative are treated as Neutral, which feels safer.

## What Gets Saved in `outputs/`

Everything is saved so I can see what happened (and use it in my submission):

| File | What it shows |
|------|---------------|
| `sentiment_results.csv` | The full dataset plus my new `cleaned_review`, `sentiment_score`, and `sentiment_label` columns |
| `sentiment_summary.txt` | The statistics summary shown above |

## Notes on TextBlob Accuracy & Limitations

- TextBlob is a **rule/lexicon-based** tool. It's quick and easy to use, but it's
  not as accurate as modern machine-learning models.
- It can miss **sarcasm**, **slang**, and **context** (for example "not bad"
  can confuse it).
- This dataset is mostly happy customers, so the results lean heavily Positive
  (about 89%). That's expected for product reviews and isn't a bug.
- For higher accuracy I could switch to something like VADER (good for short,
  social-style text) or a transformer-based model — but TextBlob keeps this
  project simple, which was the goal.

## License

Released under the MIT License. Free to use for learning and reference.
