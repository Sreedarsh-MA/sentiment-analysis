import re

import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

for resource in ("stopwords", "wordnet", "omw-1.4"):
    nltk.download(resource, quiet=True)

# Seed set, small on purpose: this is a demo of the pipeline, not a real corpus.
DATA = {
    "text": [
        "I loved this movie, it was fantastic!",
        "Absolutely wonderful experience",
        "The best film I have seen this year",
        "Truly a masterpiece",
        "Highly recommended",
        "I hated it, waste of time",
        "Worst movie ever",
        "Terrible acting and boring plot",
        "I did not like this film at all",
        "Awful and dull",
        "What a great film",
        "Loved every minute of it",
        "Brilliant and moving story",
        "Not good at all",
        "Boring and predictable, skip it",
        "I regret watching this",
        "Really enjoyed it, would watch again",
        "Such a disappointing sequel",
    ],
    "sentiment": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0],
}


def clean_text(text):
    text = re.sub(r"[^a-zA-Z\s]", "", text.lower())
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(words)


def main():
    df = pd.DataFrame(DATA)
    df["cleaned_text"] = df["text"].apply(clean_text)

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", MultinomialNB()),
        ]
    )
    pipeline.fit(df["cleaned_text"], df["sentiment"])

    joblib.dump(pipeline, "sentiment_model.pkl")
    print(f"Trained on {len(df)} examples, saved to sentiment_model.pkl")


if __name__ == "__main__":
    main()
