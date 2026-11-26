# sentiment-analysis

A small Streamlit app that labels a sentence positive or negative. Built to practice the whole scikit-learn text pipeline end to end: cleaning, vectorizing, training, then serving the model.

## How it works

`train_model.py` runs the text through NLTK (lowercase, strip punctuation and digits, remove stopwords, lemmatize), fits a `TfidfVectorizer` + `MultinomialNB` pipeline, and saves it to `sentiment_model.pkl`. `app.py` loads that file and calls the same `clean_text` function before predicting, so the app sees exactly the input format the model was trained on.

The training set is 18 hand-written sentences. That keeps the repo self-contained and runnable offline, but it also means the vocabulary is tiny — words that never appear in those sentences get ignored, and confidence scores near 50% are noise.

## Run it

```bash
pip install -r requirements.txt
python train_model.py        # writes sentiment_model.pkl
streamlit run app.py
```

The first run downloads NLTK's `stopwords`, `wordnet` and `omw-1.4` corpora.

## Notes

- The model file is gitignored; regenerate it with `train_model.py`.
- `predict_proba` gives two numbers (negative, positive) in class order, so `max()` is the confidence of the predicted label.

## Next step

Swap the seed list for a real dataset (IMDb reviews or similar) and add a held-out split so accuracy means something. The pipeline code does not change, only the data loading.
