import pandas as pd
import numpy as np
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Download necessary NLTK data
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

def clean_text(text):
    # 1. Lowercase and remove special characters/numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    # 2. Tokenization and Stopword Removal
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    # 3. Lemmatization (Reduce words to base form)
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(w) for w in words]
    return ' '.join(words)

# Professional Dataset (Expanded for better learning)
data = {
    'text': [
        'I loved this movie, it was fantastic!', 'Absolutely wonderful experience',
        'The best film I have seen this year', 'Truly a masterpiece', 'Highly recommended',
        'I hated it, waste of time', 'Worst movie ever',
        'Terrible acting and boring plot', 'I did not like this film at all', 'Awful and dull'
    ],
    'sentiment': [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
}

df = pd.DataFrame(data)
df['cleaned_text'] = df['text'].apply(clean_text)

# Pipeline: TF-IDF Vectorizer + Multinomial Naive Bayes
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', MultinomialNB())
])

# Train
pipeline.fit(df['cleaned_text'], df['sentiment'])

# Save
joblib.dump(pipeline, 'sentiment_model.pkl')
print("Professional Model trained with NLTK preprocessing and saved!")
