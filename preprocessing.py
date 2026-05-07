import nltk
import string

from nltk.corpus import movie_reviews
from nltk.corpus import stopwords

nltk.download('movie_reviews')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))


def clean_words(words):

    cleaned = []

    for word in words:

        word = word.lower()

        if word not in stop_words and word not in string.punctuation:
            cleaned.append(word)

    return cleaned


def extract_features(words):

    words = clean_words(words)

    return {word: True for word in words}


def load_dataset():

    dataset = []

    # Reviews positivas
    for file_id in movie_reviews.fileids('pos'):

        words = movie_reviews.words(file_id)

        dataset.append(
            (extract_features(words), 'positivo')
        )

    # Reviews negativas
    for file_id in movie_reviews.fileids('neg'):

        words = movie_reviews.words(file_id)

        dataset.append(
            (extract_features(words), 'negativo')
        )

    return dataset