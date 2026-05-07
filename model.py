from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy


def train_model(train_set):

    return NaiveBayesClassifier.train(train_set)


def evaluate(model, test_set):

    return accuracy(model, test_set)