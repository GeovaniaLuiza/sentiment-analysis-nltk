import random
import pickle
import nltk

from nltk.tokenize import word_tokenize

from preprocessing import load_dataset
from model import train_model, evaluate

# Downloads necessários
nltk.download('punkt')
nltk.download('punkt_tab')

# =========================
# 1. Carregar dataset
# =========================

print("Carregando dataset...")

dataset = load_dataset()

# Embaralhar dados
random.shuffle(dataset)

# =========================
# 2. Separar treino/teste
# =========================

train_size = int(len(dataset) * 0.8)

train_set = dataset[:train_size]
test_set = dataset[train_size:]

# =========================
# 3. Treinar modelo
# =========================

print("Treinando modelo...")

model = train_model(train_set)

# Salvar modelo
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Modelo salvo!")

# =========================
# 4. Avaliar modelo
# =========================

acc = evaluate(model, test_set)

print(f"\nAcurácia: {acc * 100:.2f}%")

print("\nPalavras mais informativas:\n")

model.show_most_informative_features(10)

# =========================
# 5. Classificação manual
# =========================

def extract_features_from_text(text):

    words = word_tokenize(text.lower())

    return {word: True for word in words}


def analisar_sentimento(frase):

    features = extract_features_from_text(frase)

    return model.classify(features)

# =========================
# 6. Testes
# =========================

print("\n===== TESTES =====\n")

frases = [
    "This movie is amazing",
    "I hated this film",
    "The acting was brilliant",
    "Worst movie ever",
    "It was not bad"
]

for frase in frases:

    resultado = analisar_sentimento(frase)

    print(f"{frase} --> {resultado}")