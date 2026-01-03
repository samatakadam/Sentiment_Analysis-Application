"""
Sentiment Analysis with Simple RNN
----------------------------------
A toy example of sentiment classification using TensorFlow/Keras.
The model is trained on a small dataset of positive/negative sentences
and can predict sentiment for new inputs interactively.

Author: Samata Kadam
"""

import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense


def prepare_dataset():
    """
    Prepare the training dataset and labels.

    Returns:
        sentences (list[str]): Training sentences.
        labels (list[int]): Binary sentiment labels (1=positive, 0=negative).
    """
    sentences = [
        "I love this movie",
        "This film was great",
        "What a fantastic experience",
        "I really enjoyed it",
        "Absolutely wonderful acting",
        "I hate this movie",
        "This film was terrible",
        "What a bad experience",
        "I really disliked it",
        "Absolutely horrible acting"
    ]
    labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    return sentences, labels


def build_and_train_model(sentences, labels, maxlen=6, epochs=60):
    """
    Build and train the RNN sentiment model.

    Args:
        sentences (list[str]): Training sentences.
        labels (list[int]): Sentiment labels.
        maxlen (int): Maximum sequence length for padding.
        epochs (int): Number of training epochs.

    Returns:
        model (keras.Model): Trained RNN model.
        tokenizer (Tokenizer): Fitted tokenizer.
        maxlen (int): Sequence length used for padding.
    """
    tokenizer = Tokenizer(num_words=None, oov_token="<OOV>")
    tokenizer.fit_on_texts(sentences)

    X = pad_sequences(tokenizer.texts_to_sequences(sentences), maxlen=maxlen)
    y = np.array(labels)

    vocab_size = len(tokenizer.word_index) + 1

    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=16),
        SimpleRNN(16, activation="tanh"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X, y, epochs=epochs, verbose=0)

    return model, tokenizer, maxlen


def predict_sentiment(model, tokenizer, maxlen, sentence):
    """
    Predict sentiment for a given sentence.

    Args:
        model (keras.Model): Trained RNN model.
        tokenizer (Tokenizer): Fitted tokenizer.
        maxlen (int): Sequence length used for padding.
        sentence (str): Input sentence.

    Returns:
        sentiment (str): "Positive" or "Negative".
        score (float): Prediction probability.
    """
    seq = tokenizer.texts_to_sequences([sentence.lower()])
    padded = pad_sequences(seq, maxlen=maxlen)
    pred = model.predict(padded, verbose=0)[0][0]
    sentiment = "Positive" if pred > 0.5 else "Negative"
    return sentiment, pred


def main():
    """
    Run interactive command-line interface for sentiment analysis.
    """
    sentences, labels = prepare_dataset()
    model, tokenizer, maxlen = build_and_train_model(sentences, labels)

    print("Sentiment Analysis Ready! Type a sentence (or 'quit' to exit).")

    while True:
        user_input = input("Enter a sentence: ")
        if user_input.lower() == "quit":
            print("Exiting sentiment analysis.")
            break
        sentiment, score = predict_sentiment(model, tokenizer, maxlen, user_input)
        print(f"Sentence: {user_input} -> Score: {score:.3f} -> Sentiment: {sentiment}")


if __name__ == "__main__":
    main()