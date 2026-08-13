import csv
import re


def tokenize(text):
    """
    Convert text into a list of words.
    """

    text = text.lower()

    words = re.findall(r"\b[a-z]+\b", text)

    return words


def build_vocabulary(messages):
    """
    Build a vocabulary containing every unique word.
    """

    vocabulary = set()

    for message in messages:
        words = tokenize(message)

        for word in words:
            vocabulary.add(word)

    return sorted(vocabulary)


def message_to_vector(message, vocabulary):
    """
    Convert a message into a numerical vector.

    Each position represents one word in the vocabulary.

    1 = word exists in message
    0 = word does not exist
    """

    words = tokenize(message)

    vector = []

    for word in vocabulary:
        if word in words:
            vector.append(1)
        else:
            vector.append(0)

    return vector


def load_data(filepath):
    """
    Load messages and labels from CSV.
    """

    messages = []
    labels = []

    with open(filepath, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            messages.append(row["message"])

            if row["label"] == "spam":
                labels.append(1)
            else:
                labels.append(0)

    return messages, labels


if __name__ == "__main__":

    messages, labels = load_data(
        "data/raw/spam.csv"
    )

    vocabulary = build_vocabulary(messages)

    print("Number of messages:", len(messages))

    print("Vocabulary size:", len(vocabulary))

    print("\nVocabulary:")
    print(vocabulary)

    print("\nFirst message:")
    print(messages[0])

    vector = message_to_vector(
        messages[0],
        vocabulary
    )

    print("\nVector:")
    print(vector)

    print("\nLabel:")
    print(labels[0])