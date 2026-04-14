"""Download required NLTK resources for text preprocessing and sentiment."""

import nltk


def main() -> int:
    resources = ["stopwords", "wordnet", "omw-1.4", "vader_lexicon"]
    for name in resources:
        nltk.download(name, quiet=False)
    print("NLTK resources downloaded successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
