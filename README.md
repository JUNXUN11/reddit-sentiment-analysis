# Sentiment Analysis on Mental Health-Related Text Using Deep Learning

## Overview
Traditional sentiment analysis algorithms frequently fail to capture the complex contextual nuances, implicit expressions and ambiguities mental health discussions on social media. This project addresses these challenges by developing, fine-tuning and evaluating two fundamentally distinct deep learning architectures:
1. **Bi-LSTM:** Sequential Bidirectional Long Short-Term Memory network utilizing frozen pre-trained Stanford GloVe embeddings.
2. **BERT:** Transformer-based Bidirectional Encoder Representations from Transformers model leveraging WordPiece tokenization.


## Dual-Track Preprocessing
* **Track A (Clean Text):** Lowercasing, noise removal and tokenization for the Bi-LSTM + GloVe model. 
* **Track B (Rich Text):** Retains punctuation, casing and emojis for the BERT WordPiece model

## Datasets 
* **Reddit Dataset (2026):** Datasets scraped using PRAW from subreddits  `mentalhealth`, `Anxiety`, `depression`, `bipolar`, and `SuicideWatch`.
* **Sentiment140 Dataset (2009):** A 1.6 million-tweet general benchmark dataset with binary sentiment classes and older platform syntax.

Performance was measured using accuracy, precision, recall, and weighted F1-scores. 


* **Language:** Python
* **Deep Learning Frameworks:** TensorFlow/Keras, Hugging Face Transformers
* **Machine Learning & NLP:** Scikit-learn, NLTK
* **Environment:** Google Colab (optimized for NVIDIA T4 GPUs)
