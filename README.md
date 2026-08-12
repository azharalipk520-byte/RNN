# IMDB Sentiment Classification using RNN (LSTM + Embeddings)

## Overview
This project applies a Recurrent Neural Network (LSTM) with an Embedding layer to classify IMDB movie reviews as positive or negative.

## Dataset
- `IMDB_Dataset.csv` — 50,000 labeled movie reviews (`review`, `sentiment`)

## Pipeline
1. **Text Cleaning** — remove HTML tags, punctuation, lowercase text
2. **Tokenization** — convert words to integers (vocab size: 10,000)
3. **Padding** — fix all sequences to length 200
4. **Embedding Layer** — learns 128-dim word vectors from the data
5. **LSTM Layer** — processes the sequence and captures context/word order
6. **Dense + Sigmoid** — outputs positive/negative probability

## How to Run
1. Open `IMDB_RNN_Sentiment_Classification.ipynb` in Jupyter or Google Colab
2. Place `IMDB_Dataset.csv` in the same directory (update the path in Step 1 if needed)
3. Run all cells in order (GPU runtime recommended in Colab)

## Results
- Test accuracy: ~85-88% (see notebook output after running)
- Training/validation accuracy & loss curves included in the notebook

## Files
- `IMDB_RNN_Sentiment_Classification.ipynb` — full notebook with code + explanations
- `IMDB_Dataset.csv` — dataset used
