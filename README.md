# Fake News Detection (Jupyter Notebook)

Short project: a binary classifier (fake vs. real) built as a Jupyter notebook using TensorFlow/Keras. The notebook reads two CSV files (fake and real news), preprocesses text, tokenizes and pads sequences, trains an Embedding → LSTM model, and evaluates results with training plots and a confusion matrix.

## Repository layout
- Untitled.ipynb — main notebook (contains all data loading, preprocessing, model training and evaluation)
- fake.csv — dataset of fake news articles
- true.csv — dataset of real news articles
- README.md — this file

Install required packages:
```bash
pip install pandas numpy matplotlib scikit-learn tensorflow
```

## How to run
1. Place `fake.csv` and `true.csv` in the same folder as `Untitled.ipynb`.
2. Open the notebook in Jupyter or VS Code.
3. Run cells top-to-bottom. Typical workflow:
   - Imports and dataset reads
   - Add label column (0 = fake, 1 = real) and concat
   - Clean text via `clean_text(...)`
   - Tokenize and pad sequences (MAX_WORDS=10000, MAX_LEN=200)
   - Train/test split and model training (Embedding → LSTM → Dropout → Dense)
   - Plot accuracy/loss and show confusion matrix

## Key parameters (in the notebook)
- MAX_WORDS = 10000
- MAX_LEN = 200
- EMBEDDING_DIM = 100
- LSTM units = 128
- Epochs = 15
- Batch size = 64
- Validation split during training = 0.2

## Notebook walkthrough
- Data ingestion: reads `fake.csv` and `true.csv`, drops unused columns (title, date, subject), and concatenates datasets.
- Preprocessing: basic cleaning (lowercase, remove non-letters, collapse whitespace), remove duplicates.
- Tokenization: Keras Tokenizer with OOV token; sequences padded/truncated to MAX_LEN.
- Model: Sequential model with Embedding, LSTM, Dropout, and final sigmoid output for binary classification.
- Evaluation: training/validation accuracy and loss plots; confusion matrix on test set.

