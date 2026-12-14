# Book Genre Classification from Summaries

IT1244 (Artificial Intelligence: Technology and Impact) team project, National University of Singapore, Spring 2026.

**Question:** Can a book's genre be predicted from its summary alone?

The dataset has 4,657 book summaries across 10 genres: fantasy, science, crime, history, horror, thriller, psychology, romance, sports and travel. The text contained corrupted and non-English characters, so it needed substantial cleaning before modelling.

## My contribution

This was a four-person team project. I built the code pipeline end to end, covering data exploration, text preprocessing, all four feature extraction methods, model training and hyperparameter tuning, test-set evaluation and exporting the final model.

## Approach

1. **Preprocessing.** Lowercasing, removing punctuation and non-English characters, lemmatisation, and removing stop words and words appearing fewer than 4 times.
2. **Feature extraction.** Compared four text representations:
   - TF-IDF (with dimensionality reduction)
   - LDA topic distributions
   - TF-IDF and LDA combined
   - BERT `[CLS]` embeddings (768 dimensions, frozen pre-trained model)
3. **Models.** K-Nearest Neighbours and multinomial Logistic Regression, tuned with 5-fold cross-validation on macro F1 (k for KNN; regularisation strength and class weighting for Logistic Regression).
4. **Evaluation.** Macro-averaged F1 on a held-out test set, chosen over accuracy because the genres are imbalanced.

## Results (test set, after tuning)

| Features | Model | Accuracy | Recall | Macro F1 |
|---|---|---|---|---|
| LDA | KNN | 0.502 | 0.368 | 0.375 |
| LDA | Logistic Regression | 0.485 | 0.537 | 0.434 |
| TF-IDF | KNN | 0.569 | 0.469 | 0.485 |
| TF-IDF | Logistic Regression | 0.661 | 0.622 | 0.645 |
| TF-IDF + LDA | KNN | 0.609 | 0.539 | 0.537 |
| TF-IDF + LDA | Logistic Regression | 0.674 | 0.632 | 0.658 |
| BERT | KNN | 0.573 | 0.522 | 0.534 |
| **BERT** | **Logistic Regression** | **0.667** | **0.706** | **0.673** |

**Best model:** Logistic Regression on BERT embeddings (C = 1, balanced class weights), macro F1 = 0.673.

Logistic Regression beat KNN on every feature set, as KNN's distance comparisons work poorly in high-dimensional sparse spaces. BERT gained less than expected over TF-IDF, likely because the heavy preprocessing removed context that BERT relies on.

## Repository contents

| Path | What it is |
|---|---|
| `notebooks/genre_classification.ipynb` | Full pipeline: exploration, preprocessing, features, tuning, evaluation, export |
| `report/IT1244_project_report.pdf` | Project report with methods and full results |
| `docs/classifier_user_guide.pdf` | Step-by-step guide to running the exported classifier on new summaries |

## Running the notebook

1. Open `notebooks/genre_classification.ipynb` in Google Colab.
2. Upload the course-provided `data.csv` to the `/content` folder (the dataset is not included in this repository).
3. Set the runtime to a T4 GPU (Runtime → Change runtime type), as BERT is slow on CPU.
4. Run all cells.

The trained model and the standalone classifier script are stored [here](https://drive.google.com/drive/folders/1CB5mja7EChyY53QXRYTGS9pjAg4Yv_KK?usp=sharing). See the user guide for how to run them.

## Tools

Python, scikit-learn, Hugging Face Transformers (BERT), PyTorch, NLTK, NumPy, pandas, matplotlib, Google Colab

## Team

Emily Doucette, Xiaoye Jin, Poon Jung Yun Edson, Wong Ming Jinn
