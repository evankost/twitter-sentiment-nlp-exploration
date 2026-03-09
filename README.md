# Twitter Sentiment Analysis: A Comparative Study

This repository explores and evaluates multiple Natural Language Processing (NLP) paradigms for binary sentiment classification of Twitter data. The project systematically progresses from traditional machine learning baselines to custom deep learning architectures, building up to the fine-tuning of large pre-trained Transformer models.

The primary goal of this project is to classify tweets into **Positive** or **Negative** sentiment while handling the inherent noise, informal structure, and multilingual edge cases typical of social media text.

## Repository Structure

The project is divided into four autonomous Jupyter Notebooks, each representing a distinct modeling approach:

### 1. Baseline: TF-IDF & Logistic Regression

This notebook establishes a robust machine learning baseline.

* **Feature Engineering:** Utilizes a hybrid TF-IDF vectorization strategy combining word-level binary n-grams and character-level n-grams to capture both discrete vocabulary and stylistic typing (e.g., elongated words, slang).
* **Optimization:** Employs Grid Search and Bayesian Optimization to fine-tune the regularization parameter (`C`) and solver.
* **Performance:** Achieves highly competitive baseline metrics efficiently.

### 2. Deep Learning: Word2Vec & Neural Networks

This notebook introduces dense semantic representations and custom deep learning via PyTorch.

* **Embeddings:** Trains task-specific Word2Vec models (CBOW and Skip-gram) to capture domain-specific semantic relationships.
* **Architecture:** Implements a custom Feedforward Neural Network (FFN) with a trainable embedding layer, masked average pooling (to handle variable-length sequences while ignoring padding), batch normalization, and dropout.
* **Optimization:** Explores network depth, learning rates, and embedding hyperparameters to maximize classification accuracy.

### 3. Transformers: Fine-Tuning BERT

This notebook leverages bidirectional contextual understanding using Hugging Face's `bert-base-uncased`.

* **Preprocessing:** Uses a streamlined, language-agnostic preprocessing pipeline tailored for subword tokenization (WordPiece).
* **Training Strategy:** Implements a **Gradual Unfreezing** strategy—starting with a frozen encoder and progressively unfreezing layers from top to bottom—to stabilize training and prevent catastrophic forgetting.
* **Performance:** Delivers the highest overall accuracy and AUC, demonstrating the power of deep contextualized representations.

### 4. Efficient Transformers: Fine-Tuning DistilBERT

This notebook explores the trade-off between computational efficiency and model performance using `distilbert-base-uncased`.

* **Training Strategy:** Implements a **Gradual Freezing** strategy—progressively freezing lower layers during training to retain foundational linguistic knowledge while allowing higher layers to adapt to the sentiment task.
* **Performance:** Achieves near-BERT performance but requires significantly less training time and computational overhead.

---

## Data Preprocessing Pipeline

Given the noisy nature of Twitter data, a specialized preprocessing pipeline was developed to normalize text without destroying the emotional signals required for sentiment analysis:

* **Entity Anonymization:** Replaces sensitive or noisy elements (names, emails, phone numbers, addresses, `@user` mentions) with standard `<TOKEN>` placeholders.
* **Noise Removal:** Strips HTML artifacts, URLs, and redundant special characters.
* **Laughter Normalization:** Standardizes varied laughter chains (e.g., "hahaha") into discrete tokens to retain expressive tone.
* **Sentiment Preservation:** Lightweight techniques such as negation tagging (`neg_`) and positive word emphasis (`pos_`) were tested. Techniques like aggressive stopword removal and strict lemmatization were intentionally excluded, as experiments showed they stripped vital context from the compact tweets.

---

## Evaluation & Metrics

Model performance across all notebooks is rigorously evaluated using:

* **Accuracy & Classification Reports:** Precision, Recall, and F1-scores to ensure balanced performance across both positive and negative classes.
* **Confusion Matrices:** Normalized visualizations to track class-specific misclassification rates.
* **ROC-AUC:** Receiver Operating Characteristic curves to assess the models' discriminatory power across various decision thresholds.

Extensive hyperparameter tuning, learning curve analysis, and validation curve visualizations are included in the notebooks to justify architectural choices and mitigate underfitting/overfitting.

---

## References

1. Jurafsky, D., & Martin, J. H. (2025). [*Speech and Language Processing* (4th Draft Ed.)](https://web.stanford.edu/~jurafsky/slp3/). Pearson.
2. Hastie, T., et al. (2009). [*The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd Ed.)](https://hastie.su.domains/ElemStatLearn/).
3. Goodfellow, I., et al. (2016). [*Deep Learning*](https://www.deeplearningbook.org/). MIT Press.
4. Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
5. Devlin, J., et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
6. Sanh, V., et al. (2019). [DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108).
7. PyTorch Team. (2024). [*PyTorch Documentation*](https://pytorch.org/docs/stable/index.html). Meta AI.
8. Scikit-learn developers. (2024). [*scikit-learn Documentation*](https://scikit-learn.org/stable/).

---

## License

This project is licensed under the MIT License.
