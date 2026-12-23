
# Smart MCQ Solver — AI-Powered Multiple-Choice Question Ranking

[![Python](https://img.shields.io/badge/Python-3-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)](https://huggingface.co/docs/transformers/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF)](https://www.kaggle.com/)
[![Gradio](https://img.shields.io/badge/Gradio-Deployment-orange)](https://huggingface.co/spaces/AbhisFace/smart_mcq_solver_space)

An end-to-end Natural Language Processing (NLP) system designed to solve five-option multiple-choice questions by ranking answer candidates and returning the three most likely answers using deep learning, pretrained language models and ensemble learning.

Developed as part of the **Deep Learning and Generative AI Project, IIT Madras BS in Data Science, Term 2, 2026**.

**[Live Deployment](https://huggingface.co/spaces/AbhisFace/smart_mcq_solver_space) | [Project Notebook](DL-23F2004693-notebook-t22026.ipynb)**

---

## Project Overview

The Smart MCQ Solver approaches question answering as a multiple-choice classification and ranking problem instead of free-text generation.

For each question, the system scores five candidate answers (A–E), ranks them and returns the top three predictions in the required competition format.

The project covers the complete deep learning lifecycle:

- Exploratory Data Analysis and text preprocessing
- Text tokenization and input representation
- Custom neural network development
- Transformer fine-tuning
- Large Language Model experimentation
- Group-aware validation
- Hyperparameter optimization
- Model ensembling
- MAP@3 performance evaluation
- Interactive model deployment

---

## Project Results

| Model / Experiment | Evaluation Metric | Validation Result |
|---|---|---:|
| Qwen2.5-7B-Instruct | Accuracy | 88.4% |
| Qwen2.5-7B-Instruct | MAP@3 | 0.93 |
| Weighted Ensemble | MAP@3 | **0.98** |

The validation-tuned ensemble achieved a reported MAP@3 score of 0.98.

These results represent internal validation experiments rather than independently verified Kaggle leaderboard scores.

---

## Dataset and Task

Each example consists of a question, five candidate answers and the corresponding correct option for labelled training data.

| Field | Description |
|---|---|
| Prompt | Multiple-choice question |
| A | First answer option |
| B | Second answer option |
| C | Third answer option |
| D | Fourth answer option |
| E | Fifth answer option |
| Answer | Correct option |
| Prediction | Top three ranked answer choices |

### Example Prediction

```text
Question + Five Answer Options
              ↓
        Trained Model
              ↓

A: 0.08
B: 0.12
C: 0.64
D: 0.10
E: 0.06

              ↓
Top-3 Prediction: C B D
```

---

## System Architecture

```mermaid
flowchart TD
    A[Question and five answer options] --> B[Text preprocessing and tokenization]
    B --> C[BiLSTM baseline]
    B --> D[Fine-tuned DeBERTa-v3]
    B --> E[Qwen2.5-7B-Instruct]
    C --> F[Option scores]
    D --> F
    E --> F
    F --> G[Score normalization]
    G --> H[Validation-tuned ensemble]
    H --> I[Rank five options]
    I --> J[Top-3 predicted answers]
    I --> K[Kaggle submission]
```

---

## Models Implemented

Three different deep learning approaches were implemented and evaluated.

### 1. Bidirectional LSTM — Built from Scratch

A custom Bidirectional Long Short-Term Memory network was trained as a baseline to learn contextual relationships between questions and answer choices.

- Sequential text representation
- Bidirectional contextual learning
- Question and answer relationship modelling
- Custom neural network architecture
- Multiple-choice classification

This architecture provides a baseline for comparing the performance of pretrained transformer models.

### 2. DeBERTa-v3 — Transformer Fine-Tuning

The main transformer approach uses a pretrained DeBERTa-v3 model fine-tuned for multiple-choice classification.

Each question is paired with its five answer options and processed through the transformer to generate option-specific logits.

- Transfer learning
- Contextual language understanding
- Disentangled attention mechanism
- Transformer-based feature extraction
- Softmax probability calculation
- Ranked answer prediction

```mermaid
flowchart TD
    A[Question and answer options] --> B[Tokenizer]
    B --> C[DeBERTa-v3]
    C --> D[Five logits]
    D --> E[Softmax]
    E --> F[Option probabilities]
    F --> G[Top-3 predictions]
```

### 3. Qwen2.5-7B-Instruct — Large Language Model

A pretrained instruction-tuned Qwen model was explored for scoring multiple-choice answer candidates.

- Instruction-following capabilities
- Pretrained language understanding
- Candidate answer scoring
- Context-aware predictions
- Complementary predictions for ensemble experiments

Qwen achieved a reported validation accuracy of 88.4% and a MAP@3 score of 0.93.

---

## Data Preprocessing

The preprocessing pipeline prepares textual inputs for custom neural networks and pretrained transformer architectures.

- Question and answer option extraction
- Question–option pair construction
- Text tokenization
- Vocabulary-based text representation
- Label encoding
- Preparation of model-specific inputs

### Validation Strategy

Group-aware splitting was used to reduce information leakage between similar or related questions.

Training and validation data were separated to evaluate model generalization and select the best ensemble configurations.

Model performance was compared using validation MAP@3.

---

## Ensemble Learning

Predictions from BiLSTM, DeBERTa-v3 and Qwen were converted into comparable scores and evaluated using different ensemble configurations.

The project explored:

- Weighted arithmetic averaging
- Weighted geometric averaging
- Probability normalization
- Validation-based ensemble weight selection
- Ranking optimization

### Weighted Ensemble

$$
P_{final} = w_1P_{BiLSTM} + w_2P_{DeBERTa} + w_3P_{Qwen}
$$

Where:

- P represents the normalized model prediction.
- w represents the corresponding non-negative model weight.
- The ensemble weights sum to one.

The final scores are ranked in descending order, and the three highest-scoring options are selected.

The best reported validation ensemble achieved **0.98 MAP@3**.

---

## Evaluation Metric — MAP@3

Mean Average Precision at 3 (MAP@3) evaluates how highly the correct answer is ranked among the first three predictions.

Since each question has one correct answer, its contribution is determined by the reciprocal rank of that answer within the top three predictions.

| Correct Answer Rank | Score |
|---|---:|
| Rank 1 | 1.00 |
| Rank 2 | 0.50 |
| Rank 3 | 0.3333 |
| Outside Top 3 | 0.00 |

### Mathematical Representation

$$
MAP@3 = \frac{1}{N}\sum_{i=1}^{N} AP@3_i
$$

Where N represents the total number of evaluated questions.

Unlike traditional top-1 accuracy, MAP@3 also rewards predictions in which the correct answer appears in the second or third position.

---

## Model Deployment

The project includes an interactive Gradio application deployed through Hugging Face Spaces.

### Live Application

**[Smart MCQ Solver — Hugging Face Spaces](https://huggingface.co/spaces/AbhisFace/smart_mcq_solver_space)**

### Application Features

- Enter a multiple-choice question.
- Provide five answer options.
- Automatically score candidate answers.
- Display the top three predicted answers.
- Display model confidence scores.
- Support GPU-enabled inference where available.

The deployed application uses trained DeBERTa weights, tokenizer files and model configuration. The hosted inference model is separate from the multi-model ensemble experiments conducted in the training notebooks.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Natural Language Processing | Hugging Face Transformers |
| Custom Architecture | Bidirectional LSTM |
| Transformer Model | DeBERTa-v3 |
| Large Language Model | Qwen2.5-7B-Instruct |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Evaluation | MAP@3, Accuracy |
| Training Platform | Kaggle |
| Deployment | Gradio, Hugging Face Spaces |
| Version Control | Git, GitHub |

---

## Repository Structure

```text
23F2004693-DL-23F2004693-notebook-t22026/
│
├── notebooks/
├── smart-mcq-solver-deployment_app/
├── data
├── scripts
│
├── DL-23F2004693-notebook-t22026.ipynb
├── notebook324462f742.ipynb
├── notebookce93f8954f.ipynb
├── 23f2004693_DG_T22026.pdf
├── Project Deployement
└── README.md
```

---

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/Abhishek-1124/23F2004693-DL-23F2004693-notebook-t22026.git

cd 23F2004693-DL-23F2004693-notebook-t22026
```

### Install Core Dependencies

```bash
pip install torch transformers pandas numpy scikit-learn gradio
```

### Training and Evaluation

1. Open the main project notebook in Kaggle or Jupyter.
2. Attach the required competition dataset.
3. Configure the dataset and pretrained model paths.
4. Enable GPU acceleration.
5. Execute the preprocessing and training cells.
6. Evaluate the models using validation MAP@3.
7. Optimize ensemble configurations.
8. Generate the top-three predictions for submission.

Additional dependencies may be required depending on the notebook configuration.

### Local Inference

Open the deployment application directory:

```bash
cd smart-mcq-solver-deployment_app
```

Restore the required trained model weights, tokenizer and model configuration files, then execute the Gradio application entry point.

Final trained weights must be obtained or reproduced separately if they are not included in the repository.

Alternatively, use the Hugging Face deployment for interactive inference without retraining.

---

## Key Technical Highlights

- End-to-end NLP and deep learning pipeline.
- Custom BiLSTM architecture development.
- Transformer-based multiple-choice classification.
- DeBERTa-v3 transfer learning and fine-tuning.
- Qwen2.5-7B-Instruct experimentation.
- Group-aware data validation.
- Multi-model ensemble optimization.
- Probability-based answer ranking.
- MAP@3-based performance evaluation.
- Interactive Gradio deployment.

---

## Limitations

- Model performance depends on the quality and diversity of training data.
- Large transformer models require significant GPU memory.
- Confidence scores may not represent calibrated probabilities.
- High validation scores require careful verification against data leakage and dataset shortcuts.
- The system does not guarantee correct answers for every question.

---

## Future Improvements

- Train on larger and more diverse MCQ datasets.
- Improve model confidence calibration.
- Explore stronger transformer architectures.
- Implement group-aware cross-validation.
- Optimize inference latency and memory consumption.
- Investigate quantization and efficient fine-tuning.
- Improve generalization to unseen question domains.

---

## References

- [DeBERTa: Decoding-enhanced BERT with Disentangled Attention](https://arxiv.org/abs/2006.03654)
- [DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training](https://arxiv.org/abs/2111.09543)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Gradio Documentation](https://www.gradio.app/docs)

---

## Author

**Abhishek Kumar**

BS in Data Science — Indian Institute of Technology Madras

Roll Number: 23F2004693

- GitHub: [Abhishek-1124](https://github.com/Abhishek-1124)
- Deployment: [Smart MCQ Solver](https://huggingface.co/spaces/AbhisFace/smart_mcq_solver_space)

---

Developed as part of the Deep Learning and Generative AI Project at IIT Madras.

