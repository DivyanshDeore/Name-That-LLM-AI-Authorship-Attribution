# Name That LLM - AI Authorship Attribution

## Project Overview

This project presents a Natural Language Processing (NLP) and machine learning solution developed for the Name That LLM competition hosted on Kaggle.

The primary objective is to identify which of 18 frontier Large Language Models (LLMs) generated a given text passage.

The solution combines text classification, TF-IDF vectorization, stylometric feature engineering, statistical learning, and supervised machine learning to identify distinctive writing patterns associated with different AI models.

Rather than distinguishing human-written text from AI-generated text, this project focuses on identifying the specific AI model responsible for generating a passage.

## Competition Details

- **Competition:** Name That LLM
- **Platform:** Kaggle
- **Domain:** Artificial Intelligence, Machine Learning and Natural Language Processing
- **Programming Language:** Python
- **Problem Type:** Multiclass Text Classification
- **Number of Target Classes:** 18
- **Number of AI Providers:** 6
- **Evaluation Metric:** Balanced Accuracy
- **Hidden Test Passages:** Approximately 4,000
- **Passage Length:** Approximately 40 to 250 words
- **Total Prize Pool:** $50,000
- **Submission Format:** Kaggle Code Notebook with Parquet Output

[Official Competition Link](https://www.kaggle.com/competitions/name-that-llm)

## Problem Statement

Modern Large Language Models generate text across a wide range of subjects, including mathematics, physics, computer science, biology, philosophy, and creative writing.

Although different AI models may produce responses to the same question, their writing styles can differ in terms of:

- Vocabulary selection.
- Sentence construction.
- Grammatical patterns.
- Punctuation usage.
- Formatting preferences.
- Word frequency.
- Sentence length.
- Common expressions.
- Writing structure.

These characteristics may provide statistical clues about the source of an AI-generated passage.

The competition challenges participants to develop a machine learning model capable of identifying the original authoring language model using only the provided text.

This task is known as AI authorship attribution.

## Target Language Models

The classification system identifies the following 18 language models from six AI providers.

| AI Provider | Model Name |
|---|---|
| OpenAI | gpt-5.5 |
| OpenAI | gpt-5.6-luna |
| OpenAI | gpt-5.6-sol |
| OpenAI | gpt-5.6-terra |
| OpenAI | gpt-6-astra |
| Google | gemini-3.1-pro-preview |
| Google | gemini-3.6-flash |
| Google | gemini-3.7-flash |
| Google | gemini-3.8-flash |
| Anthropic | claude-fable-5 |
| Anthropic | claude-opus-4-6 |
| Anthropic | claude-opus-4-8 |
| Anthropic | claude-opus-5 |
| Anthropic | claude-sonnet-5 |
| Qwen | qwen3.8-max |
| ZAI | glm-5.3 |
| ZAI | glm-5.3-flash |
| Moonshot AI | kimi-k3 |

Every prediction must match one of these exact model names.

## Project Objectives

The main objectives of this project are:

- Identify distinctive AI-generated writing patterns.
- Develop a supervised multiclass text classification system.
- Extract meaningful numerical features from textual data.
- Analyze stylistic differences between language models.
- Reduce prompt-related information leakage.
- Evaluate classification performance using balanced accuracy.
- Generate a valid competition submission automatically.
- Establish a reproducible baseline for AI authorship attribution.

## Solution Methodology

The proposed solution uses a classical machine learning pipeline combining three complementary feature extraction techniques with a Logistic Regression classifier.

### 1. Data Loading and Validation

The notebook automatically locates and loads the official competition dataset.

The dataset contains labeled training passages and unlabeled testing passages.

The initial validation process checks:

- Required dataset columns.
- Valid model labels.
- Unique identifiers.
- Availability of all 18 target classes.
- Training and testing data compatibility.

Only the text passage is used as a predictive input.

Identifiers and prompt IDs are not used as classification features.

### 2. Natural Language Processing

Natural Language Processing is a branch of Artificial Intelligence concerned with the computational analysis of human language.

In this project, NLP techniques are used to convert unstructured text into numerical representations that can be processed by a machine learning classifier.

The approach captures both vocabulary-based information and writing-style characteristics.

### 3. Character-Level N-Gram Feature Extraction

Character-level n-grams represent consecutive sequences of characters within a text passage.

For example, the word "model" contains the following character trigrams:

    mod
    ode
    del

Character-level features can capture:

- Spelling patterns.
- Capitalization.
- Punctuation.
- Formatting conventions.
- Repeated character sequences.
- Common word fragments.
- Writing-style characteristics.

The implemented character-level TF-IDF vectorizer uses the following configuration:

| Parameter | Configuration |
|---|---|
| Analyzer | Character |
| N-gram range | 2 to 5 |
| Maximum features | 80,000 |
| Minimum document frequency | 2 |
| Lowercase conversion | Disabled |
| Sublinear term frequency | Enabled |

Preserving capitalization allows the classifier to learn stylistic differences that may otherwise be lost during text preprocessing.

### 4. Word-Level N-Gram Feature Extraction

Word-level n-grams represent individual words or consecutive groups of words.

For example, consider the sentence:

    Artificial intelligence transforms technology.

Word unigrams include:

    artificial
    intelligence
    transforms
    technology

Word bigrams include:

    artificial intelligence
    intelligence transforms
    transforms technology

These features help identify recurring vocabulary, expressions, and sentence construction patterns.

The word-level TF-IDF vectorizer uses the following configuration:

| Parameter | Configuration |
|---|---|
| Analyzer | Word |
| N-gram range | 1 to 2 |
| Maximum features | 30,000 |
| Minimum document frequency | 2 |
| Lowercase conversion | Enabled |
| Sublinear term frequency | Enabled |

### 5. TF-IDF Vectorization

TF-IDF stands for Term Frequency-Inverse Document Frequency.

It is a statistical technique used to represent the importance of textual patterns within a collection of documents.

Term Frequency measures how frequently a particular term appears in a document.

Inverse Document Frequency reduces the importance of terms that appear frequently across many documents.

The simplified mathematical representation is:

    TF-IDF = Term Frequency x Inverse Document Frequency

The implementation uses sublinear term frequency weighting and L2 normalization.

This approach allows the classifier to identify potentially informative textual patterns while reducing the influence of extremely common words.

The TF-IDF vocabulary is learned from training data within each validation fold to reduce information leakage.

### 6. Stylometric Feature Engineering

Stylometry is the statistical analysis of writing style.

Different language models may exhibit different writing habits even when answering similar questions.

The project extracts numerical writing-style characteristics from each passage.

| Feature Category | Description |
|---|---|
| Word length | Average length of words |
| Vocabulary diversity | Fraction of distinct words |
| Sentence length | Average sentence length |
| Sentence variability | Variation in sentence lengths |
| Sentence frequency | Sentence count relative to word count |
| Capitalization | Proportion of uppercase characters |
| Numerical usage | Proportion of digit characters |
| Punctuation | Normalized punctuation frequencies |
| Formatting | Newline and formatting characteristics |
| Function words | Frequency of selected common words |

Examples of analyzed function words include:

- the
- and
- however
- because
- would

Punctuation frequencies are normalized relative to character count, while selected word frequencies are normalized relative to word count.

These normalized features help reduce excessive dependence on passage length.

The numerical style features are standardized using StandardScaler before being combined with the TF-IDF representations.

### 7. Feature Combination

The project combines three complementary feature groups using Scikit-learn's FeatureUnion.

| Feature Group | Assigned Weight |
|---|---|
| Character-level TF-IDF | 1.00 |
| Word-level TF-IDF | 0.65 |
| Stylometric features | 0.08 |

The character-level representation captures formatting and local textual patterns.

The word-level representation captures vocabulary and recurring expressions.

The stylometric representation captures statistical writing characteristics.

Combining these feature groups provides the classifier with multiple perspectives on the same text passage.

The assigned weights are baseline design choices and are not claimed to be globally optimal.

### 8. Logistic Regression Classification

Logistic Regression is a supervised machine learning algorithm used for classification.

Despite its name, Logistic Regression predicts categorical outcomes rather than continuous numerical values.

The implemented classifier learns relationships between extracted text features and the 18 possible language model labels.

The model uses the following configuration:

| Parameter | Configuration |
|---|---|
| Algorithm | Logistic Regression |
| Classification type | Multiclass |
| Regularization parameter C | 5.0 |
| Maximum iterations | 1,000 |
| Solver | lbfgs |
| Class weight | Balanced |
| Random seed | 42 |

Class-balanced weighting increases the relative importance of underrepresented classes during training.

This is particularly relevant because the competition evaluates every model class equally, regardless of the number of passages associated with that class.

### 9. Grouped Cross-Validation

Ordinary random cross-validation may produce misleading results when multiple AI models answer the same original prompt.

Responses to the same prompt may share vocabulary, terminology, and subject-specific patterns.

If these responses appear in both training and validation datasets, the classifier may learn prompt-related information rather than general authorship characteristics.

To reduce this problem, the project uses five-fold GroupKFold cross-validation.

The prompt_id column is used as the grouping variable.

All passages associated with the same prompt remain together within the same fold.

| Fold | Training Groups | Validation Group |
|---|---|---|
| 1 | 2, 3, 4, 5 | 1 |
| 2 | 1, 3, 4, 5 | 2 |
| 3 | 1, 2, 4, 5 | 3 |
| 4 | 1, 2, 3, 5 | 4 |
| 5 | 1, 2, 3, 4 | 5 |

The table illustrates the grouped validation procedure rather than actual prompt assignments.

This methodology provides a more meaningful estimate of performance on previously unseen prompts.

### 10. Final Model Training

After cross-validation, a fresh classification pipeline is trained using the complete labeled training dataset.

The final model:

- Learns character-level textual patterns.
- Learns word-level textual patterns.
- Extracts statistical writing-style features.
- Combines the numerical feature representations.
- Learns relationships between features and model labels.
- Predicts the authoring model for each test passage.

The predictions are converted into the exact submission format required by Kaggle.

## Project Architecture

    Official Competition Dataset
                |
                v
    Data Loading and Validation
                |
                v
    Text Feature Extraction
                |
                +----------------------------+
                |                            |
                v                            v
    Character-Level TF-IDF         Word-Level TF-IDF
                |                            |
                +-------------+--------------+
                              |
                              v
                 Stylometric Feature Extraction
                              |
                              v
                       Feature Combination
                              |
                              v
                  Logistic Regression Classifier
                              |
                              v
                  Five-Fold GroupKFold Validation
                              |
                              v
                    Balanced Accuracy Evaluation
                              |
                              v
                     Final Model Training
                              |
                              v
                     Hidden Text Classification
                              |
                              v
                    Submission File Validation
                              |
                              v
                       submission.parquet

## Technologies Used

- Python 3
- Artificial Intelligence
- Machine Learning
- Natural Language Processing
- Data Science
- Text Classification
- Statistical Learning
- Feature Engineering
- TF-IDF Vectorization
- Stylometric Analysis
- Logistic Regression
- Cross-Validation
- Kaggle Notebooks

### Python Libraries

| Library | Purpose |
|---|---|
| NumPy | Numerical computations |
| Pandas | Dataset loading and processing |
| Scikit-learn | Feature extraction, classification and evaluation |
| re | Regular expression-based text analysis |
| Pathlib | File and directory management |
| PyArrow or compatible Parquet engine | Parquet file generation |

The implementation does not require external AI APIs, paid language model services, or GPU acceleration.

## Dataset

The official dataset is provided through the Kaggle competition.

### Dataset Files

| File | Description |
|---|---|
| train.csv | Labeled AI-generated text passages |
| test.csv | Unlabeled passages requiring model predictions |

### Dataset Columns

| Column | Description |
|---|---|
| id | Unique passage identifier |
| prompt_id | Identifier used to group responses to the same prompt |
| text | AI-generated text passage |
| model | Original authoring language model |

The model column is the supervised learning target in the training dataset.

The text column is the only predictive input used by the classifier.

The prompt_id column is used for grouped validation, while the id column is retained for submission matching.

[Access Competition Dataset](https://www.kaggle.com/competitions/name-that-llm/data)

The official competition data should be obtained directly from Kaggle and used according to its data-access and redistribution rules.

## Evaluation Metric

The competition evaluates submissions using Balanced Accuracy.

Balanced Accuracy calculates the average recall across all target classes.

Unlike ordinary accuracy, it gives equal importance to every language model, even when the dataset contains unequal numbers of examples from different models.

### Recall Formula

    Recall = True Positives / (True Positives + False Negatives)

### Balanced Accuracy Formula

    Balanced Accuracy = Sum of Individual Class Recalls / Number of Classes

For this competition:

    Balanced Accuracy = Sum of Recall Values Across 18 Models / 18

### Mathematical Example

Consider a simplified classification problem involving three AI models.

| Model | Recall |
|---|---|
| Model A | 80% |
| Model B | 60% |
| Model C | 40% |

The balanced accuracy is:

    Balanced Accuracy = (0.80 + 0.60 + 0.40) / 3

                      = 0.60

                      = 60%

This is an illustrative example and does not represent actual competition performance.

Uniform random guessing across 18 classes has an expected balanced accuracy of approximately 5.56%.

A higher balanced accuracy indicates better average classification performance across the target language models.

## Additional Evaluation Metrics

The notebook also generates a classification report containing:

- Precision.
- Recall.
- F1-score.
- Support.
- Macro-average performance.
- Weighted-average performance.

These metrics help identify which language models are easier or more difficult for the classifier to distinguish.

Local cross-validation results are not necessarily identical to the final Kaggle leaderboard score.

## Project Files

| File | Description |
|---|---|
| name_that_llm_baseline.ipynb | Complete machine learning implementation |
| submission.parquet | Competition submission generated during notebook execution |
| Name_That_LLM_Competition_Explained.pdf | Educational explanation of the competition and solution |
| README.md | Project documentation |

## Repository Structure

Suggested repository organization:

    Name-That-LLM-AI-Authorship-Attribution/
    |
    |-- notebooks/
    |   |-- name_that_llm_baseline.ipynb
    |
    |-- documentation/
    |   |-- Name_That_LLM_Competition_Explained.pdf
    |
    |-- README.md

The official competition dataset is not required to be included in the GitHub repository.

The submission.parquet file is generated automatically during Kaggle notebook execution.

## Notebook Implementation

The supplied notebook contains four executable Python code cells supported by Markdown explanations.

| Code Cell | Purpose |
|---|---|
| Cell 1 | Import libraries, load datasets and validate model labels |
| Cell 2 | Define feature extraction and classification pipeline |
| Cell 3 | Perform grouped cross-validation and evaluate performance |
| Cell 4 | Train the final model, predict test labels and generate submission.parquet |

The notebook is designed to provide a reproducible and understandable machine learning workflow.

## How to Run the Project

### Step 1: Join the Competition

Visit the official Name That LLM competition page on Kaggle.

Accept the competition rules before participating.

### Step 2: Import the Notebook

Import the following notebook into Kaggle:

    name_that_llm_baseline.ipynb

### Step 3: Attach the Dataset

Use the Add Input option in Kaggle Notebook and attach the official Name That LLM competition dataset.

### Step 4: Configure the Environment

Use the following notebook settings:

| Setting | Configuration |
|---|---|
| Language | Python |
| Accelerator | None (CPU) |
| Internet | Off |
| Environment | Default |
| Maximum permitted runtime | 9 hours |

GPU acceleration is not required for the current implementation.

### Step 5: Execute the Notebook

Select Run All to execute every code cell.

The notebook automatically performs:

- Dataset loading.
- Dataset validation.
- Character-level feature extraction.
- Word-level feature extraction.
- Stylometric feature extraction.
- Feature combination.
- Logistic Regression training.
- Five-fold grouped cross-validation.
- Balanced accuracy evaluation.
- Final model training.
- Test passage classification.
- Submission file generation.

### Step 6: Verify the Results

Inspect the printed cross-validation balanced accuracy and classification report.

Confirm that the notebook successfully generates the required Parquet output file.

### Step 7: Save the Notebook

Select Save Version followed by Save & Run All.

Wait until the saved notebook version completes successfully.

### Step 8: Submit the Notebook

Submit the completed saved notebook through the official competition submission interface.

[Submit Competition Solution](https://www.kaggle.com/competitions/name-that-llm/submit)

## Submission File Format

This competition requires a Parquet submission file named:

    submission.parquet

The generated file is saved in:

    /kaggle/working/submission.parquet

The file contains exactly two columns:

- id
- model

An illustrative representation of the submission is shown below.

| id | model |
|---|---|
| a1b2c3d4e5f6 | gpt-6-astra |
| b2c3d4e5f6a7 | claude-opus-5 |
| c3d4e5f6a7b8 | gemini-3.8-flash |

These rows are examples of the required format and are not actual model predictions.

The final submission must satisfy the following conditions:

- Every test ID appears exactly once.
- No duplicate IDs are permitted.
- No missing predictions are permitted.
- Every predicted label belongs to the 18 valid model names.
- The output file must be named submission.parquet.
- The output must contain the required id and model columns.

The notebook validates the generated submission and reads the saved Parquet file back to check consistency.

## Code Competition Requirements

Name That LLM is a Kaggle Code Competition.

The following requirements apply:

| Requirement | Specification |
|---|---|
| CPU notebook runtime | Maximum 9 hours |
| GPU notebook runtime | Maximum 9 hours |
| Internet access | Disabled |
| Submission method | Saved Kaggle Notebook |
| Output filename | submission.parquet |
| External data | Freely and publicly available resources permitted under competition rules |

During an interactive notebook session, the test dataset contains a single example row.

When the notebook is submitted for scoring, Kaggle reruns the code against the full hidden test dataset containing approximately 4,000 passages.

Therefore, the one-row interactive submission file should not be downloaded and submitted as a standalone prediction file.

The saved notebook itself must be submitted.

The current baseline uses only the official competition dataset and installed Python libraries.

## Key Features

- Multiclass AI-generated text classification.
- Identification of 18 frontier language models.
- Character-level TF-IDF vectorization.
- Word-level TF-IDF vectorization.
- Statistical writing-style analysis.
- Stylometric feature engineering.
- Weighted feature combination.
- Class-balanced Logistic Regression.
- Five-fold GroupKFold cross-validation.
- Prompt-related information leakage reduction.
- Balanced accuracy evaluation.
- Per-class classification reports.
- Automatic Parquet submission generation.
- Submission format validation.
- CPU-compatible implementation.
- Reproducible machine learning pipeline.
- No external AI API requirements.

## Practical Applications

AI authorship attribution has potential applications in several areas of artificial intelligence and data science.

### 1. AI Content Provenance

Investigating which AI model may have generated a particular text passage.

### 2. Synthetic Dataset Auditing

Analyzing the possible origins of AI-generated training data.

### 3. Benchmark Contamination Research

Investigating potential overlap between synthetic content and AI evaluation datasets.

### 4. AI Model Fingerprinting

Studying statistical writing characteristics associated with different language models.

### 5. Comparative Language Model Analysis

Understanding differences in vocabulary, formatting, sentence construction, and writing style across AI systems.

### 6. Responsible AI Research

Supporting research into transparency, traceability, and accountability in AI-generated content.

These applications are potential uses of authorship attribution techniques rather than independently verified capabilities of the current baseline.

## Learning Outcomes

This project provides practical experience in:

- Artificial Intelligence and Machine Learning.
- Natural Language Processing.
- Supervised learning.
- Multiclass classification.
- Text preprocessing.
- Feature extraction.
- Character and word n-grams.
- TF-IDF vectorization.
- Stylometric analysis.
- Statistical learning.
- Logistic Regression.
- Sparse numerical representations.
- Class imbalance handling.
- Cross-validation.
- Information leakage prevention.
- Model evaluation.
- Reproducible machine learning workflows.
- AI-generated content analysis.

## Testing and Results Status

The supplied notebook implements the complete feature extraction, classification, validation, and submission generation workflow.

The notebook reports:

- Grouped cross-validation balanced accuracy.
- Per-class precision.
- Per-class recall.
- Per-class F1-score.
- Classification support.
- Submission validation status.

Actual performance values must be obtained by executing the notebook against the official competition dataset.

No unverified accuracy scores, leaderboard rankings, or competition achievements are claimed in this repository.

## Project Limitations

The current implementation uses classical machine learning and statistical text features.

Although these techniques can identify useful writing patterns, AI-generated text authorship attribution remains a challenging problem.

Potential limitations include:

- Similar writing styles between closely related language models.
- Short text passages containing limited stylistic information.
- Differences in subject matter.
- Changes in language model behavior.
- Overlapping vocabulary and formatting patterns.
- Sensitivity to prompt instructions.
- Text editing and paraphrasing.
- Unequal class distributions.
- Changes in model versions.
- Limited ability to capture deeper semantic relationships.

The classifier learns statistical associations between text features and model labels.

A predicted label does not establish definitive proof of authorship.

## Future Improvements

Potential improvements to the project include:

- Linear Support Vector Machine classification.
- Naive Bayes text classification.
- Transformer-based text embeddings.
- BERT-based text classification.
- RoBERTa-based text classification.
- DeBERTa-based text classification.
- Advanced stylometric feature extraction.
- Additional punctuation and grammatical analysis.
- Hyperparameter optimization.
- Automated feature-weight optimization.
- Ensemble learning.
- Model stacking.
- Hierarchical provider-level classification.
- Probability calibration.
- Semantic feature extraction.
- Improved robustness to paraphrased text.
- Advanced prompt-independent validation.

These techniques represent potential future development and are not part of the current baseline implementation.

## Ethical and Responsible AI Considerations

AI authorship attribution systems should be used responsibly.

A statistical prediction about the source of a passage should not be treated as conclusive evidence of authorship, misconduct, or unauthorized AI usage.

The limitations of the classifier, uncertainty of predictions, and possibility of incorrect attribution must be considered before applying the system in real-world environments.

The project was developed with AI assistance for educational purposes and practical machine learning research.

All generated code, model predictions, and experimental findings should be independently reviewed before publication or real-world deployment.

## Acknowledgments

Special thanks to:

- Kaggle.
- Name That LLM competition organizers.
- Competition dataset contributors.
- OpenAI.
- Google.
- Anthropic.
- Qwen.
- ZAI.
- Moonshot AI.
- Open-source Python library developers.

The official dataset and competition evaluation framework are provided by the competition organizers.

## Competition Citation

Yao Yan, Martyna Plomecka, and Ashley Oldacre.

Name That LLM. Kaggle, 2026.

https://www.kaggle.com/competitions/name-that-llm

## Author

**Divyansh Deore**

Areas of Interest:

- Artificial Intelligence and Machine Learning
- Natural Language Processing
- Data Science
- Large Language Models
- Generative AI
- Quantum Computing
- Mathematical Computing
- Algorithmic Optimization
- Applied Statistical Research

## Conclusion

The Name That LLM project demonstrates how Natural Language Processing, statistical feature engineering, and supervised machine learning can be combined to investigate the authorship of AI-generated text.

By extracting character-level patterns, word-level patterns, and statistical writing-style characteristics, the proposed solution aims to distinguish between 18 frontier language models.

The use of class-balanced Logistic Regression and prompt-grouped cross-validation provides a reproducible baseline for evaluating AI authorship attribution.

This project serves as a practical application of Artificial Intelligence, Machine Learning, Natural Language Processing, and responsible AI research.

---

**Competition:** Name That LLM

**Platform:** Kaggle

**Project:** AI Authorship Attribution Using NLP and Machine Learning

**Developed by:** Divyansh Deore
