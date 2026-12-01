# An Experimental Evaluation of Machine Learning Model Reliability Under Noisy Data

## Project Overview

This project explores how noise in input data affects the performance of machine learning models.

Three classification models were trained and tested using clean data. Noise was then introduced into the testing data to examine how their performance changed as the data became increasingly noisy.

The aim was to compare the models and understand which ones maintained their performance better under the noisy conditions tested.

## Dataset

The experiment uses the **Spambase dataset** from the UCI Machine Learning Repository.

- **Number of records:** 4,601
- **Input features:** 57 numerical features
- **Target:** Spam (1) or non-spam (0)
- **Source:** [UCI Spambase Dataset](https://archive.ics.uci.edu/dataset/94/spambase)

The dataset contains information about the frequency of certain words and characters in emails, as well as the length of consecutive capital-letter sequences. These features are used to distinguish spam emails from non-spam emails.

## Models Used

Three machine learning classification models were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest

## Experimental Approach

The dataset was divided into training and testing sets using an 80:20 split.

Before training, the input features were standardised using `StandardScaler`. The three models were trained on the clean training data and first evaluated on the clean testing data to obtain baseline results.

Next, Gaussian noise was added to copies of the standardised testing data at four different levels:

- 0.1
- 0.2
- 0.3
- 0.5

The already-trained models were then tested on these noisy versions without being retrained. The original target labels were kept unchanged.

The models were evaluated using four performance metrics:

- Accuracy
- Precision
- Recall
- F1-score

## Results and Findings

The results showed that all three models experienced a decline in performance as the noise level increased.

Logistic Regression maintained the most stable accuracy across the noise levels tested. Decision Tree experienced the greatest decline in accuracy, while Random Forest achieved the highest accuracy on clean testing data but was more affected as the noise increased.

Overall, the experiment showed that the three models responded differently to noise, with some maintaining their performance better than others.

## How to Run the Project

1. Download or clone the project repository.
2. Open the project in VS Code or another environment that supports Jupyter Notebook.
3. Create and activate a Python virtual environment.
4. Install the required libraries:

```bash
pip install -r requirements.txt
```

5. Open `notebooks/noisy_data_experiment.ipynb`.
6. Run the notebook cells in order.

## Limitations

This experiment has some limitations:

- **Dataset age:** The Spambase dataset is relatively old and may not fully represent modern spam emails.
- **Artificial noise:** The experiment used artificially generated Gaussian noise, which does not represent every type of noise that may occur in real-world data.
- **Limited models:** Only three machine learning models were evaluated.
- **Single experimental run:** The experiment used one train-test split and one noise realisation at each noise level. Repeating it with different random seeds could provide a more reliable picture of the results.

## Tools and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook
