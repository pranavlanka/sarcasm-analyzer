# Sarcasm & Sentiment Analyzer

### A Three-Layer NLP Approach for Understanding Context, Sarcasm, and Sentiment

## Overview

The **Sarcasm & Sentiment Analyzer** is a Natural Language Processing (NLP) project designed to analyze text, identify sentiment, detect sarcasm, and interpret the intended meaning of statements using conversational context.

Traditional sentiment analysis systems primarily rely on positive and negative words, which can lead to incorrect predictions when dealing with sarcasm or irony.

For example:

**Input:** `Great, another exam! 😒`

A conventional sentiment analyzer may classify this statement as positive because of the word "Great". However, the actual intended sentiment is negative.

This project addresses this challenge through a three-layer analysis approach combining **Semantic Analysis, Pragmatic Analysis, and Discourse Analysis**.

## Features

- **Sentiment Analysis:** Classifies text into Positive, Negative, or Neutral categories.
- **Sarcasm Detection:** Identifies potential sarcasm using linguistic patterns and contextual indicators.
- **Contextual Understanding:** Uses previous conversational messages to interpret the intended meaning.
- **Sentiment Scoring:** Generates sentiment scores ranging from -1.0 to +1.0.
- **Sarcasm Confidence:** Calculates a sarcasm confidence score between 0.0 and 1.0.
- **Sarcasm Signal Identification:** Highlights specific words, phrases, emojis, and punctuation that indicate sarcasm.
- **Explainable Predictions:** Provides explanations and a breakdown of the analysis.
- **Interactive Web Interface:** Offers an easy-to-use interface built with Streamlit.

## System Architecture

The project implements a three-layer NLP pipeline.

### 1. Semantic Analysis

Identifies the literal sentiment of the input text using a predefined sentiment lexicon.

Key components:
- Positive and negative word identification.
- Weighted sentiment scoring.
- Negation detection.
- Intensifier detection.
- Surface sentiment classification.

### 2. Pragmatic Analysis

Identifies potential sarcasm by analyzing the relationship between literal expressions and their possible intended meanings.

Key components:
- Positive expressions associated with negative events.
- Sarcasm-related emojis.
- Complaint-starting phrases.
- Forced positivity patterns.
- Excessive punctuation.
- Capitalization patterns.
- Common sarcastic expressions such as "Oh great" and "Yeah right".

Each identified signal contributes to the overall sarcasm confidence score.

### 3. Discourse Analysis

Analyzes previous conversational messages to understand how context influences the current statement.

Key components:
- Identification of negative conversational triggers.
- Detection of positive conversational context.
- Context-based sentiment adjustment.
- Interpretation of potentially ironic statements.

### Final Sentiment Interpretation

The outputs from all three layers are combined to estimate the intended sentiment.

The final output includes:
- Surface Sentiment
- Surface Sentiment Score
- Sarcasm Detection
- Sarcasm Confidence
- Detected Sarcasm Signals
- Final Sentiment
- Final Sentiment Score
- Explanation of the Analysis

## Technologies Used

| Technology | Application |
|---|---|
| Python | Core implementation |
| Regular Expressions | Text and pattern identification |
| Dataclasses | Structured result representation |
| Streamlit | Interactive web application |
| HTML & CSS | User interface styling |

## Project Structure

```text
Sarcasm-Sentiment-Analyzer/
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Execution

### Prerequisites

- Python 3.9 or above
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/Sarcasm-Sentiment-Analyzer.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Sarcasm-Sentiment-Analyzer
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will automatically launch in your default web browser.

## Dependencies

The project primarily uses Python's built-in libraries along with Streamlit.

Create a `requirements.txt` file:

```text
streamlit
```

## Example Inputs

The following examples demonstrate different types of sentiment and sarcastic expressions.

| Input | Expected Interpretation |
|---|---|
| Great, another exam | Sarcastic / Negative |
| Oh wonderful, the server crashed again!! | Sarcastic / Negative |
| I love this product! It works perfectly. | Positive |
| Yeah right, totally loving this Monday traffic | Sarcastic / Negative |
| The movie was actually really good. | Positive |
| I had a terrible day, everything went wrong. | Negative |

*Note: These are illustrative examples. Actual predictions depend on the rules and signals detected by the implementation.*

## Applications

- Social Media Sentiment Analysis
- Customer Feedback Analysis
- Online Review Analysis
- Conversational AI Systems
- Opinion Mining
- Context-Aware Text Interpretation
- Emotion and Communication Analysis

## Limitations

- The current implementation uses predefined sentiment lexicons and rule-based detection.
- Sarcasm detection depends on predefined linguistic patterns and contextual indicators.
- Contextual analysis considers the immediately provided previous message.
- Complex sarcasm, cultural references, and implicit expressions may not always be detected accurately.
- Sarcasm confidence is a heuristic score and is not a statistically calibrated probability.

## Future Enhancements

- Integration of transformer-based NLP models such as BERT and RoBERTa.
- Machine learning-based sarcasm classification.
- Improved contextual understanding using multiple conversational turns.
- Multilingual sentiment and sarcasm detection.
- Integration of deep learning techniques.
- Evaluation using standard NLP benchmark datasets.


## License

This project is developed for educational and research purposes.
