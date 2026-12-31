# 📱 Smartphone Addiction Checker [Live Link](https://smartphone-addiction-checker.onrender.com)

<!-- ADD YOUR IMAGE HERE -->

A web app that turns 12 everyday phone habits into an addiction risk score from 0 to 100%, shows which habits moved the score, creates a PDF report, and lets you talk through the result with an AI wellbeing chatbot.

**Built with:** Python 3.12, FastAPI, XGBoost, scikit-learn, pandas, Docker and Render

## Project in numbers

| | |
|---|---|
| Machine learning models | **2**, one for adults and one for teenagers |
| Training data | **691,369** adult records and **3,000** teen records |
| Adult model accuracy | **85.8%** on 69,137 unseen people |
| Adult model ROC AUC | **0.933** |
| Accuracy of the final score shown in the app | **84.8%** on 20,000 unseen people |
| Teen model average error | **0.54** levels on a 1 to 10 scale, on 600 unseen records |
| Common-sense rule checks | **3,960** passed, **0** failed |

## Two models for different age groups

Adults and teenagers use their phones differently, so each group has its own model.

| | Adult model | Teen model |
|---|---|---|
| Files | `rule_model.py`, `rule_model.pkl` | `teen_model.py`, `teen_model.pkl` |
| Training data | 691,369 records, ages 18 to 35 | 3,000 records, ages 13 to 19 |
| Data source | [Kaggle Playground Series S6E8](https://www.kaggle.com/competitions/playground-series-s6e8) | [Kaggle teen phone addiction dataset](https://www.kaggle.com/datasets/sumedh1507/teen-phone-addiction) |
| Algorithm | XGBoost classifier, 454 trees | XGBoost regressor, 300 trees |
| Inputs used | 11 | 5 |
| Predicts | Addicted or not addicted | Addiction level from 1 to 10 |

The app chooses the model from the person's age. The change is gradual, to avoid a sudden drop in the score at 18.

| Age | Teen model | Adult model |
|---|---|---|
| 15 and under | 100% | 0% |
| 16 | 67% | 33% |
| 17 | 33% | 67% |
| 18 and over, or age left blank | 0% | 100% |

A teenager's score is never lower than the adult score for the same answers.

### How the final score is made

1. **Model prediction:** the adult or teen model reads the answers. Predictions are averaged over screen times up to 2 hours either side, to reduce sudden jumps in the score.
2. **Habit score:** 8 habit scales, such as screen time, sleep and social media, are combined using fixed weights.
3. **Blend:** adults get 70% model and 30% habit score. Teenagers get 50% of each.
4. **Age adjustment:** younger people score slightly higher for the same habits.

A score of **50% or more** is shown as "Addicted".

### Common-sense rules

Both models are trained with monotonic constraints, so a worse habit cannot lower the risk. For example, more gaming or less sleep never reduces the score. I checked the final score with 3,960 one-step changes across 10 inputs, and it never fell when a habit got worse or the age got lower.

## Model performance

All results below are on data the models did not see during training.

### Adult model

| Metric | Adult model alone | Final score in the app |
|---|---|---|
| People tested | 69,137 | 20,000 |
| Accuracy | **85.8%** | **84.8%** |
| ROC AUC | **0.933** | **0.923** |
| Precision | 90.0% | 89.3% |
| Recall (addicted people found) | 90.0% | 89.2% |
| F1 score | 0.900 | 0.892 |
| Non-addicted people wrongly called addicted | 24.5% | 25.9% |

For comparison, always answering "addicted" would be right 70.9% of the time in the 69,137-person test.

Confusion matrix for the final score, on 20,000 people:

| | Predicted not addicted | Predicted addicted |
|---|---|---|
| **Actually not addicted** | 4,347 | 1,519 |
| **Actually addicted** | 1,522 | 12,612 |

### Teen model

Trained on 2,400 records and tested on 600.

| Metric | Result |
|---|---|
| Average error | **0.54** levels out of 10 |
| Average error when always guessing the middle value | 1.19 levels |
| Improvement over that guess | **55% lower error** |
| Predictions within 1 level | **80.3%** |
| Predictions within 2 levels | 98.7% |
| R² | 0.80 |

### Example scores

The same person with only age and daily screen time changed:

| Age | 7 h | 8 h | 9 h | 10 h | 12 h |
|---|---|---|---|---|---|
| 14 | 69.8% | 73.2% | 77.1% | 85.2% | 91.4% |
| 16 | 63.1% | 69.2% | 75.6% | 84.2% | 90.8% |
| 18 | 51.1% | 62.6% | 74.1% | 83.1% | 90.1% |
| 28 | 41.2% | 52.8% | 65.8% | 76.7% | 85.9% |

## PDF report

After a prediction, **Download PDF report** creates a one-page A4 report with:

- the risk score and the prediction, with the 50% line marked
- all 12 details entered, with skipped answers shown as "Left blank"
- up to 6 habits that moved the score most, in percentage points
- a breakdown of daily screen time into social media, gaming, work or study, and everything else
- the date and time it was created

To find what moved the score, the app replaces one answer at a time with a healthy value, such as 2 hours of screen time or 8 hours of sleep, and measures the change. The report is built in `report.py` with fpdf2.

## AI chatbot

The chatbot opens below the result and already knows the score, the answers and the habits that stand out, so nobody has to explain their situation again.

- **Personal advice:** it suggests small steps that fit the person's own numbers, in replies that are normally under 150 words.
- **Gets to a conclusion:** it asks at most 1 question, then gives a takeaway and 2 or 3 steps for the week.
- **Stays on topic:** it declines unrelated requests, such as writing code. It passed 14 out of 14 test chats, covering related questions, unrelated ones and attempts to get around the rule.
- **Safety:** it does not diagnose, it encourages under-18s to involve a trusted adult, and it points to professional or emergency help when needed.
- **3 ready-made questions:** "Why did I get this score?", "What should I change first?" and "Make me a 7-day plan".

It works with any one of 3 providers. If several keys are set, the first in this list is used.

| Provider | Key name | Default model |
|---|---|---|
| OpenRouter | `OPENROUTER_API_KEY` | `openrouter/free` |
| OpenAI | `OPENAI_API_KEY` | `gpt-6-luna` |
| Hugging Face | `HF_TOKEN` | `deepseek-ai/DeepSeek-V4.1-Flash` |

The score, answers and messages are sent to the chosen provider to write each reply.

## Inputs

| Group | Fields |
|---|---|
| About the person | Age, gender |
| Screen time (hours a day) | Daily, weekend, social media, gaming, work or study |
| Phone habits (per day) | Notifications, app opens |
| Wellbeing | Sleep, stress level, effect on studies or work |

Answers can be left blank, but at least one phone habit is needed. Gender is on the form but does not affect the score.

## Run it on your computer

You need Python 3.12.

```bash
git clone https://github.com/Prakharag1/Smartphone-addiction-checker.git
cd Smartphone-addiction-checker
python -m venv myenv
```

On Windows:

```bash
myenv\Scripts\python -m pip install -r requirements.txt
myenv\Scripts\python app.py
```

On macOS or Linux:

```bash
myenv/bin/python -m pip install -r requirements.txt
myenv/bin/python app.py
```

Then open http://127.0.0.1:8000.

For the chatbot, create a file named `.env` in the project folder with one key. Predictions and reports work without it.

```
OPENAI_API_KEY=your-key-here
```

### Run with Docker

```bash
docker build -t smartphone-checker .
docker run -p 8000:8000 --env-file .env smartphone-checker
```

Leave out `--env-file .env` if you have not made that file. The live app runs on Render from the same Dockerfile.

### Train the models again

Download the two datasets from the links above. Put `train.csv` and the teen file in the project folder, then run these with the Python in `myenv`:

```bash
python rule_model.py
python teen_model.py
```

Each script prints its test results and saves a new `.pkl` file.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/` | Opens the dashboard |
| POST | `/predict` | Returns the score, label and effect of each answer |
| POST | `/report` | Returns the PDF report |
| POST | `/chat` | Returns a chatbot reply |

FastAPI also creates interactive API docs at `/docs`.

## Project files

```
├── app.py                 FastAPI backend
├── score.py               Combines the models, habits and age into one score
├── rule_model.py / .pkl   Adult model
├── teen_model.py / .pkl   Teen model
├── smartphone_model.py    First notebook model, and the function that loads the models
├── chat.py                Chatbot
├── report.py              PDF report
├── templates/index.html   Dashboard page
├── requirements.txt       Python packages
├── start.bat              Starts the app on Windows
└── Dockerfile             Used by Render
```

## Limitations

- The teen dataset is computer-generated, so the teen results show how well the model learned that dataset, not how accurate it is for real teenagers.
- The adult data covers ages 18 to 35. Scores for people over 35 or under 13 are less certain.
- The higher score for younger people and the habit weights are design choices, not findings from the data.
- This is a learning project, not a medical diagnosis.
