# Inner Speech EEG: four-direction classification (Subject 1)

## Question
Can simple machine-learning features distinguish four imagined words
(up, down, left, right) from EEG during inner speech?

## Data
- Inner Speech Dataset (Nieto et al., Scientific Data, 2022), OpenNeuro ds003626, CC BY 4.0. Spanish words: arriba, abajo, derecha, izquierda.
- Used: Subject 1 only, preprocessed epochs (derivatives folder), inner-speech condition only: 200 trials (50 per direction) over 3 sessions (80, 80, 40).
- 128 EEG channels, 256 Hz, 4.5 s per trial.
- The data is not included here. Download ds003626 from OpenNeuro and place`derivatives/sub-01` under `data/ds003626/`.

## Method
- Analysis window: 1.0-3.0 s in the saved epochs' time (= 1.5-3.5 s of trial  time, the interval the dataset authors used). Chosen in advance from the paper.
- Features: log band power (theta, alpha, beta, low gamma) per channel = 512 features.
- Model: standardisation + logistic regression.
- Evaluation: (1) repeated 5-fold cross-validation with sessions mixed; (2) leave-one-session-out; (3) permutation tests with shuffled labels.

## Results
| Analysis | Score | Chance | p-value |
|---|---|---|---|
| Inner speech, sessions mixed (repeated 5-fold) | 23.1% +/- 5.8 | 25% | 0.56 (single 5-fold permutation test: 24.5%) |
| Inner speech, session held out | 28.8% (23.8 / 30.0 / 32.5) | 25% | 0.18 |
| Cue window (0-0.5 s), session held out | 28.3% | 25% | 0.78 (mixed sessions) |
| Sanity check: decode condition (pronounced / inner / visualized), session held out | 53.6% balanced accuracy | 33.3% | 0.02 (50 permutations, the smallest possible) |

## Conclusion
For Subject 1, band-power features with logistic regression showed no evidence
of decoding the four directions during inner speech (all results consistent with
chance). The sanity check shows the pipeline can detect differences that exist
(between conditions), so the null result is not simply a bug.

## Limitations
- One subject and 200 trials; small sessions make scores noisy.
- Simple features only. These results do not show that inner speech cannot be decoded, only that this approach did not work here.
- The dataset authors note there is no guarantee participants performed the mental task as instructed.
- The sanity check may reflect muscle or visual differences between conditions. It shows the code works, not that direction is decodable.
- An early exploratory run (session 1 only) used a misaligned time window and is not reported.

## How to run
```
pip install numpy pandas mne matplotlib scikit-learn scipy
python src/prepare_all.py
python src/baseline_all.py
python src/baseline_cue.py
python src/check_pipeline.py
```

## What I learned
Before building, I read a research paper on inner speech classification from EEG "EXPLORING INTER TRIAL COHERENCE FOR INNER SPEECH CLASSIFICATION IN EEG BASED BRAIN COMPUTER INTERFACE" to understand the basics. I then learned Python,
NumPy and scikit-learn by building this project step by step, with AI assistance.

What I took away:
- A result near chance is still a valid result. [add one sentence on why]
- Chance level depends on the number of classes (25% for four), and a permutation test shows whether a score is better than luck.
- Choosing the analysis window in advance avoids cherry-picking. My first run used a misaligned window until I checked the dataset paper.
- A sanity check (telling conditions apart) shows whether the pipeline works before trusting a null result.
- Testing on a held-out session is stricter than mixing all trials together.

## AI assistance
I built this project while learning Python and machine learning, with AI assistance (Claude) for code and explanations. I ran every script and checked the results against the dataset paper.