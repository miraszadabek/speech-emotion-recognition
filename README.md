# Speech Emotion Recognition with HuBERT

Fine-tuning a pretrained HuBERT speech model to recognise four emotions (happy, sad, angry, neutral) from short audio clips, with Grad-CAM to show which parts of the audio the model relies on.

![Confusion matrix](docs/confusion_matrix.png)

## Results (test set, 45 clips)

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| Happy | 0.71 | 0.56 | 0.62 |
| Sad | 0.86 | 0.67 | 0.75 |
| Angry | 0.67 | 0.89 | 0.76 |
| Neutral | 0.89 | 0.94 | 0.92 |
| **Accuracy** | | | **0.80** |

Neutral is recognised best. The most common mistake is happy predicted as angry: both are high-energy emotions.

## Data

[SAVEE](https://www.kaggle.com/datasets/ejlok1/surrey-audiovisual-expressed-emotion-savee): 4 male English speakers. Four emotions are used, 300 clips in total, split 70 / 15 / 15 (train / validation / test), stratified by emotion.

The dataset is not stored in this repo. Download `SAVEE.zip` from Kaggle and put it next to the notebook.

## Approach

1. Audio resampled to 16 kHz and cut or padded to 3 seconds, with attention masks for the padding.
2. Augmentation on the training set only: Gaussian noise, time stretch, pitch shift.
3. `facebook/hubert-base-ls960` with a classification head. The CNN feature encoder is frozen, the transformer layers are fine-tuned.
4. AdamW (lr 3e-5), linear warm-up schedule, early stopping on validation accuracy (best 88.9% at epoch 8).
5. Grad-CAM on the last transformer layer: each hidden channel is weighted by its average gradient, which gives an importance score for every audio frame.

![Training curves](docs/training_curves.png)

## Run

Open `notebooks/speech_emotion_recognition_hubert.ipynb` in Google Colab with a GPU runtime, upload `SAVEE.zip` and run all cells.

## Limitations

- Small dataset: the test set has only 45 clips, so the accuracy can move by several points between runs.
- The split is random, so the same 4 speakers appear in both training and test data. Accuracy on new, unseen voices would likely be lower. A leave-one-speaker-out evaluation would be a fairer test.
- Acted speech from male speakers only.

## Stack

Python · PyTorch · Hugging Face Transformers · librosa · scikit-learn · Matplotlib

Group project at Woosong University, together with Samirah and Navya.
