# Sensitive Data Classification

**Live website: [Sensitivity Checker](https://manjuv03.github.io/Sensitive-Data-Classification-using-Deep-Learning/)**. Check whether a picture shows an ID card, bank card or other personal document, right in your browser.

**Sensitive Data Classification using Deep Network with Sequential Models: An Analysis of Performance and Comparative Study**

Manju Swaroop V, Sanchith S, Sukrutha G, Shaila S G, Monish L, Rajesh T M (Dayananda Sagar University, Bangalore)

Paper: [ICRTC 2023, Springer](https://link.springer.com/chapter/10.1007/978-981-97-1724-8_34)

Article: [Can a small CNN tell that a photo shows a passport? 97% on 100 unseen images](https://medium.com/@manjuswaroop03/can-a-small-cnn-tell-that-a-photo-shows-a-passport-97-on-100-unseen-images-cc00443aacd1) (Medium)

## Overview

This project trains a convolutional neural network (CNN) to decide whether an image contains sensitive information, such as an ID card, a credit card or a bank passbook, or is an ordinary photo. A model like this can flag images before they are shared, so personal details are not exposed by mistake.

The repository has three parts:

- a notebook that trains and evaluates the model and repeats the paper's comparisons
- the trained models
- **Sensitivity Checker**, a website that runs the model in the browser

![Sensitivity Checker website](webapp/screenshot.png)

## Repository layout

| Path | Content |
| --- | --- |
| `Sensitive_Data_Classification.ipynb` | Main notebook: data, model, training, evaluation, baselines, CNN + LSTM, Grad-CAM, predictions and export |
| `models/` | Trained CNN (`sensitive_cnn.keras`), its training log (`history.json`) and the CNN + LSTM head |
| `dataset/` | Training and validation images, one folder per class |
| `training_set/` | 32 extra images used to test the trained model |
| `figures/` | Figures and `metrics.json` written by the notebook |
| `webapp/` | The Sensitivity Checker website (static files in `webapp/public`), with Firebase Hosting config |
| `.github/workflows/pages.yml` | Publishes the website to GitHub Pages |

## Dataset

| Split | Sensitive | Non-sensitive | Total |
| --- | --- | --- | --- |
| Training | 300 | 300 | 600 |
| Validation | 50 | 50 | 100 |

**Sensitive** images cover Aadhaar cards (64), credit cards (59), driving licences (44), bank passbooks (30), ID cards (28), number plates (23), PAN cards (14), SSN cards (12), computer screens (10), documents (9), passports and visas (6) and one barcode. **Non-sensitive** images are everyday photos from the COCO 2014 training set.

## Model architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig_architecture_dark.png">
  <img alt="CNN architecture: a 150 × 150 × 3 input, four convolution and pooling blocks down to 7 × 7 × 256, then flatten, a 512-unit dense layer and a sigmoid output" src="figures/fig_architecture_light.png">
</picture>

Each block shows a layer's output: the square's width is the spatial size and the number below it is the count of feature maps. The four convolution blocks extract features; the flatten, dense and sigmoid layers make the decision. The model has 6,811,969 parameters.

## Notebook

Open `Sensitive_Data_Classification.ipynb` in Google Colab, or run it locally from the repository root. With `TRAIN = False` (the default) it loads the trained model from `models/` and every cell runs in about a minute on a CPU. Set `TRAIN = True` to train from scratch, which takes about 10 minutes on a Colab GPU.

| Section | Content |
| --- | --- |
| 1. Setup | Finds the dataset in this repository (clones it on Colab) |
| 2. Sample data | 4 × 4 grid of training images from both classes |
| 3. Model | 4 convolution + max-pooling blocks (32, 64, 128, 256 filters), a 512-unit dense layer and a sigmoid output; 6,811,969 parameters |
| 4. Training | Images resized to 150 × 150 and scaled to [0, 1]; training images augmented with rotation, shifts, shear, zoom and flips; binary cross-entropy with Adam; up to 500 epochs, stopped once training accuracy passes 98% |
| 5. Evaluation | Confusion matrix, precision, recall, F1 and ROC curve on all 100 validation images |
| 6. Baselines | Logistic regression, KNN and SVM on the same images |
| 7. CNN + LSTM | The paper's sequential model: the dense layers replaced by an LSTM that reads the 7 × 7 feature grid row by row |
| 8. Grad-CAM | Heatmaps of the regions that push an image towards Sensitive |
| 9. Your own images | Upload up to ten pictures on Colab (or use `training_set/`) and label each one |
| 10. Export | Writes `figures/metrics.json` for the website and can convert the model to TensorFlow.js |

Libraries: TensorFlow / Keras, scikit-learn, NumPy, pandas, Matplotlib, seaborn.

### Fixes in this version

- The confusion matrix used the shuffled validation generator, so predictions and labels were in different orders and it reported 40–51% accuracy. Evaluation now uses an unshuffled generator.
- The prediction cell did not divide pixel values by 255, which pushed every score to exactly 0 or 1. It now scales images the same way as in training.
- The first cell cloned an older repository. It now uses this one.

## Results

On the 100 validation images:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| CNN | 97.0% | 98.0% | 96.0% | 97.0% | 0.998 |
| CNN + LSTM | 98.0% | 96.2% | 100.0% | 98.0% | 1.000 |
| Logistic regression | 93.0% | 97.8% | 88.0% | 92.6% | 0.973 |
| KNN (k = 5) | 92.0% | 95.7% | 88.0% | 91.7% | 0.961 |
| SVM (RBF kernel) | 94.0% | 100.0% | 88.0% | 93.6% | 0.984 |

The CNN stopped at epoch 126 of 500 with 98.3% training accuracy and 97.5% validation accuracy on the 40 validation images checked each epoch. The paper reports 97.50% for the CNN and 84.02% for the SVM. In this re-run the classical models use 64 × 64 pixels reduced to 100 principal components and score higher than in the paper, but they still miss 6 of the 50 sensitive images, against 2 for the CNN and none for the CNN + LSTM. The CNN + LSTM stopped training at its best validation loss on the same 100 images, so its score is slightly optimistic.

The CNN misclassified three validation images: a number plate (score 0.38) and a passport visa page (0.09) were missed, and a fisheye photo of a living room (0.83) was flagged.

![Confusion matrix and ROC curve](figures/fig_confusion_roc.png)

![Model comparison](figures/fig_comparison.png)

**Grad-CAM** shows the model looking at card numbers, text blocks and document headers.

![Grad-CAM heatmaps](figures/fig_gradcam.png)

![Training and validation accuracy](figures/fig_accuracy.png)

## Website

**Sensitivity Checker** (`webapp/public`) runs entirely in the browser. Pictures are never uploaded. For each picture it:

1. scores the image with the trained CNN, converted to TensorFlow.js
2. reads any text with Tesseract.js, scores it with a text model, and checks it for payment card numbers (with the Luhn checksum), Aadhaar, PAN and US social security numbers, IBANs and passport machine-readable lines
3. marks the picture Sensitive if any of these checks fires, shows a Grad-CAM heatmap of where the image model looked, and lets you download a copy with the detected details covered

It checks up to ten pictures at a time and also shows the dataset, model, results and paper. TensorFlow.js, Tesseract.js, its English language data and the Archivo font are stored in the repository, so the site makes no requests to other servers.

The text model only runs when the picture has at least four readable English words, because OCR finds false "words" in grass, fur and other textures. The image model learned the difference between documents and everyday photos, so it also flags pictures of harmless printed text such as signs and menus.

### Run it locally

```
cd webapp/public
python -m http.server 8000
```

Then open http://localhost:8000. Opening `index.html` directly from the file system does not work, because browsers block the model files on `file://` pages.

### Publish it

- **GitHub Pages:** in the repository settings, open Pages and set Source to GitHub Actions. The workflow in `.github/workflows/pages.yml` then publishes `webapp/public` on every push to `main`, at https://manjuv03.github.io/Sensitive-Data-Classification-using-Deep-Learning/.
- **Firebase Hosting:** run `firebase deploy` from the `webapp` folder.

The datasets are used only for training and are not part of the website.
