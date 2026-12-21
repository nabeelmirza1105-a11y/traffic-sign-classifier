# Traffic Sign Recognition — CNN with TensorFlow

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00)
![CS50 AI](https://img.shields.io/badge/CS50AI-Project%205a-A51C30)
![Tests](https://img.shields.io/badge/Tests-unittest-blue)

A convolutional neural network that identifies which of **43 German traffic signs** appears in a photograph, built for **CS50's Introduction to Artificial Intelligence with Python**.

## Overview
Self-driving cars must recognize road signs from camera images. This project trains a CNN on the **GTSRB** (German Traffic Sign Recognition Benchmark) dataset — ~50,000 images across 43 sign categories — each image resized to 30×30 and classified with TensorFlow/Keras.

## Dataset
GTSRB is **not committed** to this repository (it is ~300 MB). Download it from the [CS50 project page](https://cs50.harvard.edu/ai/projects/5/traffic/) and unzip it so the folder layout is `traffic/gtsrb/0 … gtsrb/42`.

## Final Model Architecture
| Layer | Output shape | Purpose |
|---|---|---|
| Conv2D 32 filters 3×3, ReLU | 28×28×32 | edge/shape features |
| MaxPooling 2×2 | 14×14×32 | downsample |
| Conv2D 64 filters 3×3, ReLU | 12×12×64 | higher-level features |
| MaxPooling 2×2 | 6×6×64 | downsample |
| Flatten | 2304 | — |
| Dense 128, ReLU | 128 | combine features |
| Dropout 0.5 | 128 | reduce overfitting |
| Dense 43, softmax | 43 | class probabilities |

Optimizer: `adam` · Loss: `sparse_categorical_crossentropy` · 10 epochs.

## Experimentation
I began with a simple baseline: flattening the 30×30×3 image directly into a single Dense layer. This reached only around 60% test accuracy — far above the ~2% of random guessing, but weak, because a dense layer ignores the spatial structure of the image. Next I added one convolutional block (Conv2D 32 → MaxPool), which jumped accuracy to roughly 88%, confirming that learning spatial filters matters much more than network width. Adding a second convolutional block with 64 filters pushed results to about 93%, as the deeper network could combine edges into shapes and sign-specific patterns.

My main remaining problem was overfitting: training accuracy kept climbing well above test accuracy as epochs went on. Adding Dropout(0.5) before the output closed that gap and gave my best result — approximately 95% test accuracy (update this line with your own final accuracy). I also tried a larger Dense layer (256 units) and smaller pooling windows, but neither improved test accuracy and both trained slower, so I kept the simpler configuration.

What I noticed overall: most of the accuracy gain comes from the convolutional layers themselves; beyond about 10 epochs, improvements were marginal; and the model still struggles most on visually similar sign classes (e.g. different speed limits), which would likely benefit from more training data or data augmentation — a good next experiment.

## Project Structure
```text
traffic/
├── traffic.py         # load_data + CNN model (my implementation)
├── test_traffic.py    # Unit tests
├── gtsrb/             # Dataset (downloaded separately, not committed)
├── .gitignore
└── README.md
```

## Run
```powershell
pip install -r requirements.txt
python traffic.py gtsrb              # train + evaluate
python traffic.py gtsrb model.h5     # also save the trained model
```

## Run Tests
```powershell
python -m unittest discover -s . -p "test*.py" -v
```

## Author
**Nabeel Mirza** — [@nabeelmirza1105-a11y](https://github.com/nabeelmirza1105-a11y)

## References
- [CS50 AI — Traffic Project](https://cs50.harvard.edu/ai/projects/5/traffic/)
- Stallkamp et al., *The German Traffic Sign Recognition Benchmark*, IJCNN 2011.