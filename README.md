# Smarter Devices, Smaller Models: Bearing Fault Diagnosis for Embedded AI

**Break Through Tech AI Studio project with MathWorks (Team MathWorks 1B)**

### 👥 **Team Members**

Each member explored the data, trained their own model, and applied their own compression techniques. We then compared results as a team.

| Name | GitHub Handle | Contribution |
|------|---------------|--------------|
| Maayan Matsliah | @maayanmatsliah-tech | Small and large 1D CNNs, pruning + INT8 quantization |
| Rajarshi Das | @rajarshistudy | Decision tree, autoencoder, standardization, STM32 hardware simulation |
| Bharathi Kaliraj | @bharathiks06 | EDA, decision tree, 1D CNN |
| Landon Rodrin | @landonrodrin | 1D CNN, pruning + INT8 quantization |
| Chibuzor Abia | @chibuzor-source | N/A |
| Liezeil Jimenez | @liezeil | 2D spectrogram CNN, pruning + INT8 quantization |
| Alayna Veeck | @alaynav | EDA, noise robustness testing, visualizations |

---

## 🎯 **Project Highlights**

- Built models that classify bearings as Normal, Inner Race Fault, or Outer Race Fault from vibration data.
- Our best model, a pruned and INT8-quantized 1D CNN, scored 100% on the test set (99.2% mean over 5 seeds).
- Compression shrank it from 60.1 KB to about 1.1 KB of weights.
- On an emulated STM32F303RE microcontroller, it used 10.0 KB of RAM and 3.7 KB of flash.

---

## 👩🏽‍💻 **Setup and Installation**

1. Install [Miniforge](https://github.com/conda-forge/miniforge/releases/latest).
2. Clone the repo and set up the environment:
   ```bash
   git clone https://github.com/Break-Through-Tech/MathWorks-1B-unlocking-embedded-ai-through-efficient-compression.git
   cd MathWorks-1B-unlocking-embedded-ai-through-efficient-compression
   mamba env create -f environment.yml
   mamba activate mathworks1b
   ```
3. Run the best model (the data is already in `data/`):
   ```bash
   python notebooks/Landon/standardize_data.py
   python notebooks/Landon/train_model.py
   python notebooks/Landon/compress_model.py
   ```

If a script stops with a segmentation fault (seen on macOS), run it on one thread:

```bash
OMP_NUM_THREADS=1 python -c "import torch,sys,runpy; torch.set_num_threads(1); s=sys.argv[1]; sys.argv=[s]; sys.path.insert(0,s.rsplit('/',1)[0]); runpy.run_path(s,run_name='__main__')" notebooks/Landon/train_model.py
```

**Repository layout:** `data/` holds the datasets, and `notebooks/<Name>/` holds each teammate's scripts and results.

**Key files**

| File | What it does |
|------|--------------|
| [Landon/train_model.py](notebooks/Landon/train_model.py) | Defines and trains the best model |
| [Landon/compress_model.py](notebooks/Landon/compress_model.py) | Prunes, quantizes, and compares the compressed models |
| [Liezeil/compress.py](notebooks/Liezeil/compress.py) | Compresses the spectrogram CNN |
| [Rajarshi/hardware_runs/](notebooks/Rajarshi/hardware_runs/) | Emulates the models on an STM32F303RE |

---

## 🏗️ **Project Overview**

This Break Through Tech AI Studio project, hosted by MathWorks, diagnoses bearing faults from vibration sensor data. The goal is to preserve accuracy while using less memory, so the model suits embedded devices.

**Business relevance:** unplanned downtime costs an estimated $169,889 per hour on average (source: abb.com). Catching faults early reduces downtime and maintenance cost, and improves safety.

---

## 📊 **Data Exploration**

- **Source:** Rolling Element Bearing Fault Diagnosis dataset from Eric Bechhoefer ([details](data/README.md)).
- **Size and structure:** 522 samples of 5,000 readings each, in MATLAB files. Split into 393 train, 27 validation, and 102 test, with balanced classes.
- **Preprocessing:** the data arrived segmented and split. We standardized it using the training mean and standard deviation, and made spectrograms for the 2D CNN.
- **Assumption:** these signals from one lab test rig represent each condition.

![Signal standard deviation by bearing condition](notebooks/Bharathi/02_std_boxplot.png)

*Inner race faults vibrate much harder. Normal and outer race overlap, so amplitude alone cannot separate them.*

![Spectrograms of the three bearing conditions](notebooks/Alayna/spectrograms.png)

*Normal has no clear pattern, outer race shows regular low-frequency pulses, and inner race shows strong broadband bursts.*

---

## 🧠 **Model Development**

**Why these methods**
- Classic ML models set a cheap baseline.
- CNNs learn fault patterns directly from signals or spectrograms.
- Structured pruning removes whole filters, and INT8 quantization stores each weight in 1 byte instead of 4.

**Best model:** three 1D convolution layers (16, 32, 64 filters), global average pooling, and a linear classifier.

**Training and compression:** trained in PyTorch with Adam (learning rate 0.001), batch size 32, and up to 30 epochs, keeping the lowest validation loss. We then pruned to 4, 8, and 16 filters, fine-tuned, and quantized to INT8.

---

## 📈 **Results & Key Findings**

| Model | Test accuracy |
|-------|---------------|
| Logistic regression (baseline) | 89.2% |
| SVM (baseline) | 91.2% |
| Decision tree | 99.0% |
| Small 1D CNN | 99.0% |
| Large 1D CNN | 100% |
| Spectrogram 2D CNN | 100% |
| **Best: 1D CNN, pruned + INT8** | **100%** |

![Accuracy, RAM and flash of each compressed model on the STM32F303RE](notebooks/Rajarshi/hardware_runs/team/simulation_results.png)

---

## 💡 **Discussion & Reflection**

- **Worked:** CNNs needed no hand-made features, and structured pruning plus quantization shrank them sharply.
- **Didn't work:** unstructured pruning saved no memory, because zeroed weights are still stored.
- **Didn't work:** quantization alone could not fit the large CNN into the board's 64 KB of RAM.

---

## 🚀 **Next Steps**

- Test on real-world and noisy recordings. All our data is from one lab rig.
- Collect a larger test set. With 102 samples, we cannot separate the best models.
- Add anomaly detection, since the models only know three classes.

---

## 📝 **License**

- The dataset is licensed under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

---

## 📄 **References**

- Dataset: Eric Bechhoefer, http://data-acoustics.com/measurements/bearing-faults/bearing-2

---

## 🙏 **Acknowledgements** 

- Thank you to Nayara Gomes de Aguiar at MathWorks for guidance and feedback.
- Thank you to Eric Bechhoefer for the dataset.
- Thank you to Rashidah Carr, our AI Studio Coach.
- Thank you to Break Through Tech.
