# Smarter Devices, Smaller Models: Embedded AI for Bearing Fault Diagnosis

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

- Built models that diagnose bearing faults from vibration data: Normal, Inner Race Fault, and Outer Race Fault.
- Our best model, a 1D CNN with structured pruning and INT8 quantization, scored 100% on the 102 test signals (99.2% mean over 5 seeds).
- It shrank from 60.1 KB to about 1.1 KB of weights, 14x fewer parameters.
- On an emulated STM32F303RE microcontroller it used 10.0 KB of RAM and 3.7 KB of flash, the lowest RAM of any model we tested.

---

## 👩🏽‍💻 **Setup and Installation**

1. Install Miniforge from https://github.com/conda-forge/miniforge/releases/latest.
2. Clone the repo:
   ```bash
   git clone https://github.com/Break-Through-Tech/MathWorks-1B-unlocking-embedded-ai-through-efficient-compression.git
   cd MathWorks-1B-unlocking-embedded-ai-through-efficient-compression
   ```
3. Create the environment:
   ```bash
   mamba env create -f environment.yml
   ```
4. Activate it:
   ```bash
   mamba activate mathworks1b
   ```
5. Register the Jupyter kernel:
   ```bash
   python -m ipykernel install --user --name mathworks1b --display-name "MathWorks 1B"
   ```
6. Start Jupyter and pick the "MathWorks 1B" kernel:
   ```bash
   jupyter lab
   ```
7. The data is in the `data/` folder. See `data/README.md` for details.

To add a package, update `environment.yml`. Then run
`mamba env update -f environment.yml --prune`.

Each teammate's scripts live in `notebooks/<Name>/`.

---

## 🏗️ **Project Overview**

This is our AI Studio project in the Break Through Tech AI Program, hosted by MathWorks.

**Objective:** build a fault diagnosis system that uses vibration sensor data to identify normal, inner race, and outer race conditions. The model must preserve accuracy while using less memory, so it suits embedded devices.

**Why it matters:** unplanned downtime costs an estimated $169,889 per hour on average (source: abb.com). Catching faults early can:

- Reduce unplanned downtime and extend equipment life.
- Lower maintenance cost compared with scheduled inspections or emergency repairs.
- Improve safety by finding faults before they damage surrounding equipment.

**Timeline:**

| Month | Phase |
|-------|-------|
| August | Exploratory data analysis |
| September | Train and compare classic ML and deep learning models |
| November | Compress with pruning, quantization, and projection |
| December | Compare accuracy and size, and pick a model |

---

## 📊 **Data Exploration**

- Dataset: Rolling Element Bearing Fault Diagnosis, from Eric Bechhoefer.
- Format: MATLAB (.mat) files.
- It has 522 samples. Each sample has 5,000 vibration readings.
- Split: 393 train, 27 validation, 102 test.
- Classes are perfectly balanced.
- The data came pre-segmented, balanced, and split.
- All data comes from one lab test rig. Results may not carry to other machines.
- The data arrived unstandardized. We compared per-sample z-score with global standardization.

**EDA insights:**
- Normal signals are steady noise.
- Inner race faults show sharp, periodic spikes.
- Outer race faults show smaller periodic spikes.
- Standard deviation: 0.77 (Normal), 0.90 (Outer), 1.89 (Inner).

![Signal standard deviation by bearing condition](notebooks/Bharathi/02_std_boxplot.png)

![Spectrograms of the three bearing conditions](notebooks/Alayna/spectrograms.png)

---

## 🧠 **Model Development**

**Traditional ML baselines:**
- Logistic regression: about 90% accuracy.
- SVM (RBF kernel): about 91% accuracy.
- Decision tree on feature inputs: 99% unstandardized, 100% standardized.

**Deep learning:**
- 1D CNN (6,923 parameters): 100% test accuracy on 5 seeds.
- Spectrogram 2D CNN (6,099 parameters): 100% test accuracy on 5 seeds.
- Small 1D CNN (1,027 parameters, 7.0 KB): 99.0% test accuracy.
- Large 1D CNN (47,683 parameters): 100% test accuracy.

**Compression:**
- Pruning: unstructured (global L1, 50% to 98% sparsity) and structured
  (filter removal, 75% down to 12.5% of filters kept), with fine-tuning.
- Quantization: INT8 post-training quantization with BatchNorm folded into the
  convolutions.

---

## 📈 **Results & Key Findings**

### Best model: 1D CNN, structured pruning (4-8-16 filters) + INT8

![Parameters, weight storage and accuracy before and after compression](notebooks/Rajarshi/hardware_runs/team/landon_compression.png)

### Hardware simulation

We ran the compressed models on an emulated STM32F303RE (512 KB flash, 64 KB RAM). Flash is the whole compiled program, not only the weights. See [the simulation notes](notebooks/Rajarshi/hardware_runs/team/README.md) for the method and its limits.

![Accuracy, RAM and flash of each compressed model on the STM32F303RE](notebooks/Rajarshi/hardware_runs/team/simulation_results.png)

### What we learned

- Models can get very small. Several kept 100% test accuracy with only a few KB.
- Turning vibration into spectrograms let us use image-classification models on sensor data.
- Unstructured pruning saved no memory. Size only dropped when we removed whole filters.

---

## 🚀 **Next Steps**

**Limitations**

- Lab-only data: every signal came from one test rig in controlled conditions.
- The test set (102 signals, 34 per class) is too small to separate our best models. One mistake moves accuracy by about 1%.
- The models only know three classes. A new or combined fault is forced into one of them.

**Potential next steps**

- Test on the original dataset's real-world recordings and on noisy signals.
- Build a simple UI to compare accuracy, size, and speed across models.
- Train an anomaly detector on Normal data to flag unknown faults.
- Run the models on a physical board to measure latency and power.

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
