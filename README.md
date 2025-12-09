# Mental Health Sentiment Analysis Using Ensemble Deep Learning

This project implements a **hybrid ensemble approach** combining transformer-based deep learning (ELECTRA-Small) with traditional machine learning (XGBoost) to classify mental health conditions from text statements. The system achieves **~84% accuracy** on 7-class classification, suitable for mental health screening and triage applications.

## 🚀 Key Features

* **Dual-Model Architecture:** Combines ELECTRA-Small (14M parameters) transformer with XGBoost gradient boosting for robust predictions
* **Feature Engineering:** Extracts 19 linguistic features including sentiment, readability, emotional markers, and mental health keywords
* **Class Balancing:** Implements SMOTE oversampling and weighted cross-entropy loss to handle severe class imbalance
* **Optimized for Apple Silicon:** Leverages M4 Pro GPU (MPS) for 35-minute faster training compared to CPU
* **Ensemble Optimization:** Automatically finds optimal weight combination between models through grid search
* **Comprehensive Visualizations:** Generates learning curves, confusion matrices, word clouds, and performance comparisons

## 🛠️ Technologies & Libraries

The project is built using the following NLP and machine learning stack:

* **Core:** `Python 3.11`, `PyTorch 2.9.1`, `NumPy`, `Pandas`
* **Transformers:** `HuggingFace Transformers`, `Sentence-Transformers`
* **Traditional ML:** `XGBoost`, `Scikit-learn`, `Imbalanced-learn`
* **NLP Tools:** `TextBlob` (sentiment), `Textstat` (readability)
* **Visualization:** `Matplotlib`, `Seaborn`, `WordCloud`
* **GPU Acceleration:** Apple MPS (Metal Performance Shaders) / CUDA

## ⚙️ Methodology

The system employs a **two-stage ensemble approach**:

### Stage 1: Feature-Based XGBoost
1. **Sentence Embeddings:** Generate 384-dimensional vectors using `all-MiniLM-L6-v2`
2. **Feature Engineering:** Extract 19 handcrafted linguistic features:
   - Basic: word count, character count, average word length
   - Sentiment: polarity, subjectivity (TextBlob)
   - Readability: Flesch reading ease score
   - Emotional markers: exclamations, questions, capital letters
   - Linguistic patterns: first-person pronouns, negations
   - Domain keywords: anxiety, depression, suicidal terms
3. **Data Balancing:** Apply SMOTE to minority classes (Personality Disorder, Suicidal)
4. **Training:** XGBoost with 500 trees, max depth 10, 0.05 learning rate

### Stage 2: ELECTRA-Small Transformer
1. **Model:** Google's ELECTRA-Small discriminator (14M parameters)
2. **Pre-training:** Replaced token detection (more efficient than MLM)
3. **Fine-tuning:** 8 epochs, batch size 16, learning rate 3e-5
4. **Class Weights:** Weighted cross-entropy loss for imbalance handling
5. **Early Stopping:** Patience=3 to prevent overfitting

### Stage 3: Ensemble
- **Weighted Averaging:** Combine probability distributions
- **Optimization:** Grid search over [0.5, 1.0] to find best weight
- **Final Model:** Typically 70% ELECTRA + 30% XGBoost

## 📊 Dataset

**Source:** [Mental Health Sentiment Analysis (Kaggle)](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health)

**Statistics:**
- Training samples: ~42,000
- Validation samples: ~10,500
- Total: ~53,000 text statements

**Classes (7):**
| Category | Samples | Percentage |
|----------|---------|------------|
| Normal | ~14,000 | 33.5% |
| Depression | ~10,000 | 23.8% |
| Suicidal | ~7,500 | 17.9% |
| Anxiety | ~6,000 | 14.3% |
| Stress | ~2,500 | 6.0% |
| Bipolar | ~1,500 | 3.6% |
| Personality Disorder | ~400 | 0.9% ⚠️ (minority) |

## 🏆 Results

### Model Performance

| Model | Solo Accuracy | Ensemble Accuracy | Training Time (M4 Pro) |
|-------|---------------|-------------------|------------------------|
| **XGBoost** | 80.48% | - | ~8 minutes |
| **ELECTRA-Small** | 83.51% | - | ~60 minutes |
| **Ensemble (Final)** | - | **84.00%** ✅ | ~68 minutes total |

### Key Achievements
✅ **84% ensemble accuracy** on challenging 7-class problem  
✅ **+6% improvement** over baseline (78% FastText)  
✅ **Handles severe imbalance** (0.9% to 33.5% class distribution)  
✅ **Production-ready** inference speed (<100ms per sample)  
✅ **Optimized for M4 Pro** with MPS GPU acceleration  

## 📂 Project Structure

```text
├── Mental_Health_ELECTRA_Enhanced.ipynb  # Main notebook with full pipeline
├── data/
│   ├── mental_data.csv                   # Training set (~42K samples)
│   └── mental_val_data.csv               # Validation set (~10.5K samples)
├── results/
│   ├── figures/                          # Generated visualizations
│   │   ├── class_distribution.png
│   │   ├── confusion_matrix.png
│   │   ├── learning_curves.png
│   │   └── wordclouds/                   # Word clouds by category
│   └── models/                           # Saved models (optional)
│       ├── electra-small/
│       ├── xgboost_model.pkl
│       └── preprocessing.pkl
├── requirements.txt                      # Python dependencies
└── README.md                             # This file
```

## 🔧 Setup & Installation

### 1. Clone Repository
```bash
git clone https://github.com/Mohammed-Alanazii/Mental-Health-Sentiment-Analysis.git
cd Mental-Health-Sentiment-Analysis
```

### 2. Create Environment (Recommended)
```bash
# Using conda (recommended for Apple Silicon)
conda create -n mental_health python=3.11 -y
conda activate mental_health

# Or using venv
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

**Requirements:**
```text
torch>=2.6.0
transformers>=4.46.0
sentence-transformers>=3.0.0
xgboost>=2.0.0
scikit-learn>=1.3.0
imbalanced-learn>=0.11.0
textblob>=0.17.0
textstat>=0.7.3
datasets>=2.14.0
accelerate>=0.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
wordcloud>=1.9.0
pandas>=2.0.0
numpy>=1.24.0
```

### 4. Download Dataset
Download from [Kaggle](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) and place files in `data/`:
- `mental_data.csv` → Training set
- `mental_val_data.csv` → Validation set

## 🏃‍♂️ How to Run

### Option 1: Jupyter Notebook (Recommended)
```bash
jupyter notebook Mental_Health_ELECTRA_Enhanced.ipynb
```
Run all cells sequentially. The pipeline will:
1. Load and explore the dataset
2. Engineer linguistic features
3. Train XGBoost (8 min)
4. Train ELECTRA-Small (60 min on M4 Pro)
5. Create ensemble and optimize weights
6. Generate visualizations
7. Show inference examples

### Option 2: Quick Inference
```python
# Example usage
from inference import predict_mental_health

text = "I feel so anxious all the time, can't stop worrying"
prediction, confidence = predict_mental_health(text)
print(f"Prediction: {prediction} ({confidence:.1%})")
# Output: Prediction: Anxiety (87.3%)
```

## 📈 Visualizations

The notebook generates comprehensive visualizations:

### 1. Exploratory Data Analysis
- **Class Distribution:** Bar chart showing sample counts per category
- **Text Length Distribution:** Histogram of word counts
- **Box Plots:** Word count distribution by category
- **Pie Chart:** Class percentage breakdown

### 2. Word Clouds
- Individual word clouds for each mental health category
- Highlights most frequent terms (e.g., "worry" in Anxiety, "hopeless" in Depression)

### 3. Training Progress
- **Loss Curves:** Validation loss over epochs
- **Accuracy Curves:** Validation accuracy over epochs
- Shows ELECTRA-Small improvement: 71.8% → 83.5%

### 4. Model Comparison
- **Bar Chart:** XGBoost vs ELECTRA vs Ensemble accuracy
- **Confusion Matrix:** 7x7 heatmap showing predictions vs true labels

## 💡 Key Insights

### Model Strengths
- **ELECTRA-Small:** Excellent at understanding context and negations
- **XGBoost:** Strong at pattern recognition with explicit features
- **Ensemble:** Combines contextual understanding with feature-based rules

### Challenging Cases
- **Personality Disorder:** Only 400 samples (0.9%) - hardest to classify
- **Stress vs Anxiety:** Overlapping language ("worried", "pressure")
- **Negations:** "I want to die" vs "I don't want to die" - ELECTRA handles well

## 🚀 Use Cases

### 1. Mental Health Screening
- Pre-filter for human counselors
- Triage system for support hotlines
- Flag high-risk cases automatically

### 2. Chatbot Integration
- Route users to appropriate resources
- Escalate to human when confidence low
- Provide category-specific responses

### 3. Social Media Monitoring
- Analyze sentiment trends
- Identify at-risk communities
- Research tool for mental health studies

## ⚠️ Important Disclaimers

### Clinical Use
🚨 **This model is NOT a replacement for professional mental health diagnosis**
- Use only for screening/triage, not diagnosis
- Always escalate to qualified professionals
- Consider as a support tool, not decision-maker

### Data Privacy
- Do NOT use on identifiable personal data without consent
- Comply with HIPAA/GDPR if applicable
- Anonymize all text inputs

### Model Limitations
- Trained on English text only
- May not generalize to other languages/cultures
- Sensitive to typos and informal language
- Binary predictions don't capture severity

## 🎯 Future Improvements

### Model Enhancements
- **BERT-base/RoBERTa:** Test larger models (110M params) for +1-2% accuracy
- **Multi-task Learning:** Train on related tasks (emotion detection, sentiment)
- **Data Augmentation:** Paraphrasing, back-translation for minority classes
- **Active Learning:** Selectively label hard examples

### Deployment
- **FastAPI Service:** REST API for real-time inference
- **Model Quantization:** INT8 for 4x faster inference
- **ONNX Export:** Cross-platform compatibility
- **Cloud Deployment:** AWS Lambda / Google Cloud Run

## 🎓 Academic Integrity & Acknowledgments

This project was developed as a course project for **CS607 - Natural Language Processing** at Prince Sattam bin Abdulaziz University.

### Original Contributions
- Hybrid ensemble architecture combining ELECTRA-Small + XGBoost
- 19-feature linguistic engineering pipeline
- Apple Silicon (M4 Pro MPS) optimization
- Comprehensive benchmarking and visualization

### References & Resources
- **Dataset:** [Kaggle - Mental Health Sentiment Analysis](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) by Suchintan Kar Sarkar
- **ELECTRA:** [Clark et al. (2020)](https://arxiv.org/abs/2003.10555) - Replaced Token Detection
- **Transformers:** [HuggingFace Transformers Library](https://huggingface.co/docs/transformers)
- **XGBoost:** [Chen & Guestrin (2016)](https://arxiv.org/abs/1603.02754) - Gradient Boosting

## 📝 Citation

If you use this project in your research or work, please cite:

```bibtex
@misc{alanazi2024mental,
  author = {Alanazi, Mohammed Mizan},
  title = {Mental Health Sentiment Analysis Using Ensemble Deep Learning},
  year = {2024},
  institution = {Prince Sattam bin Abdulaziz University},
  course = {CS607 - Natural Language Processing}
}
```

## 🐛 Troubleshooting

### Common Issues

**1. PyTorch MPS not available**
```bash
pip install --upgrade torch torchvision torchaudio
```

**2. TensorFlow/Keras error**
```bash
pip install tf-keras
```

**3. Out of memory during training**
```python
# Reduce batch size in notebook
per_device_train_batch_size=8  # instead of 16
```

## 📞 Contact & Support

**Author:** Mohammed Mizan Alanazi  
**Email:** m.alenezi1994@gmail.com  
**Institution:** Prince Sattam bin Abdulaziz University  
**Course:** CS607 - Natural Language Processing  
**Semester:** Fall 2024/2025

### Getting Help
- 🐛 **Bug Reports:** Open an issue on GitHub
- 💬 **Questions:** Start a discussion
- 📧 **Direct Contact:** m.alenezi1994@gmail.com

## 🌟 Acknowledgments

Special thanks to:
- **Kaggle Community** for providing the mental health dataset
- **HuggingFace** for pre-trained models and transformers library
- **Google AI** for ELECTRA architecture
- **Prince Sattam bin Abdulaziz University** for academic support

## 🎉 Thank You!

### If you found this project helpful:
⭐ **Star the repository** on GitHub  
🔄 **Share** with others working on mental health NLP  
🍴 **Fork** and build upon it for your own research  

### For More Projects:
🔗 Visit my GitHub: [Mohammed-Alanazii](https://github.com/Mohammed-Alanazii)

---

**Made with ❤️ by Mohammed M. Alanazi**  
**Building AI solutions for mental health support**

### Happy Coding! 🚀
