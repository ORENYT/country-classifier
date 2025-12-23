# 🌍 Username Country Classifier

**Character-level Transformer model for predicting country of origin from Instagram usernames**

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)

---

## 📋 Business Context

In the context of improving targeted advertising quality, we collected approximately 40,000 Instagram usernames across four language groups to enhance conversion rates in targeted ad campaigns via direct outreach.

**Business Challenge:**
- Social media platforms (including Instagram) actively track and flag bot activity
- Current system wastes computational resources processing irrelevant audience segments  
- Inefficient targeting results in poor conversion rates and resource drain
- Need intelligent filtering to focus on specific language groups

**Solution:**
Develop a machine learning classifier to predict user country of origin based on username patterns, enabling better audience segmentation and optimized resource allocation.

---

## 🔬 Research Hypothesis

**Core Assumption:** Username patterns correlate strongly with country of origin due to:
- Language-specific character combinations and phonetic patterns
- Cultural naming conventions and preferences
- Alphabet-specific characters (Cyrillic, Arabic script influences on Latin usernames)
- Number placement and special character usage patterns

**Dataset:**
- ~10,000 usernames per language group
- Four target classes: Indian, Arab, Slavic, USA
- Total: 41,389 samples after data cleaning
- Data split: 70% train, 20% test, 10% validation

---

## 📊 Results Summary

### Model Comparison

| Model | Test Accuracy | Validation Accuracy | Improvement |
|-------|--------------|---------------------|-------------|
| Baseline (Decision Tree + BoW) | 66.28% | 65.37% | - |
| **Transformer (Ours)** | ~76% | **74.49%** | **+9.12%** |

### Baseline Model Details

**Architecture:** Decision Tree with character-level Bag of Words
- **Feature extraction:** Character n-grams (1-3)
- **Max features:** 5,000
- **Tree depth:** 20

**Baseline Results:**
```
Train Accuracy: 87.10%
Test Accuracy:  66.28%
Val Accuracy:   65.37%

Per-class (Test):
  Indian: 66.75%
  Arab:   64.88%
  Slav:   61.04%
  Usa:    72.21%
```

**Observation:** Significant overfitting (87% → 66%), indicating the model memorizes training patterns but fails to generalize.

---

### Transformer Model Performance

**Final Validation Results:**
```
Validation Accuracy: 74.49%

Per-Country Performance:
┌─────────┬──────────┬───────┬───────────┬─────────────┬────────┬──────────┐
│ Country │ Total    │ Pred  │ PredWrong │ PredCorrect │ Missed │ Accuracy │
├─────────┼──────────┼───────┼───────────┼─────────────┼────────┼──────────┤
│ 🇮🇳 Indian│ 1,011   │ 985   │ 203       │ 782         │ 229    │ 77.35%  │
│ 🇸🇦 Arab  │ 1,045   │ 1,084 │ 349       │ 735         │ 310    │ 70.33%  │
│ 🇷🇺 Slav  │ 1,017   │ 904   │ 219       │ 685         │ 332    │ 67.35%  │
│ 🇺🇸 USA   │ 1,062   │ 1,162 │ 284       │ 878         │ 184    │ 82.67%  │
└─────────┴──────────┴───────┴───────────┴─────────────┴────────┴──────────┘
```

**Key Insights:**
- **USA usernames** are most distinctive (82.67% accuracy)
- **Slavic usernames** are hardest to classify (67.35% accuracy)  
- Model achieves ~9% improvement over baseline with better generalization

---

## 🏗️ Model Architecture

### Why Transformers?

Traditional approaches (Decision Trees, Bag of Words) treat characters as isolated features. **Transformers with self-attention** capture:
- **Positional dependencies:** Character placement matters (`_123` at end vs middle)
- **Contextual patterns:** Character combinations in context
- **Long-range dependencies:** Relationships across entire username

### Architecture Details
```python
TransformerClassifier(
    vocab_size=41,           # Character vocabulary size
    num_classes=4,           # 4 countries
    max_length=32,           # Max username length
    embedding_dim=128,       # Character embedding dimension
    num_heads=4,             # Multi-head attention
    num_layers=4,            # Transformer encoder layers
    hidden_dim=256,          # Feedforward hidden dimension
    dropout=0.15             # Regularization
)
```

**Layer Breakdown:**
1. **Embedding Layer:** Maps each character to 128-dimensional vector
2. **Positional Encoding:** Adds sinusoidal position information
3. **Transformer Encoder (×4 layers):**
   - Multi-head self-attention (4 heads)
   - Feedforward network (128 → 256 → 128)
   - Layer normalization + residual connections
   - Dropout (0.15) for regularization
4. **Classification Head:**
   - Linear(128 → 128) + ReLU + Dropout
   - Linear(128 → 64) + ReLU + Dropout  
   - Linear(64 → 4) → country logits

**Total Parameters:** ~302,000

**Activation Function:** ReLU  
**Loss Function:** CrossEntropyLoss  
**No class weights used** (dataset is balanced across countries)

---

## 📈 Training Process

### Training Configuration
```python
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
OPTIMIZER = Adam
LOSS = CrossEntropyLoss
SCHEDULER = ReduceLROnPlateau (patience=3, factor=0.5)
```

### Training Curve

![Training Curves](plot.png)

**Observations:**
- Steady convergence over 100 epochs
- Best model selected at **epoch 93** based on test set performance
- No significant overfitting (train/test gap remains reasonable)
- Model continued improving throughout training period

### Hyperparameter Tuning

Multiple configurations were tested before final architecture:
- Embedding dimensions: 64, 100, **128** ✓
- Number of layers: 2, 3, **4** ✓
- Dropout rates: 0.1, **0.15** ✓, 0.2
- Hidden dimensions: 128, **256** ✓, 512

**Model Selection Process:**
1. Train all 100 epochs, saving each model checkpoint
2. Evaluate each checkpoint on test set (20%)
3. Select best-performing model (epoch 93)
4. Final evaluation on validation set (10%) for unbiased performance estimate

Validation set was **never used during training** to prevent data leakage.

---

## 🎯 Key Findings

### 1. Transformer vs Baseline

**Why Transformers Outperform:**
- **Bag of Words limitation:** Cannot capture character order or position
  - Example: `123_name` vs `name_123` are identical in BoW
- **Decision Tree limitation:** Binary splits cannot model complex interactions
- **Transformer advantage:** Self-attention learns contextual patterns
  - Recognizes patterns like "numbers at end" (common in USA/India)
  - Detects character sequences specific to language groups

### 2. Per-Country Analysis

**USA (82.67% - Highest):**
- Strong patterns: English names + numbers
- Consistent structure: `firstname_lastname123`
- Less linguistic diversity

**Indian (77.35%):**
- Mix of English transliterations and Hindu names
- Recognizable patterns: `kumar`, `sharma`, numbers

**Arab (70.33%):**
- Mix of Arabic transliterations and Western names
- More variable romanization of Arabic names

**Slavic (67.35% - Lowest):**
- Overlap with Western names
- Cyrillic → Latin transliteration creates ambiguity
- Names like `ivan` exist in multiple languages

### 3. Error Analysis

Common misclassifications:
- **Slavic ↔ USA:** Generic Western names (`alex`, `max`)
- **Arab ↔ Indian:** Similar phonetic patterns in South Asia/Middle East
- **Short usernames:** Less information for model (`joe`, `sam`)

---

## 💼 Business Impact

### Resource Optimization

**Before (baseline 65.37%):**
- 34.63% misclassification rate
- Wasted bot resources on wrong audience segments
- Lower conversion rates due to poor targeting

**After (transformer 74.49%):**
- 25.51% misclassification rate  
- **~9% improvement** = significant reduction in wasted resources
- Better ROI on targeted advertising campaigns

### Cost-Benefit Analysis

With **9.12% improvement** in classification accuracy:
- Approximately **9% reduction** in misallocated bot activity
- More precise audience targeting → higher conversion rates
- Reduced risk of platform detection due to better targeting
- Scalable solution that improves with more data

**Estimated savings:** For a campaign targeting 100,000 users, this improvement means ~9,000 fewer misclassified users, translating to measurable cost savings and improved campaign effectiveness.

---

## 🔮 Future Work

### Model Improvements
- **Ensemble methods:** Combine multiple models for higher accuracy
- **Additional features:** Account age, follower count, bio text
- **Multi-task learning:** Simultaneously predict language + bot probability
- **Larger models:** Scale to BERT-size transformers (110M+ parameters)

### Data Expansion
- Collect more underperforming categories (Slavic, Arab)
- Add more language groups (East Asian, Latin American)
- Include temporal data (username change patterns)

### Deployment Optimization
- **Model quantization:** Reduce size for faster inference
- **ONNX export:** Hardware-agnostic deployment
- **Batch processing:** Handle high-throughput requests
- **A/B testing:** Continuous validation in production

---

## 📁 Project Structure
```
name_detector/
├── dataset/
│   └── usernames.csv           # Raw dataset hidden, example in usernames_example
├── models/
│   ├── model.pth              # Best trained model (epoch 93)
│   ├── tokenizer.pkl          # Character tokenizer
│   └── training_log.csv       # Training history
├── src/
│   ├── tokenizer.py           # Character-level tokenizer
│   ├── model.py               # Transformer architecture
│   ├── dataloader_country.py # Data loading utilities
├── train/
│   ├── train_model.py         # Training script
│   ├── baseline_model.py      # Baseline comparison
│   ├── select_best_model.py   # Model selection
│   └── plot_training.py       # Visualization
├── templates/
│   ├── index.html             # Web interface
│   └── results.html           # Results page
├── main.py                     # FastAPI application
└── README.md
```

---

## 🎓 Technical Stack

**Deep Learning:**
- PyTorch 2.0+ (model architecture, training)
- Transformer encoder with multi-head attention
- Character-level tokenization

**Data Processing:**
- Pandas (data manipulation)
- Scikit-learn (train/test split, baseline model)
- NumPy (numerical operations)

**Web Deployment:**
- FastAPI (REST API)
- Jinja2 (HTML templating)
- Uvicorn (ASGI server)

**Visualization:**
- Matplotlib (training curves)

---

## 🏆 Conclusion

This project demonstrates that **character-level Transformers** can effectively learn username patterns for country classification, achieving **74.49% validation accuracy** - a **9.12% improvement** over traditional machine learning baselines.

**Key Achievements:**
- ✅ Outperformed Decision Tree + BoW baseline by ~9%
- ✅ Developed production-ready FastAPI deployment
- ✅ Proved Transformers can capture subtle linguistic patterns in usernames
- ✅ Provided actionable insights for targeted advertising optimization

**Business Value:**
The model enables more efficient resource allocation in targeted advertising campaigns, reducing wasted bot activity and improving conversion rates through better audience segmentation.

---

**Author:** Nik  
**Date:** December 2025  
**Framework:** PyTorch, FastAPI