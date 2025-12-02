# Lab 2.3: Deeper with PyTorch

## Introduction

Welcome to Lab 2.3! In previous labs, you built neural networks and used transfer learning. Now it's time to go deeper—literally and conceptually. You'll build a robust, multi-layer neural network from scratch, implementing the complete training pipeline with proper validation, monitoring, and best practices. This lab solidifies your understanding of PyTorch fundamentals and prepares you for more advanced architectures.

---

## Learning Objectives

By the end of this lab, you'll be able to:

- Build multi-layer neural networks with 3+ hidden layers
- Implement complete training loops with proper gradient management
- Experiment with different activation functions (ReLU, tanh, sigmoid)
- Add regularization techniques (dropout, weight decay)
- Monitor training with validation splits and learning curves
- Debug common PyTorch issues (tensor shapes, gradient flow)
- Compare architectural choices and their impact on performance
- Apply best practices for model training and evaluation

---

## Getting Started 

### Prerequisites

Before beginning this lab, ensure you have:
- Completed Lab 2.1 (From Linear to Neural) and Lab 2.2 (Pre-Trained Power-Up)
- Understanding of neural network basics (layers, activations, backpropagation)
- Familiarity with PyTorch tensors, nn.Module, and DataLoaders
- Python 3.9 or higher installed
- A code editor or Jupyter environment (local installation or Google Colab)

### Setup Instructions 

**Option 1: Local Setup**

1. Navigate to the lab directory: `cd lab2_3_deeper_pytorch`
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch Jupyter notebook:
   ```bash
   jupyter notebook lab2_3_deeper_pytorch.ipynb
   ```

**Option 2: Google Colab**

1. Upload the `lab2_3_deeper_pytorch.ipynb` file to your Google Drive
2. Open the notebook with Google Colab
3. Run the first cell to verify PyTorch installation
4. MNIST will be automatically downloaded when needed

### Lab Structure

This lab contains the following files:
- `README.md` - This file with lab instructions and overview
- `lab2_3_deeper_pytorch.ipynb` - Main Jupyter notebook with exercises
- `requirements.txt` - Python package dependencies
- `instructor_guide.md` - Theory content for instructors (120 min session)

---

## Exercise Overview

In this lab, you will build a robust 3-layer neural network for MNIST classification, implementing the complete training pipeline from scratch. Unlike previous labs where you used high-level abstractions, here you'll implement every component: data loading, model architecture, training loop with validation, and comprehensive evaluation. Your goal is to achieve 98%+ accuracy while understanding every line of code you write.

### Progression from Previous Labs

| Aspect | Lab 2.1 | Lab 2.2 | Lab 2.3 (This Lab) |
|--------|---------|---------|-------------------|
| **Architecture** | 1-2 hidden layers | Pre-trained ResNet | 3 hidden layers (custom) |
| **Training** | Basic loop | Feature extraction + fine-tuning | Complete pipeline with validation |
| **Techniques** | Basic backprop | Transfer learning | Dropout, proper validation, monitoring |
| **Understanding** | High-level | Adapting models | Deep understanding of every component |
| **Accuracy** | 95-97% | 98-99% | 98%+ |

### How to Work Through the Lab

1. **Section 0:** Setup - Import libraries, set random seeds, configure device
2. **Section 1:** Data Preparation - Load MNIST, create train/val/test splits, build DataLoaders
3. **Section 2:** Model Architecture - Build a 3-layer network with dropout
4. **Section 3:** Training Setup - Define loss, optimizer, and training/validation functions
5. **Section 4:** Training - Implement full training loop with monitoring
6. **Section 5:** Evaluation - Comprehensive evaluation on test set
7. **Section 6:** Experiments - Try different architectures and hyperparameters
8. **Section 7:** Comparison - Compare with Labs 2.1 and 2.2

### Tips for Success 

- **Print tensor shapes obsessively** - Most bugs are shape mismatches
- **Start simple, then add complexity** - Get basic model working first
- **Watch the loss curve** - If loss isn't decreasing, something's wrong
- **Use proper validation** - Never tune hyperparameters on test set
- **Don't forget `model.train()` and `model.eval()`** - Controls dropout/batchnorm behavior
- **Zero gradients every batch** - `optimizer.zero_grad()` is critical
- **Experiment systematically** - Change one thing at a time
- **Save your best model** - You might want to revisit it
- **Debug with small data** - Test training loop on 100 samples first

---

## Key Concepts

### Multi-Layer Networks
- Each hidden layer learns increasingly abstract features
- More layers = more expressivity (but also more parameters to train)
- Typical pattern: decreasing neuron counts (128 → 64 → 32)

### Activation Functions
- **ReLU**: `max(0, x)` - Most popular, prevents vanishing gradients
- **tanh**: `(-1, 1)` range - Sometimes better than sigmoid
- **sigmoid**: `(0, 1)` range - Rarely used in hidden layers due to vanishing gradients

### Dropout Regularization
- Randomly drops neurons during training (e.g., p=0.2 drops 20%)
- Prevents overfitting by forcing network to not rely on any single neuron
- **Must be disabled during evaluation** - `model.eval()` does this automatically

### Training vs Validation vs Test
- **Training set**: Used to update model weights
- **Validation set**: Used to tune hyperparameters and monitor overfitting
- **Test set**: Final evaluation only, never touch during development

### The Complete Training Loop
```python
for epoch in range(num_epochs):
    model.train()  # Enable dropout
    for batch in train_loader:
        optimizer.zero_grad()      # Clear old gradients
        outputs = model(inputs)    # Forward pass
        loss = criterion(outputs, labels)  # Compute loss
        loss.backward()            # Backpropagation
        optimizer.step()           # Update weights
    
    model.eval()  # Disable dropout
    # Validate...
```

---

## What to Expect

**Expected Performance:**
- **Lab 2.1 (simple network):** 95-97% accuracy
- **Lab 2.2 (transfer learning):** 98-99% accuracy  
- **Lab 2.3 (robust network):** 98%+ accuracy

**Training Time:**
- CPU: 3-5 minutes per epoch
- GPU: 15-30 seconds per epoch
- Total: 10 epochs recommended

**Key Observations:**
- Deeper networks learn more complex patterns
- Dropout slightly reduces training accuracy but improves test accuracy
- Proper validation prevents overfitting
- Learning curves help diagnose training issues

---

## Common Issues and Troubleshooting

**Issue: "RuntimeError: mat1 and mat2 shapes cannot be multiplied"**
- Solution: Tensor dimension mismatch. Print shapes: `print(x.shape)` before each layer
- Check: Input size matches first layer, layer outputs match next layer inputs

**Issue: Loss is NaN**
- Solution: Learning rate too high. Try reducing by 10x (e.g., 0.001 → 0.0001)
- Also check: Data normalization, gradient explosion

**Issue: Loss not decreasing**
- Solution: Check that `optimizer.zero_grad()` is called, `loss.backward()` is called, `optimizer.step()` is called
- Verify: Gradients are flowing (check with `param.grad` after backward)

**Issue: Training accuracy 100% but test accuracy 60%**
- Solution: Severe overfitting. Add dropout, reduce model size, get more data, or add data augmentation

**Issue: Model predicts same class for everything**
- Solution: Check data loading (are labels correct?), check loss function (using CrossEntropyLoss?), verify model is actually training (weights changing?)

**Issue: "Expected object of scalar type Long but got scalar type Float"**
- Solution: Labels should be Long (integers), not Float. Use `y.long()` or `torch.LongTensor(y)`

---

## Lab Workflow Summary

```
1. Load MNIST data
   ↓
2. Create train/val/test splits (60%/20%/20%)
   ↓
3. Build DataLoaders with proper batching
   ↓
4. Define 3-layer neural network:
   Input (784) → Hidden1 (128) → Dropout → Hidden2 (64) → Dropout → Hidden3 (32) → Output (10)
   ↓
5. Setup loss (CrossEntropyLoss) and optimizer (Adam)
   ↓
6. Implement training loop:
   - For each epoch:
     - Train on training set
     - Validate on validation set
     - Record losses and accuracies
   ↓
7. Evaluate on test set
   ↓
8. Visualize learning curves
   ↓
9. Experiment with:
   - Different architectures
   - Different activation functions
   - Different hyperparameters
   ↓
10. Compare with previous labs
```

---

## Experiments to Try

After completing the basic lab, experiment with:

1. **Architecture variations:**
   - Try 4 layers instead of 3
   - Try wider layers (256, 128, 64)
   - Try narrower layers (64, 32, 16)

2. **Activation functions:**
   - Replace ReLU with tanh in hidden layers
   - Try LeakyReLU or ELU

3. **Regularization:**
   - Vary dropout rate (0.1, 0.3, 0.5)
   - Add weight decay to optimizer: `weight_decay=1e-4`

4. **Optimization:**
   - Try SGD instead of Adam
   - Experiment with learning rates (0.0001, 0.001, 0.01)
   - Add learning rate scheduling

5. **Data:**
   - Try data augmentation (random rotations, shifts)
   - Experiment with batch sizes (16, 32, 64, 128)

---

## Comparison with Previous Labs

### Performance Comparison

| Metric | Lab 2.1 | Lab 2.2 | Lab 2.3 |
|--------|---------|---------|---------|
| Test Accuracy | 95-97% | 98-99% | 98%+ |
| Training Time | 10 epochs | 5-6 epochs | 10 epochs |
| Model Size | ~100K params | ~11M params | ~150K params |
| Approach | Simple NN | Transfer learning | Robust NN |

### What You Learned

- **Lab 2.1:** Basic PyTorch, simple networks
- **Lab 2.2:** Transfer learning, pre-trained models
- **Lab 2.3:** Complete pipeline, best practices, deep understanding

---

## Additional Resources

- [PyTorch Official Documentation](https://pytorch.org/docs/stable/index.html)
- [PyTorch Tutorials - 60 Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
- [CS231n: Neural Networks Part 1-3](http://cs231n.github.io/neural-networks-1/)
- [Deep Learning Book - Chapter 6](https://www.deeplearningbook.org/contents/mlp.html)
- [PyTorch Cheat Sheet](https://pytorch.org/tutorials/beginner/ptcheat.html)
- [Debugging Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (for context on sequence models)

---

Good luck building your robust neural network! Remember: start simple, iterate, and don't be afraid to experiment. 🚀
