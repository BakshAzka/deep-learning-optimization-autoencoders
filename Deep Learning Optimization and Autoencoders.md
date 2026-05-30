g Optimization and Autoencoders

## Overview
This project explores fundamental deep learning concepts through three comprehensive modules: optimization algorithms with line search methods, autoencoder architectures for unsupervised learning, and medical image segmentation using encoder-decoder networks. The implementation covers theoretical foundations and practical applications in neural network training and computer vision.

## 🎯 Key Features

### Part 1: Optimization Methods and Line Search Algorithms (50 Points)
- **Gradient Descent Variants**: Multiple step-size strategies for optimization
- **Constant Step Size**: Fixed learning rate gradient descent
- **Exact Line Search**: Optimal step size computation at each iteration
- **Backtracking Line Search**: Armijo condition for adaptive step sizing
- **Convergence Analysis**: Visualization and comparison of optimization trajectories

### Part 2: Linear and Convolutional Autoencoders (75 Points)
- **Linear Autoencoders**: Fully-connected encoder-decoder architectures
- **CNN Autoencoders**: Convolutional neural network-based autoencoders
- **Dimensionality Reduction**: Learning compressed representations
- **Image Reconstruction**: Unsupervised learning of image features
- **Latent Space Analysis**: Understanding learned representations
- **Clustering Evaluation**: K-means on learned embeddings

### Part 3: Medical Image Segmentation (50 Points)
- **Brain Tumor Segmentation**: Autoencoder for MRI scan analysis
- **Encoder-Decoder Architecture**: Symmetrical U-Net style network
- **Binary Mask Prediction**: Pixel-wise tumor classification
- **Dataset**: Brain tumor segmentation (3065 images, 512×512 resolution)
- **Semantic Segmentation**: Dense prediction for medical imaging

## 📂 Project Structure

```
PA2/
├── Part 1/
│   ├── PA2_1.ipynb              # Optimization algorithms implementation
│   └── pa2_1.py                 # Python script version
├── Part 2/
│   ├── PA2_2.ipynb              # Autoencoder implementations
│   ├── pa2_2.py                 # Python script version
│   └── Overall_Results.json     # Evaluation metrics
├── Part 3/
│   ├── PA2_3.ipynb              # Image segmentation implementation
│   ├── pa2_3.py                 # Python script version
│   └── campus_id.pth            # Trained model weights
└── Deep Learning Optimization and Autoencoders.md
```

## 🔧 Technical Implementation

### Part 1: Optimization Algorithms

#### Line Search Methods

**1. Constant Step Size**
```
θ_{t+1} = θ_t - α∇f(θ_t)
```
- Fixed learning rate α throughout training
- Simple but requires careful tuning
- Risk of divergence or slow convergence

**2. Exact Line Search**
```
α_t = argmin_α f(θ_t - α∇f(θ_t))
```
- Optimal step size at each iteration
- Computationally expensive
- Guarantees maximum descent per step

**3. Backtracking Line Search (Armijo Condition)**
```
f(θ_t - α∇f(θ_t)) ≤ f(θ_t) - c₁α||∇f(θ_t)||²
```
- Adaptive step size with sufficient decrease condition
- Balance between computational cost and convergence
- Commonly used in practice (c₁ ≈ 0.0001)

#### Convergence Metrics
- **Gradient Norm**: ||∇f(θ_t)|| → measures proximity to optimum
- **Function Value**: f(θ_t) → tracks objective minimization
- **Iteration Count**: Number of steps to convergence
- **Contour Visualization**: Trajectory overlaid on function landscape

#### Test Function
Bivariate quadratic function:
```
f(x, y) = ax² + bxy + cy² + dx + ey + f
```
- Convex with known global minimum
- Easy gradient computation
- Clear convergence visualization

### Part 2: Autoencoder Architectures

#### Linear Autoencoder

**Architecture**:
```
Input (784) → Encoder (256→128→64) → Latent (32) → Decoder (64→128→256) → Output (784)
```

**Components**:
- **Encoder**: Progressively compresses input to latent representation
- **Bottleneck**: Low-dimensional latent space (e.g., 32 dimensions)
- **Decoder**: Reconstructs original input from latent code

**Loss Function**:
```
L = MSE(x, x̂) = 1/n Σ(xᵢ - x̂ᵢ)²
```

#### Convolutional Autoencoder

**Encoder**:
```
Conv2d → ReLU → MaxPool → Conv2d → ReLU → MaxPool → Flatten → Linear
```

**Decoder**:
```
Linear → Reshape → ConvTranspose2d → ReLU → ConvTranspose2d → Sigmoid
```

**Advantages**:
- Preserves spatial structure of images
- Fewer parameters than fully-connected networks
- Better reconstruction quality for visual data
- Translation invariance

#### Applications
1. **Dimensionality Reduction**: PCA-like compression
2. **Feature Learning**: Unsupervised representation learning
3. **Denoising**: Removing noise from corrupted inputs
4. **Anomaly Detection**: Reconstruction error for outliers
5. **Data Compression**: Efficient storage and transmission

#### Evaluation Metrics
- **Reconstruction Loss**: MSE between input and output
- **Clustering Performance**: ARI, NMI on latent representations
- **Visualization**: Original vs. reconstructed images
- **Latent Space**: t-SNE/UMAP visualization

### Part 3: Medical Image Segmentation

#### Dataset
- **Source**: Brain Tumor Segmentation (Kaggle)
- **Size**: 3,065 MRI scans with corresponding masks
- **Resolution**: 512×512 pixels
- **Task**: Binary segmentation (tumor vs. background)

#### Encoder-Decoder Architecture

**Encoder (Downsampling)**:
```
Conv2d(1→64) → ReLU → MaxPool →
Conv2d(64→128) → ReLU → MaxPool →
Conv2d(128→256) → ReLU → MaxPool
```

**Decoder (Upsampling)**:
```
ConvTranspose2d(256→128) → ReLU →
ConvTranspose2d(128→64) → ReLU →
ConvTranspose2d(64→1) → Sigmoid
```

#### Data Preprocessing
1. **Resizing**: 512×512 → 240×240 (computational efficiency)
2. **Normalization**: mean=0.5, std=0.5
3. **Augmentation**: Flips, rotations, brightness adjustments
4. **Train/Val/Test Split**: 70/15/15 ratio

#### Loss Functions
- **Binary Cross-Entropy**: Pixel-wise classification
- **Dice Loss**: Overlap-based metric for segmentation
- **Combined**: BCE + Dice for better convergence

#### Key Design Choices
- **Symmetrical Architecture**: Input and output same resolution
- **Padding**: Maintains spatial dimensions through convolutions
- **Skip Connections** (optional): U-Net style for detail preservation
- **Batch Normalization**: Stabilizes training

#### Evaluation Metrics
- **Dice Coefficient**: 2|A∩B|/(|A|+|B|)
- **IoU (Intersection over Union)**: |A∩B|/|A∪B|
- **Pixel Accuracy**: Correct pixels / Total pixels
- **Precision & Recall**: For tumor detection

## 🚀 Applications

### Optimization Methods
- **Training Neural Networks**: Foundation for SGD, Adam, RMSprop
- **Hyperparameter Tuning**: Learning rate schedules
- **Convergence Analysis**: Understanding training dynamics

### Autoencoders
- **Computer Vision**: Image compression, denoising
- **Anomaly Detection**: Fraud detection, quality control
- **Recommender Systems**: Collaborative filtering
- **Drug Discovery**: Molecular representation learning

### Medical Image Segmentation
- **Tumor Detection**: Cancer diagnosis and treatment planning
- **Organ Segmentation**: Surgical planning
- **Disease Progression**: Longitudinal analysis
- **Computer-Aided Diagnosis**: Automated medical screening

## 📚 Key Concepts

### Gradient Descent
Iterative optimization algorithm that moves parameters in the direction of steepest descent to minimize an objective function.

### Line Search
Method for determining the optimal step size in gradient-based optimization, balancing convergence speed and stability.

### Armijo Condition
Sufficient decrease condition ensuring each step reduces the objective function by a minimum amount proportional to the gradient.

### Autoencoders
Neural networks that learn to compress data into a latent representation and reconstruct the original input, enabling unsupervised feature learning.

### Latent Space
Low-dimensional representation learned by the encoder, capturing essential features of the input data.

### Semantic Segmentation
Dense prediction task that assigns a class label to every pixel in an image.

## 🎓 Learning Objectives

### Theoretical Understanding
- Optimization convergence theory and line search methods
- Unsupervised learning principles
- Encoder-decoder architectures
- Loss function design for reconstruction and segmentation

### Practical Skills
- Implementing optimization algorithms from scratch
- Building and training autoencoders in PyTorch
- Data preprocessing for medical imaging
- Model evaluation and performance analysis
- Hyperparameter tuning strategies

### Analysis & Interpretation
- Comparing convergence behaviors of different optimizers
- Visualizing learned representations in latent space
- Interpreting reconstruction quality
- Clinical relevance of segmentation results

## 📖 Mathematical Foundations

### Optimization Theory

**Gradient Descent Update**:
```
θ_{t+1} = θ_t - α_t∇f(θ_t)
```

**Armijo Condition**:
```
f(θ - αp) ≤ f(θ) - c₁α∇f(θ)ᵀp
```
where p is the search direction (typically -∇f(θ))

**Convergence Rate**:
- Linear: ||θ_t - θ*|| ≤ cλᵗ
- Superlinear: limₜ→∞ ||θ_{t+1} - θ*|| / ||θ_t - θ*|| = 0

### Autoencoder Loss

**Reconstruction Loss**:
```
L_rec = 1/N Σᵢ ||xᵢ - Decoder(Encoder(xᵢ))||²
```

**Regularization** (optional):
```
L_total = L_rec + λ||z||² (L2 on latent code)
```

### Segmentation Metrics

**Dice Coefficient**:
```
Dice = 2TP / (2TP + FP + FN)
```

**IoU (Jaccard Index)**:
```
IoU = TP / (TP + FP + FN)
```

## 🛠️ Technologies Used

### Core Libraries
- **PyTorch**: Deep learning framework
- **NumPy**: Numerical computations
- **Matplotlib**: Visualization and plotting
- **Pandas**: Data organization and tables

### Additional Tools (Part 2 & 3)
- **torchvision**: Image transformations and datasets
- **scikit-learn**: Clustering and evaluation metrics
- **PIL/OpenCV**: Image processing
- **Seaborn**: Statistical visualizations
- **KaggleHub**: Dataset downloading

### Constraints
- **Restricted Libraries**: Only specified libraries allowed
- **No AI Code Generation**: Original implementation required
- **From-Scratch Implementation**: Core algorithms implemented manually


## 📊 Expected Outcomes

### Part 1: Optimization
- Convergence plots showing iteration vs. objective value
- Gradient norm decay over iterations
- Contour plots with optimization trajectories
- Comparative table of convergence speeds

### Part 2: Autoencoders
- Reconstruction quality visualization (original vs. reconstructed)
- Latent space visualization (t-SNE/UMAP)
- Clustering metrics (ARI, NMI)
- Training curves (loss over epochs)

### Part 3: Segmentation
- Segmentation masks overlaid on MRI scans
- Dice coefficient and IoU scores
- Confusion matrix for pixel classification
- Trained model checkpoint (campus_id.pth)

## 🎯 Evaluation Criteria

### Correctness (40%)
- Proper implementation of algorithms
- Valid gradient computations
- Correct loss functions and backpropagation

### Code Quality (20%)
- Modular, reusable functions
- Clear documentation and comments
- Proper variable naming

### Analysis & Visualization (25%)
- Clear, informative plots
- Comprehensive metric reporting
- Thoughtful interpretation of results

### Depth of Understanding (15%)
- Comparison across methods
- Discussion of trade-offs
- Insights into convergence behavior

## 🌟 Advanced Extensions

### Potential Improvements
- **Part 1**: Implement more advanced optimizers (Adam, RMSprop)
- **Part 2**: Variational Autoencoders (VAEs), Denoising Autoencoders
- **Part 3**: U-Net with skip connections, attention mechanisms, 3D segmentation

## 📝 Implementation Notes

### Best Practices
- Use appropriate batch sizes for memory constraints
- Monitor training/validation loss to detect overfitting
- Save model checkpoints during training
- Normalize data for stable training
- Use GPU acceleration when available (CUDA/MPS)

### Common Pitfalls
- **Part 1**: Choosing inappropriate step sizes (too large → divergence)
- **Part 2**: Forgetting to normalize inputs (poor reconstruction)
- **Part 3**: Imbalanced classes (background >> tumor pixels)

