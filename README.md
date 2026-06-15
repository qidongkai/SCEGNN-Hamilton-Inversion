# README
## S-matrix Constrained Equivariant Graph Neural Network (SCEGNN) Implementation
This project reproduces the core algorithms and experimental workflows of the paper *S-matrix Constrained Equivariant Graph Neural Network for Hamiltonian Inversion of Kagome and Quasiperiodic Non-Hermitian Systems*. It focuses on solving the Hamiltonian inversion task for non-Hermitian quantum systems, which reconstructs microscopic Hamiltonian parameters from noisy scattering transmission spectra.

## 1. Project Overview
Traditional inversion methods like least-squares fitting suffer from multiple solutions, low computational efficiency and poor noise resistance. Conventional deep learning approaches either discard lattice topology or adopt soft physical constraints that cannot fully comply with quantum laws. To address these issues, the proposed SCEGNN framework applies **dual hard physical constraints** and a **two-stage hybrid optimization strategy**.

The framework consists of two core constrained modules: an equivariant graph neural network (GNN) encoder that preserves lattice symmetry, and a fixed S-matrix solver acting as the hard-constraint decoder. This work supports two classic lattice systems in the paper: the 48-site Kagome periodic supercell with $C_{3v}$ point group symmetry, and the 50-site Aubry-André-Harper (AAH) quasiperiodic chain with permutation invariance. Multiple levels of Gaussian noise (0%, 2%, 5%, 10%) are embedded to simulate real experimental measurement interference. All experimental settings, evaluation metrics and pipelines strictly follow the original paper.

## 2. Core Modules
The project adopts a modular design with independent functional modules to ensure clarity and maintainability:
- **Global Configuration**: Manages all hyperparameters, physical constants, lattice settings, noise levels and training rules uniformly for convenient adjustment of experimental groups.
- **Physical Solver**: A fixed, non-trainable solver implementing non-Hermitian tight-binding Hamiltonian, retarded Green’s function and S-matrix calculations based on the Fisher-Lee relation. It serves as the hard-constraint decoder that strictly follows quantum scattering laws without physical residual loss.
- **Equivariant GNN Encoder**: Implements $C_{3v}$ group equivariant layers for Kagome lattices and permutation-invariant layers for AAH chains. It embeds lattice topology and symmetry to eliminate symmetry-induced spurious solutions.
- **Integrated Model**: Combines the equivariant encoder, interface network and fixed physical decoder to build the complete end-to-end SCEGNN architecture.
- **Dataset Module**: Generates datasets via Latin hypercube sampling, constructs lattice adjacency matrices and adds graded Gaussian noise. It supports loading external experimental data in CSV format.
- **Two-Stage Optimizer**: Implements the paper’s hybrid optimization scheme: offline pre-training on GPU and online fine-tuning combining Bayesian Optimization and COBYLA algorithm on CPU.
- **Evaluation Module**: Calculates three core quantitative metrics defined in the paper to assess model performance comprehensively.

## 3. Operating Environment
### Required Python Version
Python 3.8 or above (3.9 / 3.10 recommended).

### Dependencies
All required libraries for numerical calculation, deep learning and optimization are listed below:
- `PyTorch`: Deep learning framework for graph network construction and automatic differentiation
- `NumPy`, `Pandas`: Data processing and CSV file reading
- `Scipy`: Numerical computation, matrix decomposition and COBYLA optimization
- `Scikit-learn`: Data normalization and sampling algorithms
- `Emukit`, `GPy`: Bayesian optimization implementation

Install all dependencies with the following command:
```bash
pip install torch scipy numpy pandas scikit-learn emukit GPy
```

## 4. Quick Start
### 4.1 File Preparation
Place all program files and the `SCEGNN.csv` dataset in the same root folder. The program will automatically generate synthetic datasets if the CSV file is missing.

### 4.2 Basic Configuration
All core settings are adjusted in the global configuration file:
1. **Select Lattice System**: Switch between the 48-site Kagome supercell (default) and 50-site AAH quasiperiodic chain.
2. **Set Noise Level**: Choose Gaussian noise intensity from 0.0 (0%), 0.02 (2%), 0.05 (5%) and 0.10 (10%) to match different experimental conditions.

### 4.2 Run the Program
Execute the main entry file directly in the terminal:
```bash
python main.py
```
### Running Workflow
1. Load or automatically generate lattice datasets and build topological adjacency matrices.
2. Complete offline pre-training of the encoder and interface network on GPU, and freeze network weights after convergence.
3. Perform online inversion: optimize low-dimensional latent vectors via Bayesian Optimization and COBYLA refinement on CPU.
4. Automatically calculate and output evaluation results after the test phase.

## 5. Key Parameters & Evaluation Metrics
### 5.1 Core Parameters
All physical and network parameters are consistent with the original paper:
- Physical settings: Energy range [-3.5, 3.5], 300 discrete energy points; lead coupling coefficient set to 0.1 under the wide-band approximation.
- Hamiltonian parameter ranges: On-site potential [0.3, 0.7], dissipation coefficient [0.02, 0.10], hopping amplitude [0.8, 1.2].
- Network settings: 5 equivariant GNN layers; latent dimension is 12 for Kagome and 8 for AAH chain.
- Optimization settings: Maximum 5000 epochs for offline training with 300-epoch early stopping; the multi-solution judgment threshold is set to 5% relative Euclidean distance.

### 5.2 Evaluation Metrics
Three standard metrics are used to quantify model performance:
1. **Transmission Spectrum RMSE**: Root mean square error between reconstructed and clean transmission spectra, reflecting spectral reconstruction accuracy.
2. **Parameter MAPE**: Mean absolute percentage error of Hamiltonian parameters, measuring the precision of microscopic parameter inversion.
3. **Multi-solution Degeneracy Ratio**: The proportion of repeated experiments with parameter deviation exceeding the 5% threshold, which evaluates the non-uniqueness of inversion results.

## 6. Core Methodology
### 6.1 Dual Hard Constraints
Different from soft-constraint models like Physics-Informed Neural Networks (PINNs), SCEGNN adopts two rigid physical constraints:
1. **Topological Symmetry Constraint**: The equivariant encoder hard-codes lattice point-group symmetry and permutation invariance to remove redundant solutions caused by lattice symmetry.
2. **Scattering Dynamic Constraint**: The fixed S-matrix decoder strictly complies with quantum scattering conservation laws, and no non-physical results will be generated.

### 6.2 Two-Stage Hybrid Optimization
- **Offline Pre-training**: Train the network on a large synthetic dataset to learn the mapping from transmission spectra to low-dimensional latent space (one-time computation).
- **Online Fine-tuning**: Only optimize low-dimensional latent vectors with Bayesian Optimization and COBYLA, which greatly accelerates single-sample inversion and meets real-time requirements.

### 6.3 Physical Assumption
This work adopts the wide-band limit approximation and ignores strong non-Hermitian skin effects, which is consistent with the assumptions in the original paper.

## 7. Troubleshooting
1. **Missing CSV File**: The program will automatically generate synthetic data and run normally.
2. **GPU Out-of-Memory**: Reduce the batch size in the configuration file.
3. **Slow Online Inversion**: The 23-second runtime per sample is consistent with the paper; appropriately reduce the number of optimization iterations if needed.
4. **Abnormal Results after Lattice Switch**: Restart the program to reload datasets after modifying the lattice type.

## 8. Extension Directions
Based on this baseline framework, further research can be carried out:
- Conduct ablation experiments to verify the contribution of each module.
- Extend the solver to energy-dependent self-energy and adapt to non-Hermitian skin effects.
- Add visualization for lattice structures and transmission spectra.
- Optimize solvers for large-scale lattice systems with sparse matrices.

## 9. Statement
This project is for academic research and learning only, and commercial use is prohibited. Please cite the original paper if you use this work for academic publications.
