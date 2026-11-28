# Adversarial Robustness in Traffic Sign Classification

This project explores the performance and adversarial robustness of a Convolutional Neural Network (CNN) integrated with a Spatial Transformer Network (STN) for traffic sign classification using the German Traffic Sign Recognition Benchmark (GTSRB) dataset.

Two training approaches are investigated: conventional training and adversarial training. The Fast Gradient Sign Method (FGSM) is implemented to generate adversarial examples and evaluate the model's vulnerability to input perturbations of varying strengths. Adversarial training is subsequently employed by incorporating adversarial examples into the training process to investigate improvements in model robustness.

The project also examines the trade-off between classification accuracy on clean images and resilience against adversarial attacks.

## Key Features

- Custom CNN architecture with an integrated Spatial Transformer Network.
- Traffic sign classification across 43 classes.
- FGSM adversarial attack implemented using input gradients.
- Adversarial training using a combination of clean and adversarial examples.
- Model optimization using NAdam and Cross Entropy Loss.
- Early stopping and best-model checkpointing.
- Evaluation across multiple adversarial perturbation strengths.
- Visualization of adversarial examples and accuracy-versus-epsilon plots.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Pillow

## Experiments

1. **Standard Training:** Train and evaluate the CNN-STN architecture on clean traffic sign images and investigate its vulnerability to FGSM attacks.
2. **Adversarial Training:** Incorporate FGSM-generated adversarial examples into the training process and evaluate classification performance and adversarial robustness.

For adversarial training, clean and adversarial losses are combined using a weighted loss function:

L = ((1- alpha) * clean_loss + alpha * adv_loss)

The current experiment uses **alpha = 0.5**, giving equal weight to the clean and adversarial losses.

## Results

Both models were evaluated on the same test set of 12,630 images using identical FGSM perturbation strengths.

### Clean Test Accuracy

| Model | Test Accuracy |
|---|---:|
| Standard Training | **96.54%** |
| Adversarial Training | 87.09% |

### FGSM Robustness Evaluation

| Epsilon | Standard Model | Adversarial Model |
|---:|---:|---:|
| 0.00 | **96.54%** | 87.09% |
| 0.05 | 26.64% | **76.05%** |
| 0.10 | 12.38% | **44.47%** |
| 0.15 | 7.84% | **29.60%** |
| 0.20 | 5.23% | **21.39%** |

The results demonstrate a trade-off between clean classification accuracy and adversarial robustness. The standard model achieves higher accuracy on clean images, whereas adversarial training substantially improves performance under FGSM attacks.

At epsilon = 0.05, adversarial training improves test accuracy by 49.41 percentage points compared with standard training. This highlights the effectiveness of incorporating adversarial examples into the training process.

## Future Work

Several extensions could be explored to further investigate model performance and adversarial robustness:

- **Experiment with different alpha values:** Investigate how the relative contribution of clean and adversarial losses affects the trade-off between clean accuracy and robustness. For example, experiment with alpha values of 0.25, 0.5, and 0.75.
- **Explore different training epsilon values:** Evaluate how the strength of adversarial perturbations used during training influences robustness at different attack strengths.
- **Implement additional adversarial attacks:** Extend the evaluation beyond FGSM by investigating stronger attacks such as Projected Gradient Descent (PGD) and Basic Iterative Method (BIM).
- **Evaluate alternative adversarial training strategies:** Investigate different loss functions and adversarial training approaches to improve robustness while retaining clean classification accuracy.
- **Experiment with data augmentation:** Explore whether transformations such as rotation, translation, scaling, and brightness adjustments can improve generalization and robustness.
- **Investigate different model architectures:** Compare the CNN-STN architecture with alternative CNN architectures to understand the effect of spatial transformation on classification performance and adversarial robustness.

## References

1. **FGSM – Adversarial Examples**

   Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). *Explaining and Harnessing Adversarial Examples.* International Conference on Learning Representations (ICLR).

   [Research Paper](https://arxiv.org/abs/1412.6572)

2. **Spatial Transformer Networks**

   Jaderberg, M., Simonyan, K., Zisserman, A., & Kavukcuoglu, K. (2015). *Spatial Transformer Networks.* Advances in Neural Information Processing Systems (NeurIPS), 28, 2017–2025.

   [Research Paper](https://arxiv.org/abs/1506.02025)

3. **German Traffic Sign Recognition Benchmark (GTSRB)**

   Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2011). *The German Traffic Sign Recognition Benchmark: A multi-class classification competition.* Proceedings of the 2011 International Joint Conference on Neural Networks (IJCNN), 1453–1460.

   [Research Paper](https://doi.org/10.1109/IJCNN.2011.6033395)

   [Official Dataset Website](https://benchmark.ini.rub.de/)

## Objective

The primary objective is to investigate the vulnerability of deep learning-based image classifiers to adversarial attacks and explore adversarial training as a potential approach to improving model robustness.
