# 10 Types of Optimizers in Machine Learning

Sorted from worst to best, where each subsequent optimizer addresses and improves upon the limitations of the previous ones.

1. **Gradient Descent (Batch GD)**  
   Uses the entire dataset to compute gradients, leading to slow convergence and high memory usage.

2. **Stochastic Gradient Descent (SGD)**  
   Updates parameters using one sample at a time, speeding up convergence but introducing high variance and oscillations.

3. **Mini-batch Gradient Descent**  
   Combines batch and SGD by using small subsets of data, balancing speed and stability while reducing noise.

4. **Momentum**  
   Adds a velocity term to accumulate past gradients, smoothing oscillations and accelerating convergence in relevant directions.

5. **Nesterov Accelerated Gradient (NAG)**  
   Improves momentum by looking ahead, correcting overshooting and providing better gradient estimates.

6. **Adagrad**  
   Adapts learning rates per parameter based on historical gradients, handling sparse data but may decay rates too aggressively.

7. **RMSprop**  
   Addresses Adagrad's rapid decay by using a moving average of squared gradients, stabilizing updates for non-stationary objectives.

8. **Adadelta**  
   Extends RMSprop with adaptive deltas, eliminating the need for a global learning rate while maintaining robustness.

9. **Adam**  
   Combines momentum and adaptive learning rates with bias correction, offering fast convergence and good generalization across tasks.

10. **Adamax**  
    A variant of Adam using infinity norm for updates, providing improved stability for certain large-scale problems.
