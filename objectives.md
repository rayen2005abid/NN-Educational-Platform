1. Objective

Develop an interactive educational platform that allows users to design, configure, train, and visualize the internal operation of a Convolutional Neural Network (CNN) implemented entirely .2. Dataset and Generalization

The platform will initially be tested using the MNIST dataset, containing images of handwritten digits from 0 to 9 (10 classes).
However, the implementation must be generic and support other labeled image datasets. The platform must automatically determine the input dimensions (height, width, and number of channels) and adapt the number of output neurons according to the number of classes. Neither input dimensions nor the number of classes should be hard-coded.
3. Functional Requirements

The platform must allow users to:
Load, preprocess, and split the dataset into training, validation, and test sets.
Dynamically design and modify the CNN architecture by configuring:
The number and order of convolutional and pooling layers.
The number of filters, kernel size, stride, and padding.
Activation functions.
Pooling types: , including window size and stride.
Flatten or Global Average Pooling before the fully connected layers.
The number of fully connected layers and neurons per layer.
An output layer with Softmax activation.
Automatically verify dimensional compatibility between consecutive layers.Select an optimization algorithm: .Configure training hyperparameters, including learning rate, batch size, number of epochs, and optimizer-specific parameters.Visualize the network architecture, convolutional filters, feature maps, activation maps, intermediate computations, tensor dimensions, and number of trainable parameters per layer.Train and evaluate the CNN, display learning curves and confusion matrices, and predict the class of a new image.Modify the architecture, optimization algorithm, or hyperparameters, retrain the network, and compare experimental results in terms of accuracy, loss, convergence speed, overfitting, and training time.
4. Technical Requirements

All CNN components must be implemented , including:
Convolutional layers.
Max, Min, and Average Pooling layers.
Activation functions.
Flatten and Global Average Pooling.
Fully connected layers and Softmax.
Loss functions.
Weight and bias initialization.
Forward propagation and backpropagation.
Optimization algorithms: Gradient Descent, Momentum, RMSprop, and Adam.
The use of predefined CNN layers, convolution and pooling operations, optimization algorithms, or automatic differentiation mechanisms provided by existing libraries is strictly prohibited.
NumPy may be used for basic mathematical and matrix operations.
The source code must be .
5. Experimental Analysis

Students must conduct comparative experiments to investigate the impact of different CNN architectures, pooling methods, optimization algorithms, and training hyperparameters.
When investigating the impact of a specific parameter, the other experimental conditions must remain identical.
Students must justify their choices and analyze the obtained results.
6. Deliverables
A fully functional interactive platform.
Complete and well-commented source code.
A concise report presenting the implementation, experiments, and comparative analysis of results.
A demonstration of the platform.
7. Evaluation Criteria
Compliance with the from-scratch implementation requirement.
Mathematical correctness and understanding of CNN operations.
Flexibility and generality of the implementation.
Quality of the interface and educational visualizations.
Justification of architectural and optimization choices.
Relevance of the experiments and interpretation of results.
Code quality, modularity, and documentation.
8. Project Submission and Defense
January 22, 2027.
 Submit the complete project, including source code and report, via Google Classroom.

Oral presentations and demonstrations of the platform will take place during the week of January 25, 2027.