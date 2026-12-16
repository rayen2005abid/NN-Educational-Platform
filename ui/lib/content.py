"""Codex: short, accurate lessons on every component (shown in the game and the Codex page)."""
from typing import Dict, List

CODEX: Dict[str, Dict] = {
    "flatten": {"title": "Flatten", "icon": "🧱",
                "text": "Turns a stack of feature maps (C×H×W) into one long vector so that fully connected layers can read it. "
                        "It has no parameters; backpropagation just reshapes the gradient back.",
                "latex": []},
    "dense": {"title": "Fully connected layer", "icon": "🕸️",
              "text": "Every output neuron looks at every input: y = xW + b. It has (in × out) + out parameters, "
                      "which explodes quickly for images, and it ignores where a pixel is.",
              "latex": [r"y = xW + b", r"\frac{\partial L}{\partial W} = x^{\top}\,\delta,\quad \frac{\partial L}{\partial x} = \delta\,W^{\top}"]},
    "softmax": {"title": "Softmax + cross-entropy", "icon": "🎯",
                "text": "Softmax turns the final scores into probabilities that sum to 1. With cross-entropy loss the gradient "
                        "w.r.t. the scores collapses to the beautiful (p − y)/N.",
                "latex": [r"p_k=\frac{e^{z_k-\max z}}{\sum_j e^{z_j-\max z}}", r"L=-\frac1N\sum_n \log p_{n,y_n}",
                          r"\frac{\partial L}{\partial z}=\frac{p-y}{N}"]},
    "conv": {"title": "Convolution", "icon": "🔍",
             "text": "A small kernel slides over the image; each output pixel is a dot product between the kernel and the window "
                     "under it. The SAME weights are reused everywhere (weight sharing), so the layer detects a pattern wherever it appears. "
                     "Try it in the Convolution Lab below.",
             "latex": [r"y_{f,i,j}=b_f+\sum_{c,u,v} W_{f,c,u,v}\;x_{c,\,is+u-p,\,js+v-p}",
                       r"H_{out}=\left\lfloor\frac{H+2p-k}{s}\right\rfloor+1",
                       r"\text{params}=F\cdot C\cdot k^2+F"]},
    "receptive_field": {"title": "Receptive field", "icon": "👁️",
                        "text": "How many input pixels influence one neuron. It grows with every kernel and pooling layer, "
                                "which is why deeper CNNs 'see' larger shapes. The builder shows it per layer.",
                        "latex": [r"r_{l}=r_{l-1}+(k_l-1)\prod_{i<l}s_i"]},
    "maxpool": {"title": "Max pooling", "icon": "🔶",
                "text": "Keeps the strongest response in each window. Gives small shifts tolerance and shrinks the maps. "
                        "In backprop the gradient flows only to the winning pixel.",
                "latex": [r"y=\max_{(u,v)\in\text{window}} x_{u,v}"]},
    "avgpool": {"title": "Average pooling", "icon": "🌫️",
                "text": "Averages each window: smoother, keeps background information. The gradient is shared equally (1/k²) "
                        "among the window pixels.", "latex": [r"y=\frac{1}{k^2}\sum x_{u,v}"]},
    "minpool": {"title": "Min pooling", "icon": "🔷",
                "text": "Keeps the weakest response. Rare in practice (it highlights dark features), but it is the mirror "
                        "image of max pooling and a good experiment.", "latex": [r"y=\min x_{u,v}"]},
    "gap": {"title": "Global average pooling", "icon": "🌐",
            "text": "Replaces each whole feature map by its mean. Far fewer parameters than Flatten + Dense and independent "
                    "of the image size, at the price of losing spatial layout.",
            "latex": [r"y_c=\frac1{HW}\sum_{i,j}x_{c,i,j}"]},
    "gd": {"title": "Gradient descent", "icon": "⛰️",
           "text": "Step downhill along the gradient of the loss, computed on a mini-batch.",
           "latex": [r"w\leftarrow w-\eta\,g"]},
    "momentum": {"title": "Momentum", "icon": "🎳",
                 "text": "Keeps a velocity: steps accumulate in consistent directions and damp oscillations.",
                 "latex": [r"v\leftarrow\mu v-\eta g,\qquad w\leftarrow w+v"]},
    "rmsprop": {"title": "RMSprop", "icon": "📉",
                "text": "Divides each step by a running RMS of recent gradients, so every weight gets its own step size.",
                "latex": [r"s\leftarrow\rho s+(1-\rho)g^2,\qquad w\leftarrow w-\eta\frac{g}{\sqrt{s}+\epsilon}"]},
    "adam": {"title": "Adam", "icon": "🚀",
             "text": "Momentum + RMSprop with bias correction. A robust default: converges quickly with little tuning.",
             "latex": [r"m\leftarrow\beta_1m+(1-\beta_1)g,\quad v\leftarrow\beta_2v+(1-\beta_2)g^2",
                       r"w\leftarrow w-\eta\,\frac{m/(1-\beta_1^t)}{\sqrt{v/(1-\beta_2^t)}+\epsilon}"]},
    "overfitting": {"title": "Overfitting", "icon": "🪞",
                    "text": "The network memorises the training images (train accuracy ↑) but fails on new ones "
                            "(validation accuracy flat or ↓). Fight it with fewer parameters, more data, early stopping or weight decay.",
                    "latex": []},
    "weight_decay": {"title": "Weight decay (L2)", "icon": "⚖️",
                     "text": "Adds a penalty that pulls weights toward 0, which limits how sharply the model can fit noise.",
                     "latex": [r"L_{total}=L+\frac{\lambda}{2}\lVert W\rVert^2\;\Rightarrow\; g\leftarrow g+\lambda W"]},
    "generalization_gap": {"title": "Generalisation gap", "icon": "📏",
                           "text": "train accuracy − validation accuracy. A large gap means the model learned the training set, "
                                   "not the task.", "latex": []},
    "channels": {"title": "Input channels", "icon": "🎨",
                 "text": "A grayscale image has 1 channel, a colour image 3. The first convolution simply gets filters of depth C; "
                         "nothing else in the network changes. The platform reads C, H and W from the data.",
                 "latex": [r"W\in\mathbb{R}^{F\times C\times k\times k}"]},
    "init": {"title": "Weight initialisation", "icon": "🌱",
             "text": "Start too small and signals vanish; too large and they explode. He init (variance 2/fan_in) suits ReLU; "
                     "Xavier (2/(fan_in+fan_out)) suits tanh/sigmoid.",
             "latex": [r"W\sim\mathcal N\!\left(0,\tfrac{2}{\text{fan\_in}}\right)"]},
    "mnist": {"title": "MNIST", "icon": "✍️",
              "text": "70,000 handwritten digits, 28×28 grayscale, 10 classes. Our subset keeps classes balanced so a NumPy CNN "
                      "can train in seconds.", "latex": []},
    "capacity": {"title": "Model capacity", "icon": "🏋️",
                 "text": "More parameters can fit more complex functions, but need more data and time and overfit easily. "
                         "The best architecture is the smallest one that does the job.", "latex": []},
}

CODEX_ORDER: List[str] = ["flatten", "dense", "softmax", "conv", "receptive_field", "maxpool", "avgpool", "minpool", "gap",
                          "channels", "init", "gd", "momentum", "rmsprop", "adam", "overfitting", "generalization_gap",
                          "weight_decay", "capacity", "mnist"]

KERNELS = {
    "Identity": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    "Edge (Laplacian)": [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
    "Vertical edges (Sobel x)": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "Horizontal edges (Sobel y)": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    "Blur (box)": [[1 / 9] * 3] * 3,
    "Sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
}


# Words whispered to the Codex (easter egg): lower-case word -> (title, text)
SECRETS = {
    "backprop": ("The Secret of Backprop", "It is just the chain rule, applied patiently from the loss back to every weight. "
                 "Nothing more. Nothing less. That patience is the whole trick."),
    "gradient": ("The Hiker's Parable", "Descending a foggy mountain, you only feel the slope under your feet. "
                 "You step downhill, again and again. That is gradient descent."),
    "relu": ("Rectified Truth", "max(0, x): the cheapest non-linearity ever invented, and the reason deep nets became trainable."),
    "overfit": ("The Tale of the Parrot", "A network that memorises the training set is a parrot, not a student. "
                "Test it on a sentence it has never heard."),
    "lenet": ("1998", "A tiny convolutional network read millions of bank cheques. You are building its grandchild."),
    "42": ("The Ultimate Answer", "The question remains unknown, but the seed is 42."),
    "duck": ("🦆", "Quack. (Explaining your code to the duck found the bug. As usual.)"),
    "turing": ("Can Machines Think?", "Turing swapped that question for a game. You swapped it for a confusion matrix."),
    "hello": ("Hello, World", "print('Hello, Forge!')  # the first program of every pilot"),
}
