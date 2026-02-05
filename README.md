<h1> Convolutional Neural Network (CNN) Image Classifier</h1>

<p>
This project implements a <strong>Deep Learning image classification model</strong> using
<strong>PyTorch</strong>. While my previous project focused on regression with tabular data,
this project leverages <strong>Convolutional Neural Networks (CNNs)</strong> to extract
spatial features from visual data.
</p>

<p>
The model is trained and evaluated on the <strong>Fashion-MNIST dataset</strong>, which
contains grayscale images of clothing items across multiple categories.
</p>

<hr>

<h2> Model Architecture</h2>

<ul>
  <li>
    <strong>Convolutional Layers</strong> –
    Learn spatial hierarchies by detecting edges, textures, and shapes.
  </li>
  <li>
    <strong>Pooling Layers (Max Pooling)</strong> –
    Reduce spatial dimensions to improve computational efficiency and limit overfitting.
  </li>
  <li>
    <strong>Fully Connected Layers</strong> –
    Transform high-level extracted features into class predictions.
  </li>
  <li>
    <strong>Softmax / CrossEntropy Loss</strong> –
    Used for multi-class classification.
  </li>
</ul>

<hr>

<h2> Technical Highlights</h2>

<ul>
  <li>
    <strong>Data Augmentation</strong> –
    Optional techniques such as rotation and horizontal flipping to improve generalization.
  </li>
  <li>
    <strong>Optimization</strong> –
    Uses <code>Adam</code> or <code>SGD</code> for efficient gradient descent.
  </li>
  <li>
    <strong>Evaluation</strong> –
    Tracks classification accuracy and visualizes training and validation loss across epochs.
  </li>
</ul>

<hr>

<h2> How to Run</h2>

<ol>
  <li>Navigate to the project directory.</li>
  <li>Install the required dependencies:</li>
</ol>

<pre><code>pip install torch torchvision matplotlib</code></pre>

<ol start="3">
  <li>Run the training script:</li>
</ol>

<pre><code>python CNN.py</code></pre>

<p>
The script will train the CNN, evaluate its performance, and generate accuracy and loss
visualizations.
</p>
