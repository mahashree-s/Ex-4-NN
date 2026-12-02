
<H3>ENTER YOUR NAME: MAHASHREE S</H3>
<H3>ENTER YOUR REGISTER NO.: 212225230163</H3>
<H3>EX. NO.4</H3>
<H3>DATE:19-11-2026</H3>
<H1 ALIGN =CENTER>Implementation of MLP with Backpropagation for Multiclassification</H1>
<H3>Aim:</H3>
To implement a Multilayer Perceptron for Multi classification
<H3>Theory</H3>

A multilayer perceptron (MLP) is a feedforward artificial neural network that generates a set of outputs from a set of inputs. An MLP is characterized by several layers of input nodes connected as a directed graph between the input and output layers. MLP uses back propagation for training the network. MLP is a deep learning method.
A multilayer perceptron is a neural network connecting multiple layers in a directed graph, which means that the signal path through the nodes only goes one way. Each node, apart from the input nodes, has a nonlinear activation function. An MLP uses backpropagation as a supervised learning technique.
MLP is widely used for solving problems that require supervised learning as well as research into computational neuroscience and parallel distributed processing. Applications include speech recognition, image recognition and machine translation.
 
MLP has the following features:

Ø  Adjusts the synaptic weights based on Error Correction Rule

Ø  Adopts LMS

Ø  possess Backpropagation algorithm for recurrent propagation of error

Ø  Consists of two passes

  	(i)Feed Forward pass
	         (ii)Backward pass
           
Ø  Learning process –backpropagation

Ø  Computationally efficient method

![image 10](https://user-images.githubusercontent.com/112920679/198804559-5b28cbc4-d8f4-4074-804b-2ebc82d9eb4a.jpg)

3 Distinctive Characteristics of MLP:

Ø  Each neuron in network includes a non-linear activation function

![image](https://user-images.githubusercontent.com/112920679/198814300-0e5fccdf-d3ea-4fa0-b053-98ca3a7b0800.png)

Ø  Contains one or more hidden layers with hidden neurons

Ø  Network exhibits high degree of connectivity determined by the synapses of the network

3 Signals involved in MLP are:

 Functional Signal

*input signal

*propagates forward neuron by neuron thro network and emerges at an output signal

*F(x,w) at each neuron as it passes

Error Signal

   *Originates at an output neuron
   
   *Propagates backward through the network neuron
   
   *Involves error dependent function in one way or the other
   
Each hidden neuron or output neuron of MLP is designed to perform two computations:

The computation of the function signal appearing at the output of a neuron which is expressed as a continuous non-linear function of the input signal and synaptic weights associated with that neuron

The computation of an estimate of the gradient vector is needed for the backward pass through the network

TWO PASSES OF COMPUTATION:

In the forward pass:

•       Synaptic weights remain unaltered

•       Function signal are computed neuron by neuron

•       Function signal of jth neuron is
            ![image](https://user-images.githubusercontent.com/112920679/198814313-2426b3a2-5b8f-489e-af0a-674cc85bd89d.png)
            ![image](https://user-images.githubusercontent.com/112920679/198814328-1a69a3cd-7e02-4829-b773-8338ac8dcd35.png)
            ![image](https://user-images.githubusercontent.com/112920679/198814339-9c9e5c30-ac2d-4f50-910c-9732f83cabe4.png)



If jth neuron is output neuron, the m=mL  and output of j th neuron is
               ![image](https://user-images.githubusercontent.com/112920679/198814349-a6aee083-d476-41c4-b662-8968b5fc9880.png)

Forward phase begins with in the first hidden layer and end by computing ej(n) in the output layer
![image](https://user-images.githubusercontent.com/112920679/198814353-276eadb5-116e-4941-b04e-e96befae02ed.png)


In the backward pass,

•       It starts from the output layer by passing error signal towards leftward layer neurons to compute local gradient recursively in each neuron

•        it changes the synaptic weight by delta rule

![image](https://user-images.githubusercontent.com/112920679/198814362-05a251fd-fceb-43cd-867b-75e6339d870a.png)

<H3>Algorithm:</H3>

Import the required Python libraries such as Pandas, NumPy, Matplotlib and Scikit-learn.



Load the Dry Bean dataset using the read_csv() function.



Separate the 16 input features into variable X and the target class into variable y.



Divide the dataset into training and testing sets using an 80:20 ratio with stratified sampling.



Apply StandardScaler() to normalize the input features.



Create an MLP classifier with three hidden layers using the ReLU activation function.



Train the MLP model using the backpropagation algorithm.



Predict the class labels for the testing dataset.



Calculate the accuracy, confusion matrix and classification report.



Visualize the confusion matrix and training loss curve using graphs.
<H3>Program:</H3> 

```python

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv("Dry_Bean_Dataset.csv")

print("Dataset:")
print(data.head())

print("\nDataset Shape:", data.shape)
print("\nClass Distribution:")
print(data["Class"].value_counts())

X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=0.0001,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=30,
    random_state=42
)

mlp.fit(X_train, y_train)

predictions = mlp.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nPredicted Values:")
print(predictions)

print("\nAccuracy:", accuracy * 100, "%")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, predictions)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

plt.figure(figsize=(9, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=mlp.classes_,
    yticklabels=mlp.classes_
)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("MLP Confusion Matrix")
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(mlp.loss_curve_)
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("MLP Training Loss Curve")
plt.grid(True)
plt.show()


```

<H3>Output:</H3>

<img width="635" height="438" alt="image" src="https://github.com/user-attachments/assets/24213fb1-7ead-458b-b79c-f98174184219" />


<img width="902" height="572" alt="image" src="https://github.com/user-attachments/assets/b9ec1a87-26b6-4bff-91b3-df86fd6efff5" />

<img width="729" height="423" alt="image" src="https://github.com/user-attachments/assets/e338ba62-2f74-43e0-9ab5-9091c846d883" />


<H3>Result:</H3>
Thus, the Multilayer Perceptron (MLP) was successfully implemented using the backpropagation algorithm for multiclass classification on the Dry Bean dataset. The performance was evaluated using accuracy, confusion matrix, classification report and training loss curve.
