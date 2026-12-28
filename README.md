# Quickstart(XOR)
```python
# Assuming simpleneuron is above
# Creating a 2-4-1 network
network = Info()
i = [InputNeuron(network) for _ in range(2)]
h = [HiddenNeuron(network, 1, activation = gelu()) for _ in range(4)]
o = OutputNeuron(network, activation = sig())
network.xavier()
TD = [
    [[0,0],[0,1],[1,0],[1,1]],
    [[0],[1],[1],[0]]
]
trainer = Trainer(network, TD, loss = MSE(), optimizer = SGD(), lr = 0.5)
trainer.train(epochs = 500, batch_size = 4, print_error = False)
# Testing!
for x, expected in zip(TD[0], TD[1]):
    network.inputs(x)
    pred = network.outputs()[0]
    print(f"Result for {x}")
    print(f"Prediction: {pred} ({round(pred)})\nTrue: {expected[0]}\n")

# A possible output:
"""
Result for [0, 0]
Prediction: 0.1481872286414934 (0)
True: 0

Result for [0, 1]
Prediction: 0.9047692489041652 (1)
True: 1

Result for [1, 0]
Prediction: 0.9218399471595469 (1)
True: 1

Result for [1, 1]
Prediction: 0.09194332044613265 (0)
True: 0


"""
```
# simpleneuron
Wow.... _you're here!_ Anyways

I made this, my project can **make ML easy but is slow**

Lets get into the details, View module on pypi at [simpleneuron](https://pypi.org/project/simpleneuron/0.1.0/)

**VERY IMPORTANT: THIS IS SLOWER THAN OTHER ML PROJECTS DUE TO NOT USING MATRICES**

## Features

1. **Simplicity:** Its very ***easy*** to _make_ and **train** Networks here
2. **Difference:** My project works with **Individual Neurons**, not entire layers
3. **Extending:** **You can make your own activation, loss and optimizer classes and my project will accept it!** *more on that later*
4. **No external dependencies:** The only dependencies are `math` and `random`
5. **Minimal:** I dont know what _minimal_ is but this is **364** lines long(including comments)

**Lets get started on the docs now**. _where do i start?_

# Available classes
## Info()
This is a **God Object** required to create a neural network here. **VERY IMPORTANT**

It seperates different networks, stores info for all the neurons and important info for you(eg, weights)

### Instantiation
Constructor: `Info()`

```python
# Example

T = Info()
```
There is nothing in the constructor.

_Part 1 out of 5 complete_ for a neural network.
### Methods
This is not the right time to talk about them...

*Info methods are near the end of the docs...*

*To understand them you need the context of everything here*

## InputNeuron(infoInstance, input)
**Very Simple!** _literally_ just an _input neuron_

The start of ***every neuron network***

### Instantiation
Constructor: `InputNeuron(InfoInstance, input = 1)`

**Defaults**: input = 1

```python
# Example
T = Info()

# Way 1: Single
inputN = InputNeuron(T, 5)
# an input neuron with input 5

# OR

#Way 2: List
inputN2 = [InputNeuron(T, 2), InputNeuron(T, 5), InputNeuron(T, 8)]
```
***yes, both ways can still connect to other neurons automatically via T***

_Part 2 out of 5 complete_ for a neural network
### Methods

1. **.change_input(num):** Changes the value of the input neuron, ***even the name tells you what it does***

### Properties
* .num: The input value stored in the neuron
* .index: a 0-based count of how much input neurons existed when this object was made.
* .Transmittor: The neuron's God object Info instance

Writing docs for this is really hard...

# Activations!
Activation functions are useful for making networks **learn better**

You put _Activation functions_ in the Constructors of ***hidden and output neurons***

**NOTE: anything that accepts an activation accepts INSTANCES, not a class**
## Custom activations
**Interesting...** in an neural network project?

**they have a blueprint**, _follow it_ and you get a ***Custom Activation function***(class) you can put into _hidden and output_ neurons!

**How to make them:**

```python
# Blueprint
class ActivationName:
    def __call__(self, x):
        # Activation formula/code here
        #return float or int
    def derivative(self, x):
        # Activation derivative formula/code here
        #return float or int

# Example: relu activation
class relu:
    def __call__(self, x):
        return max(0, x)
    def derivative(self, x):
        return 0 if x < 0 else 1
```
*Thats it!* also `__init__` is optional.

## Builtin Activations
*I give you* 4 free activations!

**Activations:**

1. `NACT()`: linear activation in disguise, stands for No Activation
2. `gelu()`: gelu activation
3. `sig()`: sigmoid activation(unsafe for large negative numbers, `sigmoid` is available for safe sigmoid implementations)
4. `relu()`: relu activation

Make you own _activations_ if you want more, **except Softmax, that cant exist**

> [!WARNING]
> **Softmax and any function like softmax cannot work here...**, This project has a **Softmax Function(not a Softmax class)**
>
> A function like Softmax means a function(or class) that **accepts and returns a list**

## Softmax Function
This is a **relatively simple function**.

This takes in an **List of int or float** and **returns a list of probabilities where all numbers add up to 1(or approximately 1)**

```python
# Example
list = [4,56,32,78,4]
print(softmax(list))
# Output: [7.28129017629055e-33, 2.7894680920908113e-10, 1.0530617354616329e-20, 0.9999999997210531, 7.28129017629055e-33]
# The sum of that list is 0.9999999999999999(approximately 1)
```

# Keys

Each **Hidden Neuron and Output neuron** have a unique key, used to access _important info_

> [!WARNING]
> **NEVER CHANGE A NEURON'S _UNIQUE KEY_**, ***if you want a working network***

## Format
Each key has a simple format, mabye **Return after you have read HiddenNeuron?**

### Hidden Neurons
**{tier}-{amount of hidden neuron on creation + 1}H**

```python
#Examples
# Tier 2, 5 hidden neurons when created

print("2-6H")

# Tier 1, 0 hiddens when created

print("1-1H")
```
### Output Neurons
**{amount of output neurons on creation + 1}O**

```python
# Examples
# 0 output neurons on creation

print("1O")

# 10 output neurons on creation

print("11O")
```
# Available Classes con't
## HiddenNeuron(InfoInstance, tier, bias, activation)
A **simple hidden neuron!**

A hidden layer is quite important

**NOTE: tier just means layer**

### Instantiation
Constructor: `HiddenNeuron(InfoInstance, tier, bias = 0, activation = NACT())`

**Defaults:** bias = 0, activation = NACT()

```python
# Example
T = Info()
inputN = InputNeuron(T, 4)

# Way 1: Single
hiddenN = HiddenNeuron(T, 1)

# Way 2: List(Works on any list)
hiddenN2 = [HiddenNeuron(T, 1) for _ in range(6)]
# Creates 6 hidden neurons in layer/tier 1
```
> **i recommend you use Way 2/List because its way easier to make layers and is needed when training** 

Also all the hidden neurons in the example ***automatically*** connected to the *Input neuron!*

_Part 3 out of 5 complete_ for a neural network

### Methods
1. **.calculate_num():** Calculates the output of the hidden neuron and returns the result.
2. **.create_weights:** Returns a list of ones, size is equal to the amount of weights in the neuron
3. **.xavier_H():** Xavier init for **ONLY THIS NEURON**(Sets weights)
4. **.update_inputs():** Updates inputs(extracts the correct inputs from Info god Object)
5. **.update_weights():** Updates weights(extracts the correct weights from Info god Object)
6. **.get_key(), .get_num(), .get_weights(), .get_inputs():** self-explainatory. Returns neurons key, .num, .weights and .inputs respectively.

### Properties
1. **.bias:** The bias on the hidden neuron, **Changing directly wont do anything**, unless you used `.change_input()` to reload the network
2. **.weights:** Weights inside hidden neuron, **Changing wont do anything**
3. **.inputs:** an array containing the inputs for this neuron, **Changing does nothing**
4. **.num:** Value stored inside the hidden neuron
5. **.num_pre_act:** Value stored in hidden neuron **BEFORE ACTIVATION**
6. **.NNWI:** Stands for ***next neuron weight index***, stores the index of which weight in the next neuron is from this neuron.
7. **.index:** _Functions the same_ as .index from `InputNeuron` but for hidden neurons, for all tiers
8. **.key:** Stores the neuron's **unique key**!
9. **.tier:** Stores the neuron's *current tier/layer*, **its best this isnt changed**
10. **.activation:** The hidden neuron's _activation instance_
11. **.Transmittor:** The **Info god object this neuron is connected to**
12. **.residuals:** **A list of neuron instances** that connnect to this neuron via residual connections

**Hiddem Neuron tier cannot be less than 1**

###### so tiring

## OutputNeuron(InfoInstance, bias = 0, activation = NACT())
***FINALLY***, output neuron! Very simple, it has the output of your network!

Output neurons are the end of your network.

### Instantiation
Constructor: `OutputNeuron(InfoInstance, bias = 0, activation = NACT())`

**Defaults:** bias = 0, activation = NACT()

```python
# Example
T = Info()
inputN = InputNeuron(T, 5)
hiddenN = [HiddenNeuron(T, 1) for _ in range(5)]

Way 1: Single
outputN = OutputNeuron(T)

# OR

# Way 2: List
outputN2 = [OutputNeuron(T) for _ in range(4)]
```
_Part 4 out of 5 complete_ for a neural network

**PERSONALLY** i recommend output neurons to be created via Way 1, easier to manage

_YES_, it all somehow connects

_You can stop here IF_ you dont want your network to be trained...

lets continue

### Methods(meaningful)
1. **.calculate_output:** **Call this method for the output neuron output**
2. **.create_weights(), .update_weights(), .update_inputs():** Works the same as the ones in `HiddenNeuron`
3. **.xavier_O():** Xavier init for **THIS NEURON ONLY**
4. **.get_weights:** Returns the .weights of this neuron

### Properties
1. **.activation:** Stores the neurom's activation instance
2. **.Transmittor:** Stores the neuron's **Info God Object**
3. **.tier:** Stores the maximum tier of the hidden neuron layers, **why is this here??**
4. **.num:** Stores the output value of the neuron, **.calculate_output() must be called first before using**
5. **.num_pre_act:** Stores the pre activation output of the neuron, **.calculate_output() must be called forst before using**
6. **.residual:** **A list of neuron instances** that connect to this neuron via **residual connections**
7. **.bias:** The bias for this neuron, **Changing directly doesnt do anything**
8. **.inputs:** An array containing the inputs for this neuron, **Changing does nothing**
9. **.weights:** An array containing of the weights for this neuron, **Changing does nothing**
10. **.index:** A zero based count of how much **output neurons** _existed_ upon creation of this neuron
11. **.key:** Stores the neuron's ***Unique Key***
### NOTE
**ALL WEIGHTS START AS 1**

# Losses!
Before we go into _training_, you need to know **losses and optimizers**

Lets start with losses.

A **Loss Function** determines how _wrong_ your network predictions are **compared** to the _actual, true/expected_ value.

**Loss** is the output of your **Loss Function**

**NOTE 2: Anything that accepts a loss accepts an INSTANCE, not a class**
## Custom Losses
**Custom Losses?!?!** thats _definately new_

**They have a blueprint!** Just _follow it_ and a **Custom Loss Function** will be _created!!_

***How to make them:***

```python
# Blueprint
class LossName:
    def __call__(self, pred, true):
        # Loss code here
        # return float or int
    def derivative(self, pred, true):
        # Loss derivative code here(dLoss / dPred)
        # return float or int

# Example
class MSE:
    def __call__(self, pred, true):
        return 0.5 * (true - pred) ** 2
    def derivative(self, pred, true):
        return pred - true
```
**IMPORTANT: for the derivative, you put the derivative with respect to PREDICTION(dLoss / dPred)**

**pred means prediction**

_Thats it_, `__init__` is still optional!
## Builtin Losses
**There is only 1 builtin loss**

1. `MSE()`: Mean squared error loss

_If_ you want **MORE** losses, _make them yourself using the blueprint_

> ~~What a powerful module(You'll see soon enough)~~

# Optimizers!
_Ahh yes,_ the **Most important** part of training: ***Actually updating the weights***

An **Optimizer** is an _algorithm_ that updates the **Weights and Biases** of your _network_ to **minimize loss**

**NOTE 3: Anything that accepts an Optimizer accepts an INSTANCE, not a class**
## Custom Optimizers
**Dont be surprised by custom Optimizers**

They have _a_ ***Blueprint***

**How to make them:**

```python
# Blueprint
class OptimizerName:
    def __call__(self, batch_gradient, lr, neuron):
       # Optimizer weight update code here
       # return float or int(positive number for gradient descent)
    def bias_update(self, bias_gradient, lr, neuron):
       # Optimizer bias update code here
       # return float or int(positive number for gradient descent)

# Example
class SGD:
    def __call__(self, batch_gradient, lr, neuron):
        return lr * batch_gradient
    def bias_update(self, bias_gradient, lr, neuron):
        return lr * bias_gradient
```
**REMEMBER:**

1. **lr** means **learning rate**
2. **key** is the unique neuron _key_(Only **useful in stateful optimizers**)
3. Returning a **positive number** gives you _gradient descent_
4. Returning a **negative number** gives you _gradient ascent_
5. `__init__` is always **optional**

## Builtin Optimizers
**1 Free Optimizer** to get you started

1. SGD(): Shocastic Gradient Descent optimizer

*Want more?* make your own optimizers

Its time for the most _interesting part_, **TRAINING!!**
# Trainer(InfoInst, TD, loss, optimizer, lr)
**_FINALLY_, training!**

The _most interesting_ part of **Neural Networks**

**The most complex part of this section is the constructor**, _so pay **CLOSE** attention to the instantiation **AND** constructor section_

## Constructor
now _that's_ a long constructor! **Lets go through it**

### InfoInst
**Just the Required Info instance**, self-explainatory _if_ you were reading the **docs**

### TD
**TD** stands for **Training Data**

**Default: TD = [[]] (NEVER leave this blank)**

This requires a **3D list(Cube) of Training data**

_specifically_:

```python
TD = [
    [[1], [2], [3]], # Lets call this section Inputs
    [[2], [4], [6]] # And call this Outputs
]
# NOTE: the 2 Matrices dont have names...
```
for the Matrix we are calling **Inputs**, the lists inside it are the **inputs for the network _during Training_**

**IMPORTANT: The size of the lists inside the Inputs Matrix must be equal to the amount of Input Neurons inside neurons**

```python
# Example
neurons = [
    [i1], [h1], [o1]
]
# Then
TD = [
    [[1], [2], [3]],
    [[2], [4], [6]]
]
# Number of Input Neurons: 1
# TD accepted due to len(Inputs[0]) == 1
```
For the Matrix called **Outputs**, the lists inside it are the **Expected outputs for the network for the network inputs at the same index as the outputs in each Matrix**

```python
# Example
TD = [
    [[1], [2], [3]],
    [[2], [4], [6]]
]
# Index 0: input 1 -> expected output 2
# Index 1: input 2 -> expected output 4
# Index 2: input 3 -> expected output 6
```
**IMPORTANT: the size of the lists inside the Outputs Matrix must be equal to the amount of output neurons inside neurons**
```python
neurons = [
    [i1, i2], [h1], [o1, o2]
]

TD = [
    [[1,2], [3,4], [5,6]],
    [[3,2], [7, 12], [11, 30]]
]
# TD accepted
# Number of Output Neurons: 2
# len(Outputs[1]) == 2
```
### loss
**Default: loss = MSE()**

This parameter accepts a **Loss class instance to use as the loss function during Training**

### optimizer
**Default: optimizer = SGD()**

This parameter accepts an **Optimizer class instance to use as the Optimizer during Training**

### lr
**Default: lr = 0.0001**

**One of the Most important parts of Training: Learning rate!**

Learning rate affects **how fast and how much a Neural Neutwork learns during Training**

If your lr is:

1. **Too Small:** Network wont learn much and not fast enough
2. **Too Large:** Network will oscillate between it's prediction being greater than and less than the expected output
3. **Perfect:** Network will learn effectively

And thats everything for Trainer's constructor!

## Instantiation
Constructor: No need for this now

```python
# Setup
T = Info()
i1 = InputNeuron(T)
h1 = [HiddenNeuron(T, 1, activation = relu()) for _ in range(3)]
o1 = OutputNeuron(T)
TD = [
    [[x] for x in range(50)],
    [[2 * x] for x in range(50)]
]

# Example
t = Trainer(T, TD, MSE(), SGD(), 5e-8)
```
## Method: .train(epochs, batch_size, print_error)
**Defaults: epochs = 100, batch_size = 32, print_error = False**

**Epochs:** This is how many times to _go through **ALL**_ the **Training data**

**Batch size:** This is How much **Training data** to _go through_ **BEFORE** updating network weights

anyways....

This method will _Train your neural network_ based on **Your Training data from your `Trainer` Constructor** and the other things from the **constructor**

Also `print_error` will print the network error at the end of that **Epoch**

```python
# Example: Training a network to do 2x
# Setup
T = Info()
i = InputNeuron(T)
o = OutputNeuron(T)
TD = [
    [[x] for x in range(20)],
    [[2 * x] for x in range(20)]
]
t = Trainer(T, TD, lr = 0.01)
t.train(300, 5)
i.change_input(7)
print(o.calculate_output())
# Output: 14.003312798278593
# 7 * 2 = 14.....
```
**NOTES: Trainer doesnt preserve input, after training, use .change_input()**
# Info con't
## Methods
### .xavier()
**A very simple to undertstand method**

this does _Xavier init_ on your network weights

He init isnt here, mabye you could make that yourself?

**NOTE: CALL .xavier() WHEN YOU ARE FINISHED WITH MAKING ALL OF YOUR NEURONS**

.xavier() does its weight init on preexisting neurons.

**NOTE 2: Calling .xavier() twice reinitalizes ALL weights**

```python
# Example: Training a network to do 2x
# Setup
T = Info()
i = InputNeuron(T)
h1 = [HiddenNeuron(T, 1) for _ in range(5)]
o = OutputNeuron(T)
print(o.calculate_output())
# Output: 5
T.xavier()
print(o.calculate_output())
# Output(Xavier init is a bit random): 0.09774930006100169
# Youll get different Xavier results each time
```
**Xavier init is only useful in Training**

### .residual(inputN, targetN)
No defaults

**inputN means input neuron(neuron to take output from)**

**targetN means target neuron(neuron to give inputN's output)**

**NOTE: residual connections here are _IDENTITY_, meaning the residual connect has no weight(inputN's output is sent unchanged)**

_Residual Effects_(N1 -> N2 = .residual(N1, N2)):
1. **InputNeuron -> InputNeuron:** Program error
2. **InputNeuron -> Hidden or Output Neuron**: A normal residual connection
3. **Hidden or Output Neuron -> InputNeuron**: Program error
4. **HiddenNeuron -> HiddenNeuron(same tier or higher) or OutputNeuron:** A normal residual connection
5. **HiddenNeuron -> HiddenNeuron(previous tier):** A **Cyclic** residual connection, 1 step behind
6. **HiddenNeuron or OutputNeuron -> HiddenNeuron or OutputNeuron(same hidden or output neuron):** A neuron gives itself information? Anyways this is **Cyclic**, 1 step behind and ***UNSTABLE***
7. **OutputNeuron -> HiddenNeuron(Any):** **Cyclic**, 1 step behind
```python
# Example: A normal and Cyclic residual connection
# Setup
T = Info()
i = InputNeuron(T, 6)
h1 = [HiddenNeuron(T, 1) for _ in range(5)]
h2 = [HiddenNeuron(T, 2) for _ in range(4)]
h3 = [HiddenNeuron(T, 3) for _ in range(3)]
o = OutputNeuron(T)
print(o.calculate_output())
# Output: 360
T.residual(h1[2], h3[0]) # Normal residual
print(o.calculate_output())
# Output: 366
T.residual(h3[2], h1[2]) # Cyclic!
print(o.calculate_output())
#Output: 1926
for _ in range(10):
    T.refresh() # New method! Used to update the network(in this case, it is being used for Cyclic time steps), more in its own section
print(o.calculate_output())
Output: 2181037926
```
Residual connections are **very useful**, next meghod only exists because of Cyclic

### .refresh()
An _interesting_ method

This method **REBUILDS the entire network**

Should only be used when:
1. You have changed something inside `Info`(**To make the changes take effect**)
2. To update all Cyclic residual connections once(1 Cyclic time step)

**Fun Fact:** This is exactly what `.change_input()` does..... BUT `.refresh()` does `.change_input()` with the same input
### .outputs()
A very _simple_ method

**Returns a list of outputs from all of your output neurons**

The list is in order(order of creation)!

**The first index/output of the list will be from the first output neuron created under the Info object, and so on**

```python
# Setup
T = Info()
i = InputNeuron(T)
h1 = [HiddenNeuron(T, 1, activation = relu()) for _ in range(6)]
o = [OutputNeuron(T) for _ in range(3)]
s = sig()
g = gelu()
TD = [
    [[x] for x in range(20)],
    [[s(x), g(x), 2 * x] for x in range(20)]
]
t = Trainer(T, TD, lr = 0.0005)
t.train(500, 5)
i.change_input(6)
# Examples
for n in o:
    print(n.calculate_output())
# Outputs: 0.49922752461543046, 5.904873497315553 and 11.872009424117444
print(T.outputs())
# Output: [0.49922752461543046, 5.904873497315553, 11.872009424117444]
```
### .inputs(inputss)
Another **simple but useful** method

This method allows you to give inputs to all of your input neurons _in 1 line!_

`inputss` accepts a list of numbers

**Inputs are given in order of creation, meaning the first input neuron ever created under this `Info` object gets the input in index 0, and so on.**

```python
# Setup
T = Info()
i = [InputNeuron(T) for _ in range(5)]
o = OutputNeuron(T)
T.inputs([2,3,4,5,6])
# i[0] gets 2 for its input, i[1] gets 3, i[2] gets 4 and so on
```
## Properties
This is **way more interesting**

Info properties are **Network Internals**, you can edit them.

**All Info properties start with an underscore(protected)**

There are _13_ Properties inside An `Info` God Object. **You may _use them_ but you can only _change some of them_**

### ._input_amount
**An int**

Tells you how much `InputNeuron` instances are **connected to this `Info` God Object**

### ._hidden_amount
**An int**

Tells you how much `HiddenNeuron` instances are **Connected to this `Info` God Object**

### ._output_amount
**An int**

Tells you how much `OutputNeuron` instances are **Connected to this `Info` God Object**

### ._hidden_tier_amounts
**A Dictionary**

Tells you how much Hidden Neurons are in each tier

key: Tier number(int), value: Amount of hidden Neurons in that tier(int)

```python
T = Info()
i = InputNeuron(T)
h = [[HiddenNeuron(T, t) for _ in range(t + 5)] for t in range(1, 4)]
print(T._hidden_tier_amounts)
# Output: {1: 6, 2: 7, 3: 8}
```

### ._inputs
**A list of int or float(depends)**

This is a list of ints or floats containing **Inputs from `InputNeuron` instances connected to this `Info` God Object**(in order of creation)
```python
T = Info()
i1 = InputNeuron(T, 1)
i2 = InputNeuron(T, 2)
i3 = InputNeuron(T, 3.5)
i4 = InputNeuron(T, 20/5) # 4.0
print(T._inputs)
# Output: [1, 2, 3.5, 4.0]
```

**Inputs for Tier 1 Hidden Neurons are taken from this list**, so changing a number in it and calling `.refresh()` will change the output. 

**The `InputNeuron` .num property will not change if you change this list and call `.refresh()`**
### ._hidden_instances
**A list of `HiddenNeuron` instances**

Sorted based on **Order of creation**
### ._output_instances
**A list of `OutputNeuron` instances**

Sorted based on **Order of creation**
### ._input_instances
**A list of `InputNeuron` instances**

Sorted based on **Order of creation**
### ._hidden_inputs
**A Dictionary**

Tells you the value of **All hidden neurons in a tier**, .NNWI is useful here

Key: Tier number(int), Value: A list of floats containing the outputs of hidden Neurons in that tier

**Use .NNWI of a hidden neuron to find out which index in its tier list maps to which hidden neuron**

```python
T = Info()
i = InputNeuron(T, 4)
h1 = [[HiddenNeuron(T, t) for _ in range(5 - t)] for t in range(1,3)]
o = OutputNeuron(T, 1)
print(T._hidden_inputs)
Outputs: {1: [4, 4, 4, 4], 2: [16, 16, 16], 3: [48, 48], 4: [96]}
```
**Changing this affects the inputs of a hidden Neuron. do .calculcate_num() to save your changes(.refresh() and .change_input() will clear and rebuild this dictionary)**

**OR change the inputs directly(inside the hidden neuron) and call .refresh()**
### ._weights
**A Dictionary**

Tells you all the weights in the entire network

Key: A unique neuron key(eg, 2-5H, 1O. String). Value: A list of floats containing the weights inside this neuron(Review .NNWI in the `HiddenNeuron` section)

```python
T = Info()
i = InputNeuron(T, 4)
h1 = [[HiddenNeuron(T, t) for _ in range(5 - t)] for t in range(1,5)]
o = OutputNeuron(T, 1)
print(T._weights)
Outputs: {'1-1H': [1], '1-2H': [1], '1-3H': [1], '1-4H': [1], '2-1H': [1, 1, 1, 1], '2-2H': [1, 1, 1, 1], '2-3H': [1, 1, 1, 1], '3-1H': [1, 1, 1], '3-2H': [1, 1, 1], '4-1H': [1, 1], '1O': [1]}
```
**If this dictionary is changed, call .refresh() to save your changes**
### ._biases
**A Dictionary**

Tells you all the biases in the entire network

Key: A Unique neuron key(eg, 2-5H, 1O. String). Value: A float containing the bias of the neuron.

```python
T = Info()
i = InputNeuron(T, 4)
h1 = [[HiddenNeuron(T, t) for _ in range(5 - t)] for t in range(1,5)]
o = OutputNeuron(T, 1)
print(T._biases)
# Output: {'1-1H': 0, '1-2H': 0, '1-3H': 0, '1-4H': 0, '2-1H': 0, '2-2H': 0, '2-3H': 0, '3-1H': 0, '3-2H': 0, '4-1H': 0, '1O': 1}
```
**If this Dictionary is changes, call .refresh() to save your changes**
### ._keys
**A List of Strings**

Contains a list of **All neuron keys**

```python
T = Info()
i = InputNeuron(T, 4)
h1 = [[HiddenNeuron(T, t) for _ in range(5 - t)] for t in range(1,5)]
o = OutputNeuron(T, 1)
print(T._keys)
# Outputs: ['1-1H', '1-2H', '1-3H', '1-4H', '2-1H', '2-2H', '2-3H', '3-1H', '3-2H', '4-1H', '1O']
```
### ._hidden_MT
**An int**

Tells you the highest hidden tier of the network(Of the current `Info` object)

**Note:** hidden_MT means _hidden Max Tier_

```python
T = Info()
i = InputNeuron(T, 4)
h1 = [[HiddenNeuron(T, t) for _ in range(5 - t)] for t in range(1,5)]
o = OutputNeuron(T, 1)
print(T._hidden_MT)
# Output: 4
```
**This is used to determine which hidden neuron tier `OutputNeuron` instances used as its inputs**
# Things to Note
- **Creation Order:** Always make your network in order(input neuron to output neuron, all hiddens created by lowest tier to highest tier)
- **Speedup?** Use `pypy3` interpreter to speed up large training by ~6x(simpleneuron uses python loops)
- **Remember to call .refresh() when changing something inside an Info Object(except ._hidden_inputs, change the neuron inputs directly then call .refresh())**
- **Instances:** Remember that `activation`, `loss` and `optimizer` parameters accept instances(so `__init__` can work)
- **Remember the Softmax Warning(scroll up)**
- Trainer Updates Output neurons(Creation order) first, then Updates Hidden neurons(reversed creation order)
- To better understand this project, Read the code!

**Architecture Puzzle:** `Info` can _implicitly_ create a **Reactive Directed Acyclic Graph** with Cyclic residual connections without a `Graph` nor `Connector` class. How can `Info` do that?

# Changelog
1. **v1.0.0:** `simpleneuron` release.
2. **v1.1.0:** Made `Trainer` loss value messages when `print_error` is active more detailed
3. **v1.2.0:** Sped up `.inputs()` and done% accurate

# License
MIT
