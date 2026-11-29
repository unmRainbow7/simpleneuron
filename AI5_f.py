from math import ceil, pi, tanh, sqrt, exp, sin
from random import uniform, randint
import time
#Final 2: CE loss and adam optimizer, and rework Trainer to handle it
def softmax(logits):
    new_logits = []
    maxxe = max(logits)
    for i in logits:
        new_logits.append(i - maxxe)
    divisor = 0
    for i in new_logits:
        divisor += exp(i)
    output = []
    for i in new_logits:
        output.append(exp(i) / divisor)
    return output
#Feed Forward for a Transformer
class Info:
    __slots__ = ("_input_amount", "_hidden_amount", "_output_amount", "_hidden_tier_amounts", "_inputs", "_hidden_instances", "_output_instances", "_input_instances", "_hidden_inputs", "_weights", "_biases", "_keys", "_hidden_MT")
    def __init__(self):
        self._input_amount = 0
        self._hidden_amount = 0
        self._output_amount = 0
        self._hidden_tier_amounts = {}
        self._inputs = []
        self._hidden_instances = []
        self._output_instances = []
        self._input_instances = []
        # Tier: inputs(inputs for Tier + 1)
        self._hidden_inputs = {}
        #TierPositionH
        self._weights = {}
        self._biases = {}
        self._keys = []
        self._hidden_MT = 0
    def _xavier(self, ia, oa):
        l = sqrt(6) / sqrt(ia + oa)
        return uniform(-l, l)
    def xavier(self):
        for i in self._hidden_instances:
            i.xavier_H()
        for e in self._output_instances:
            e.xavier_O()
    def residual(self, inputN, targetN):
        targetN.residuals.append(inputN)
        self.refresh()
    def refresh(self):
        iInstance = self._input_instances[0]
        iInstance.change_input(iInstance.num)
    def outputs(self):
        outs = [0] * len(self._output_instances)
        for id, o in enumerate(self._output_instances):
            outs[id] = o.calculate_output()
        return outs
    def inputs(self, inputss):
        for id, iN in enumerate(self._input_instances):
            iN.change_input(inputss[id])
#ActivationS
class NACT:
    def __call__(self,x):
        return x
    def derivative(self, x):
        return 1
class gelu:
    def __call__(self, x):
        tparam = sqrt(2 / pi) * (x + (0.044715 * (x ** 3)))
        return 0.5 * x * (1 + tanh(tparam))
    def derivative(self, x):
        g = sqrt(2 / pi) * (x + (0.044715 * (x ** 3)))
        _g = sqrt(2 / pi) * (1 + (0.134145 * (x ** 2)))
        part_1 = 0.5 * (1 + tanh(g))
        part_2 = 0.5 * x * ((1 - (tanh(g) ** 2)) * _g)
        return part_1 + part_2
class sig:
    def __call__(self, x):
        return 1 / (1 + exp(-x))
    def derivative(self, x):
        sig = self.__call__(x)
        return sig * (1 - sig)
class relu:
    def __call__(self, x):
        return max(0, x)
    def derivative(self, x):
        return 0 if x < 0 else 1
#LossES 
class MSE:
    def __call__(self, pred, true):
        return 0.5 * (true - pred) ** 2
    def derivative(self, pred, true):
        return pred - true
#OptimizerS
class SGD:
    def __call__(self, batch_gradient, lr, neuron):
        return lr * batch_gradient
    def bias_update(self, bias_gradient, lr, neuron):
        return lr * bias_gradient
class InputNeuron:
    __slots__ = ("Transmittor", "num", "index")
    def __init__(self, Iinst, num = 1):
        self.Transmittor = Iinst
        self.num = num
        self.Transmittor._inputs.append(num)
        self.Transmittor._input_instances.append(self)
        self.index = self.Transmittor._input_amount
        self.Transmittor._input_amount += 1
    def change_input(self, nnum):
        self.num = nnum
        self.Transmittor._inputs[self.index] = self.num
        self.Transmittor._hidden_inputs = {}
        for i in self.Transmittor._hidden_instances:
            i.calculate_num()
class HiddenNeuron:
    __slots__ = ("activation", "Transmittor", "residuals", "tier", "bias", "inputs", "weights", "num", "num_pre_act", "NNWI", "index", "key")
    def __init__(self, Iinst, tier, bias = 0, activation = NACT()):
        self.activation = activation
        self.Transmittor = Iinst
        self.residuals = []
        self.tier = max(tier, 1)
        self.bias = bias
        self.inputs = []
        self.update_max()
        self.weights = self.create_weights()
        self.num = 0
        self.num_pre_act = 0
        self.Transmittor._hidden_tier_amounts.setdefault(self.tier, 0)
        self.NNWI = self.Transmittor._hidden_tier_amounts[self.tier]
        self.Transmittor._hidden_tier_amounts[self.tier] += 1
        self.index = self.Transmittor._hidden_amount
        self.Transmittor._hidden_amount += 1
        self.key = f"{self.tier}-{self.Transmittor._hidden_tier_amounts[self.tier]}H"
        self.Transmittor._keys.append(self.key)
        self.Transmittor._weights[self.key] = self.weights
        self.Transmittor._biases[self.key] = self.bias
        self.Transmittor._hidden_instances.append(self)
        self.calculate_num()
    def create_weights(self):
        weightss = []
        if self.tier == 1:
            return [1] * self.Transmittor._input_amount
        else:
            return [1] * self.Transmittor._hidden_tier_amounts.get(self.tier - 1, 0)
    def xavier_H(self):
        inam = 0
        if self.tier == 1:
            inam = self.Transmittor._input_amount
        else:
            inam = self.Transmittor._hidden_tier_amounts[self.tier - 1]
        outam = 0
        if self.tier == self.Transmittor._hidden_MT:
            outam = self.Transmittor._output_amount
        else:
            outam = self.Transmittor._hidden_tier_amounts[self.tier + 1]
        for i in range(len(self.weights)):
            self.weights[i] = self.Transmittor._xavier(inam, outam)
        self.Transmittor._weights[self.key] = self.weights
    def update_inputs(self):
        if self.tier == 1:
            self.inputs = self.Transmittor._inputs.copy()
        else:
            self.inputs = self.Transmittor._hidden_inputs[self.tier - 1].copy()
    def update_max(self):
        if self.tier > self.Transmittor._hidden_MT:
            self.Transmittor._hidden_MT = self.tier
    def update_weights(self):
        self.weights = self.Transmittor._weights.get(self.key).copy()
        self.bias = self.Transmittor._biases[self.key]
    def calculate_num(self):
        self.update_weights()
        self.update_inputs()
        sumH = self.bias
        if self.tier == 1:
            for weight, input in zip(self.weights, self.inputs):
                sumH += input * weight
        else:
            weightss = self.Transmittor._weights.get(self.key)
            previous_tier = self.Transmittor._hidden_inputs[self.tier - 1]
            for input, weight in zip(self.inputs, self.weights):
                sumH += input * weight
        self.num_pre_act = sumH
        res_sum = sum([inst.num for inst in self.residuals]) if len(self.residuals) > 0 else 0
        sumH = self.activation(sumH) + res_sum
        self.Transmittor._hidden_inputs.setdefault(self.tier, [])
        self.num = sumH
        if self.NNWI >= len(self.Transmittor._hidden_inputs[self.tier]):
            self.Transmittor._hidden_inputs[self.tier].append(sumH)
        else:
            self.Transmittor._hidden_inputs[self.tier][self.NNWI] = sumH
    def get_key(self):
        return self.key
    def get_num(self):
        return self.num
    def get_weights(self):
        return self.Transmittor._weights.get(self.key)
    def get_inputs(self):
        return self.inputs
class OutputNeuron:
    __slots__ = ("activation", "Transmittor", "tier", "num", "num_pre_act", "residuals", "bias", "inputs", "weights", "index", "key")
    def __init__(self, Iinst, bias = 0, activation = NACT()):
        self.activation = activation
        self.Transmittor = Iinst
        self.Transmittor._output_instances.append(self)
        self.tier = self.Transmittor._hidden_MT
        self.num = 0
        self.num_pre_act = 0
        self.residuals = []
        self.bias = bias
        self.inputs = []
        self.weights = self.create_weights()
        self.index = self.Transmittor._output_amount
        self.Transmittor._output_amount += 1
        self.key = f"{self.Transmittor._output_amount}O"
        self.Transmittor._weights[self.key] = self.weights
        self.Transmittor._keys.append(self.key)
        self.Transmittor._biases[self.key] = self.bias
        self.update_inputs()
    def create_weights(self):
        weightss = []
        if self.Transmittor._hidden_amount < 1:
            weightss = [1] * self.Transmittor._input_amount
        else:
            weightss = [1] * self.Transmittor._hidden_tier_amounts[self.Transmittor._hidden_MT]
        return weightss
    def xavier_O(self):
        inam = 0
        if self.Transmittor._hidden_amount < 1:
            inam = self.Transmittor._input_amount
        else:
            inam = self.Transmittor._hidden_tier_amounts[self.Transmittor._hidden_MT]
        outam = self.Transmittor._output_amount
        for i in range(len(self.weights)):
            self.weights[i] = self.Transmittor._xavier(inam, outam)
        self.Transmittor._weights[self.key] = self.weights
    def update_weights(self):
        self.weights = self.Transmittor._weights.get(self.key)
        self.bias = self.Transmittor._biases[self.key]
    def update_inputs(self):
        if self.Transmittor._hidden_MT < 1:
            self.inputs = self.Transmittor._inputs
        else:
            self.inputs = self.Transmittor._hidden_inputs.get(self.Transmittor._hidden_MT)
    def calculate_output(self):
        self.update_weights()
        output = self.bias
        self.update_inputs()
        for input, weight in zip(self.inputs, self.weights):
            output += input * weight
        self.num_pre_act = output
        res_sum = sum([inst.num for inst in self.residuals]) if len(self.residuals) > 0 else 0
        output = self.activation(output) + res_sum
        self.num = output
        return output
    def get_weights(self):
        return self.Transmittor._weights.get(self.key)
class Trainer:
    __slots__ = ("loss", "optimizer", "Transmittor", "output_neurons", "trainable", "train_data", "lr", "hiddens")
    def __init__(self, Iinst, TD = [[]], loss = MSE(), optimizer = SGD(), lr = 0.0001):
        self.loss = loss
        self.optimizer = optimizer
        self.Transmittor = Iinst
        self.output_neurons = self.Transmittor._output_instances
        self.trainable = self.Transmittor._hidden_instances + self.Transmittor._output_instances
        self.train_data = TD
        self.lr = lr
        self.hiddens = self.Transmittor._hidden_instances
    def update_inputs(self, index):
        inputs = self.train_data[0]
        tuplee = inputs[index]
        self.Transmittor.inputs(tuplee)
    def train(self, epochs = 100, batch_size = 32, print_error = False):
        for epoch in range(epochs):
            batches = ceil(len(self.train_data[0]) / batch_size)
            boff = 0
            errors = []
            for i in range(batches):
                ptb = 0
                error2 = []
                batch_deltas = {}
                batch_errors = {}
                bias_deltas = {}
                hidden_gradients = {}
                iterations = batch_size
                if i + 1 == batches and boff - len(self.train_data[0]) != 0:
                    iterations = len(self.train_data[0]) - boff
                for j in range(iterations):
                    ptb += 1
                    self.update_inputs(j + boff)
                    true = self.train_data[1][j + boff]
                    predictions = []
                    for e in self.output_neurons:
                        predictions.append((e.calculate_output(), e))
                    error = []
                    for pred, truee in zip(predictions, true):
                        error.append(self.loss(pred[0], truee))
                        errorL = self.loss.derivative(pred[0], truee)
                        batch_errors[pred[1].key] = errorL
                        delta = errorL * pred[1].activation.derivative(pred[1].num_pre_act)
                        batch_deltas[pred[1].key] = delta
                        gradients = [delta * input for input in pred[1].inputs]
                        B = bias_deltas.get(pred[1].key, 0)
                        B += delta
                        bias_deltas[pred[1].key] = B
                        #gradient, output neuron, error, delta
                        error2.append((gradients, pred[1], errorL, delta))
                    errors.append(sum(error) / len(error))
                    for inst in reversed(self.hiddens):
                        key = inst.key
                        index = self.trainable.index(inst)
                        ahead = self.trainable.copy()[index + 1:]
                        total_error = 0
                        for next in ahead:
                            nkey = next.key
                            if isinstance(next, OutputNeuron) and inst.tier == self.Transmittor._hidden_MT:
                                total_error += batch_deltas[nkey] * next.weights[inst.NNWI]
                            elif isinstance(next, HiddenNeuron) and next.tier == inst.tier + 1:
                                delta_ahead = batch_deltas[nkey]
                                connecting = next.weights[inst.NNWI]
                                total_error += delta_ahead * connecting
                            if inst in next.residuals:
                                total_error += batch_deltas[nkey]
                        deriv = inst.activation.derivative(inst.num_pre_act)
                        inst_delta = total_error * deriv
                        batch_deltas[key] = inst_delta
                        B = bias_deltas.get(key, 0)
                        B += inst_delta
                        bias_deltas[key] = B
                        for i, input_val in enumerate(inst.inputs):
                            g = hidden_gradients.get(key, [0.0] * len(inst.weights))
                            g[i] += inst_delta * input_val
                            hidden_gradients[key] = g
                for inst in self.output_neurons:
                    new_weights = []
                    weights_old = self.Transmittor._weights.get(inst.key)
                    sample_grads = [t[0] for t in error2 if t[1] == inst]
                    bias_delta = sum([t[3] for t in error2 if t[1] == inst])
                    bias_gradient = bias_delta / iterations
                    batch_deltas[inst.key] = bias_gradient
                    self.Transmittor._biases[inst.key] -= self.optimizer.bias_update(bias_gradient, self.lr, inst)
                    grad_totals = [0.0] * len(inst.weights)
                    for grad_list in sample_grads:
                        for i in range(len(inst.weights)):
                            grad_totals[i] += grad_list[i]
                    for id, old_w in enumerate(weights_old):
                        f_gradient = grad_totals[id] / iterations
                        nw = old_w - self.optimizer(f_gradient, self.lr, inst)
                        #self.lr * errore * inst.activation.derivative(inst.num_pre_act) * input
                        new_weights.append(nw)
                    self.Transmittor._weights[inst.key] = new_weights
                for inst in reversed(self.hiddens):
                    bias_gradient = bias_deltas[inst.key] / iterations
                    self.Transmittor._biases[inst.key] -= self.optimizer.bias_update(bias_gradient, self.lr, inst)
                    new_weights = []
                    old_w = self.Transmittor._weights.get(inst.key)
                    for i, old_weight in enumerate(old_w):
                        f_gradient = hidden_gradients[inst.key][i] / iterations
                        nw = old_weight - self.optimizer(f_gradient, self.lr, inst)
                        new_weights.append(nw)
                    self.Transmittor._weights[inst.key] = new_weights
                boff += ptb
            batch_error = sum(errors) / len(errors)
            if print_error:
                print(f"Error for Epoch {epoch + 1}: {batch_error}")
# [[INeurons], [Hnuerons, Hnuerons],  [Onuerons]]. Train format for neurons
# Test
start = time.perf_counter()
T = Info()
i = InputNeuron(T, 1)
ii = InputNeuron(T, 1)
i1 = [HiddenNeuron(T, 1, activation = gelu()) for _ in range(3)]
i2 = [HiddenNeuron(T, 2, activation = gelu()) for _ in range(5)]
levy = OutputNeuron(T, activation = sig())
T.xavier()
#T.residual(levy, levy) #Cyclic?
dataset = [
    [[0,0], [0,1], [1,0], [1,1]],
    [[0], [1], [1], [0]]
]
t = Trainer(T, dataset, optimizer = SGD(), lr = 0.5)
t.train(500, 2)
for inp in dataset[0]:
    T.inputs([inp[0], inp[1]])
    out = T.outputs()[0]
    print(f"{inp[0]},{inp[1]}: {out}")
end = time.perf_counter()
print(f"Time: {end - start}s")