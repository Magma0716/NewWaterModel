## [[1] Using ANN to Compute DO, BOD](https://www.sciencedirect.com/science/article/abs/pii/S0304380009000283)

* Selection of an appropriate number of nodes in the hidden layer is very important.
* appropriate number of nodes in a hidden layer ranges from

$$(2n^{1/2} + m) \text{ to } (2n + 1)$$

## [[2] River Water Using ANN](https://reurl.cc/8b5kmR)

* An ANN is better trained as more input data are used.

1. If the number of nodes in the hidden layer is **small**, the network **may not have sufficient degrees of freedom to learn the process correctly.**
2. If the number is too **high**, the training will take a long time and the network **may sometimes over-fit the data** (Karunanithi et al., 1994).

* **ANN1** with **14 input variables**, the performance is lower than ANN2 due to more number of input variables which increase model complexity. An increase in the complexity of the models might mislead the modeler to overfit the training data and lead to poor forecasts (Tokar and Johnson, 1999).
* **ANN2** model has a total of **10 input variables** consisting of **monthly flow discharge,temperature, pH, biochemical oxygen demand (BOD) and dissolved oxygen (DO)** at Mathura (upstream) and Mathura(central).
* **ANN3**, the performance reduces drastically compared to ANN2 because of **less number of input variables** which are unable to explain the underlying physical process.

<div align="center">
    <p style="text-align: center"><img src="./images/ANN2_Performance.png"></p>
</div>

## [[3] Compared 13 ML-models for predicting WQI](https://reurl.cc/ORVO1g)