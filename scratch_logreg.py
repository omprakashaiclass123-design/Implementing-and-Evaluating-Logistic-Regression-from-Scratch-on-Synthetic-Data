import numpy as np

class LogisticRegressionScratch:
    def __init__(self, lr=0.1, n_iters=1000):
        self.lr=lr; self.n_iters=n_iters

    def sigmoid(self,z): return 1/(1+np.exp(-z))

    def fit(self,X,y):
        n, m = X.shape
        self.W = np.zeros(m)
        self.b = 0
        for _ in range(self.n_iters):
            z = X.dot(self.W)+self.b
            preds = self.sigmoid(z)
            dw = (1/n)*np.dot(X.T, (preds-y))
            db = (1/n)*np.sum(preds-y)
            self.W -= self.lr*dw
            self.b -= self.lr*db

    def predict(self,X):
        return (self.sigmoid(X.dot(self.W)+self.b)>=0.5).astype(int)
