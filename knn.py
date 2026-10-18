import numpy as np

class KNN:
    def __init__(self, k: int, data, labels):
        self.k = k
        self.d = data.shape[1]
        self.data = data / np.linalg.norm(data, axis=1, keepdims=True)
        self.labels = labels

    def predict(self, points):
        assert points.shape[1] == self.d, "input point has wrong shape"
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        cosines = points @ self.data.T
        k_argmins = (-cosines).argpartition(self.k - 1, axis=1)[:, :self.k]
        neighbor_labels = self.labels[k_argmins]
        return (neighbor_labels.mean(axis=1) >= 0.5).astype(int)