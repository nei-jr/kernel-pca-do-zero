import torch

torch.set_default_dtype(torch.float64)


def kernel_linear(A, B):
    return A @ B.T


def kernel_poly(A, B, grau=2, c=1.0):
    return (A @ B.T + c) ** grau


def kernel_rbf(A, B, gamma=1.0):
    sq = (A**2).sum(1, keepdim=True) + (B**2).sum(1) - 2 * A @ B.T
    return torch.exp(-gamma * sq.clamp_min(0))


class KernelPCA:
    def __init__(self, n_componentes=2, kernel=kernel_rbf, **kernel_params):
        self.d = n_componentes
        self.kernel = kernel
        self.kp = kernel_params

    def _k(self, A, B):
        return self.kernel(A, B, **self.kp)

    def fit(self, X):
        N = X.shape[0]
        self.X_treino = X
        K = self._k(X, X)

        self.media_colunas = K.mean(0)
        self.media_total = K.mean()

        H = torch.eye(N) - torch.ones(N, N) / N
        Kc = H @ K @ H

        autovalores, U = torch.linalg.eigh(Kc)
        idx = torch.argsort(autovalores, descending=True)
        autovalores, U = autovalores[idx], U[:, idx]

        self.autovalores = autovalores
        lam = autovalores[: self.d].clamp_min(1e-12)
        self.U = U[:, : self.d]
        self.alphas = self.U / torch.sqrt(lam)
        self.Z_treino = self.U * torch.sqrt(lam)
        return self

    def transform(self, X_novo):
        Kn = self._k(X_novo, self.X_treino)
        Kn_c = (Kn
                - self.media_colunas[None, :]
                - Kn.mean(1, keepdim=True)
                + self.media_total)
        return Kn_c @ self.alphas

    def fit_transform(self, X):
        return self.fit(X).Z_treino
