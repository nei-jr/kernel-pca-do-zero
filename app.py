import numpy as np
import torch
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.datasets import make_circles, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from kpca import KernelPCA, kernel_linear, kernel_poly, kernel_rbf

st.set_page_config(page_title="Kernel PCA do zero", layout="wide")

st.title("Kernel PCA do zero")
st.markdown(
    "PCA linear só gira os dados. Com o truque do kernel, ele passa a enxergar "
    "estruturas não lineares. Mude o kernel e os parâmetros na barra lateral e veja "
    "se a **1ª componente sozinha** consegue separar as classes."
)

with st.sidebar:
    st.header("Dados")
    conjunto = st.selectbox("Conjunto", ["Círculos concêntricos", "Meias-luas"])
    n = st.slider("Número de pontos", 100, 600, 400, step=50)
    ruido = st.slider("Ruído", 0.0, 0.20, 0.05, step=0.01)

    st.header("Kernel")
    nome_kernel = st.selectbox("Tipo", ["RBF", "Polinomial", "Linear"])
    params = {}
    if nome_kernel == "RBF":
        log_g = st.slider("log₁₀ γ", -2.0, 3.0, float(np.log10(5)), step=0.05)
        params["gamma"] = 10 ** log_g
        st.caption(f"γ = {params['gamma']:.3g}")
        kernel = kernel_rbf
    elif nome_kernel == "Polinomial":
        params["grau"] = st.slider("Grau p", 2, 6, 3)
        params["c"] = st.slider("Constante c", 0.0, 3.0, 1.0, step=0.1)
        kernel = kernel_poly
    else:
        kernel = kernel_linear

    seed = st.number_input("Semente", 0, 999, 0)


@st.cache_data
def gerar_dados(conjunto, n, ruido, seed):
    if conjunto == "Círculos concêntricos":
        return make_circles(n_samples=n, factor=0.3, noise=ruido, random_state=seed)
    return make_moons(n_samples=n, noise=ruido, random_state=seed)


X_np, y = gerar_dados(conjunto, n, ruido, seed)
X = torch.tensor(X_np)

idx_tr, idx_te = train_test_split(np.arange(n), test_size=0.3, random_state=seed, stratify=y)
X_tr, X_te, y_tr, y_te = X[idx_tr], X[idx_te], y[idx_tr], y[idx_te]

pca = KernelPCA(2, kernel_linear).fit(X_tr)
kpca = KernelPCA(2, kernel, **params).fit(X_tr)


def acuracia(modelo):
    clf = LogisticRegression().fit(modelo.Z_treino[:, :1].numpy(), y_tr)
    return clf.score(modelo.transform(X_te)[:, :1].numpy(), y_te)


acc_pca, acc_kpca = acuracia(pca), acuracia(kpca)

c1, c2, c3 = st.columns(3)
c1.metric("Acurácia, PCA linear", f"{acc_pca:.1%}")
c2.metric(f"Acurácia, Kernel PCA ({nome_kernel})", f"{acc_kpca:.1%}",
          delta=f"{(acc_kpca - acc_pca) * 100:+.1f} p.p.")
c3.metric("Autovalores positivos", f"{int((kpca.autovalores > 1e-10).sum())} de {len(idx_tr)}")
st.caption("Regressão logística treinada usando só a 1ª componente, avaliada em 30% dos pontos separados para teste.")

Z_pca = pca.fit_transform(X)
Z_k = KernelPCA(2, kernel, **params).fit_transform(X)

estilo = dict(c=y, cmap="coolwarm", s=12, edgecolor="k", linewidth=0.2)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].scatter(X[:, 0], X[:, 1], **estilo); ax[0].set_title("Espaço original"); ax[0].axis("equal")
ax[1].scatter(Z_pca[:, 0], Z_pca[:, 1], **estilo); ax[1].set_title("PCA linear")
ax[2].scatter(Z_k[:, 0], Z_k[:, 1], **estilo); ax[2].set_title(f"Kernel PCA ({nome_kernel})")
for a in ax[1:]:
    a.set_xlabel("1ª componente"); a.set_ylabel("2ª componente")
plt.tight_layout()
st.pyplot(fig)

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Só a 1ª componente")
    rng = np.random.default_rng(0)
    jitter = 0.05 * rng.standard_normal(n)
    fig2, ax2 = plt.subplots(2, 1, figsize=(7, 3.2), sharey=True)
    ax2[0].scatter(Z_pca[:, 0], jitter, c=y, cmap="coolwarm", s=10); ax2[0].set_title("PCA linear")
    ax2[1].scatter(Z_k[:, 0], jitter, c=y, cmap="coolwarm", s=10); ax2[1].set_title(f"Kernel PCA ({nome_kernel})")
    for a in ax2:
        a.set_yticks([])
    plt.tight_layout()
    st.pyplot(fig2)

with col_b:
    st.subheader("Espectro de autovalores")
    lam = kpca.autovalores.clamp_min(0)
    frac = (lam / lam.sum())[:15].numpy()
    fig3, ax3 = plt.subplots(figsize=(7, 3.2))
    ax3.bar(range(1, len(frac) + 1), frac)
    ax3.set_xlabel("componente k"); ax3.set_ylabel("fração da variância")
    plt.tight_layout()
    st.pyplot(fig3)

with st.expander("Como funciona"):
    st.markdown(r"""
1. Calcula a matriz de kernel $K_{ij} = \kappa(\mathbf{x}_i, \mathbf{x}_j)$, sem nunca calcular $\phi(\mathbf{x})$.
2. Centraliza no espaço de características: $\tilde K = HKH$, com $H = I - \tfrac{1}{N}\mathbf{1}\mathbf{1}^\top$.
3. Diagonaliza $\tilde K \mathbf{u}_k = \tilde\lambda_k \mathbf{u}_k$ e normaliza $\boldsymbol\alpha_k = \mathbf{u}_k / \sqrt{\tilde\lambda_k}$.
4. Projeta: $z_k(\mathbf{x}) = \sum_i \alpha_{ik}\, \tilde\kappa(\mathbf{x}_i, \mathbf{x})$, usando as médias do treino para pontos novos.

**γ (RBF)** define o tamanho da vizinhança: pequeno demais, o kernel fica quase linear; grande demais, $K \to I$ e cada ponto só enxerga a si mesmo.

Implementação em PyTorch, conferida contra o `sklearn` (diferença ~$10^{-15}$). Referência: Murphy, *Probabilistic Machine Learning: An Introduction*, Seção 20.4.6.
""")
