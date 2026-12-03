# Kernel PCA do zero em PyTorch

Implementação do Kernel PCA a partir da derivação matemática, sem usar a versão pronta do scikit-learn (ela aparece só para conferir os resultados).

**App interativo:** [kernel-pca-do-zero.streamlit.app](https://kernel-pca-do-zero.streamlit.app) — escolha o conjunto, o kernel e o γ e veja se a 1ª componente separa as classes.

![App](app.png)

## O que tem no notebook

- Derivação completa: por que os autovetores ficam no span dos dados, o problema de autovalores em $K$, a normalização de $\alpha$ e a centralização $HKH$ (inclusive para pontos novos)
- Kernels linear, polinomial e RBF
- Classe `KernelPCA` com `fit`, `transform` e `fit_transform`
- Verificações numéricas e experimentos em círculos concêntricos e meias-luas

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `kernel_pca.ipynb` | Derivação, verificações e experimentos |
| `kpca.py` | Kernels e a classe `KernelPCA` |
| `app.py` | App em Streamlit |

## Resultados

| Verificação | Diferença máxima |
|---|---|
| Kernel linear vs. PCA linear | 2.5e-14 |
| Comparação com `sklearn` (treino) | 3.1e-15 |
| Comparação com `sklearn` (teste) | 1.3e-15 |

Regressão logística usando **só a 1ª componente** nos círculos concêntricos (teste):

| Método | Acurácia |
|---|---|
| PCA linear | 0,450 |
| Kernel PCA (RBF, γ = 5) | 1,000 |

## Como rodar

```bash
pip install -r requirements.txt
streamlit run app.py               # app
pip install jupyter && jupyter notebook kernel_pca.ipynb  # notebook
```

## Referências

Murphy, K. P. *Probabilistic Machine Learning: An Introduction*. MIT Press, 2022. Seção 20.4.6 (Kernel PCA).
