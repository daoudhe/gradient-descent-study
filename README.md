# Descente de gradient — étude mathématique et numérique

Étude personnelle de l'algorithme de descente de gradient : implémentation depuis zéro, analyse de la convergence, exercices guidés, applications à la régression linéaire.

> *« Comprendre la machinerie avant d'appuyer sur le bouton autograd. »*

## Contexte

Pendant la prépa et le début du cycle ingénieur, je voyais la descente de gradient comme une formule à appliquer. Je voulais en faire le tour : pourquoi ça marche, sous quelles conditions ça converge, comment le pas d'apprentissage influence la trajectoire. J'ai repris la théorie (notes de cours + ressources Boyd & Vandenberghe), implémenté un générique en NumPy, et balayé plusieurs cas d'école pour visualiser la convergence.

Le notebook est structuré comme un mini-cours avec **exercices guidés** et corrections.

## Rappel du cours

Pour minimiser une fonction différentiable $f : \mathbb{R}^n \to \mathbb{R}$, on construit la suite
$$
x_{k+1} = x_k - \alpha\,\nabla f(x_k)
$$
où $\alpha > 0$ est le pas (learning rate). Sous des conditions de régularité (gradient L-Lipschitz, $\alpha < 2/L$), la suite converge vers un point critique. Pour $f$ convexe le point critique est le minimum global.

## Contenu du notebook

| Bloc | Sujet |
|---|---|
| 1 | Rappel théorique : problème d'optimisation, conditions du 1er ordre |
| 2 | Implémentation générique `gradient_descent(grad_f, x0, alpha, n_iter)` |
| 3 | **Exercice 1 (facile)** — cas quadratique 1D : $f(x) = \tfrac{1}{2}x^2 - 2x$ |
| 4 | **Exercice 2** — cas quadratique 2D, influence du pas |
| 5 | **Exercice 3** — fonction non convexe, sensibilité à l'initialisation |
| 6 | Application — régression linéaire par descente de gradient |
| 7 | Visualisation de la trajectoire (Plotly) |

Chaque exercice a une **section "À faire"** (vide pour s'entraîner) et sa **correction** dépliable.

📄 Le rapport rédigé est dans `rapport.pdf` (théorie + analyse de convergence + figures).

## Méthode

```python
def gradient_descent(grad_f, x0, alpha, n_iter, f=None):
    """Descente de gradient générique avec historique."""
    x = x0.copy()
    history = [x.copy()]
    for _ in range(n_iter):
        x = x - alpha * grad_f(x)
        history.append(x.copy())
    return x, np.array(history)
```

L'historique permet de tracer la trajectoire et la décroissance de la perte — utile pour discuter de la convergence et du choix de $\alpha$.

## Résultats clés

- **Pas trop grand** → divergence ou oscillations
- **Pas trop petit** → convergence très lente
- **Pas optimal** pour une quadratique : $\alpha^* = 1/L$ où $L$ est la plus grande valeur propre du Hessien
- Sur fonction non convexe : la méthode trouve un **minimum local** dépendant de l'initialisation

## Comment lancer

```bash
pip install -r requirements.txt
jupyter notebook descente_gradient.ipynb
```

## Contenu du repo

| Fichier | Description |
|---|---|
| `descente_gradient.ipynb` | Notebook complet (théorie + 3 exercices + application régression) |
| `rapport.pdf` | Rapport rédigé (LaTeX) |
| `requirements.txt` | Dépendances Python |

## Auteur

**Daoud Hechaïchi** — Élève-ingénieur ETI, CPE Lyon
[Portfolio](https://daoud-hechaichi-cv.vercel.app) · [LinkedIn](https://linkedin.com/in/daoud-he)

## License

MIT
