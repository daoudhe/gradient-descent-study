# Descente de gradient : théorie et exercices

J'utilisais la descente de gradient sans vraiment savoir pourquoi elle converge, ni ce qui se passe quand le pas est mal choisi. Ce notebook est ma façon de reprendre tout ça proprement, sous forme de petit cours avec des exercices corrigés.

Le notebook contient :

- un rappel de cours : gradient, algorithme, cas quadratique `f(x) = ½ xᵀAx - bᵀx`, condition de convergence `0 < α < 2/λmax`, pas optimal `α* = 2/(λmin + λmax)`, vitesse de convergence liée au conditionnement κ = λmax/λmin ;
- une implémentation générique en NumPy qui garde l'historique des itérés ;
- quatre exercices, avec la correction juste en dessous de chaque énoncé :
  1. le cas quadratique en 1D ;
  2. un cas quadratique en 2D, où l'on compare plusieurs pas ;
  3. l'effet du conditionnement (κ = 1, 10, 100) sur le nombre d'itérations ;
  4. les moindres carrés résolus par descente de gradient, comparés à la solution directe.

Ce qu'il faut retenir : un pas trop grand fait diverger ou osciller, un pas trop petit rend la convergence très lente. Et plus la matrice est mal conditionnée, plus la descente zigzague et ralentit.

Le rapport (`rapport.pdf`) va plus loin côté théorie (justification par Taylor, Hessienne, nature des points critiques) et contient une implémentation en PyTorch. J'en avais partagé une partie sur LinkedIn.

## Lancer

```bash
pip install -r requirements.txt
jupyter notebook descente_gradient.ipynb
```

Daoud Hechaïchi, élève-ingénieur ETI à CPE Lyon · [portfolio](https://daoud-hechaichi-cv.vercel.app)
