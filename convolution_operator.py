# -*- coding: utf-8 -*-
"""
Created on Sat Feb 28 13:03:29 2026

@author: rayan
"""

import numpy as np

def convolution_2d(matrice, noyau):
    m_h, m_w = matrice.shape
    n_h, n_w = noyau.shape
    
    # Calcul de la taille de la matrice de sortie (sans padding, stride de 1)
    # Formule : (W - K) + 1
    out_h = m_h - n_h + 1
    out_w = m_w - n_w + 1
    
    # Initialisation de la matrice de sortie avec des zéros
    output = np.zeros((out_h, out_w))
    
    # Parcours de la matrice d'entrée
    for i in range(out_h):
        for j in range(out_w):
            # Extraction de la zone d'intérêt (fenêtre)
            region = matrice[i:i+n_h, j:j+n_w]
            # Multiplication élément par élément et somme
            output[i, j] = np.sum(region * noyau)
            
    return output

# --- TEST ---

# Matrice d'entrée 6x6 (ex: des pixels)
entree = np.array([
    [20, 24, 11, 12, 16, 19],
    [19, 17, 20, 23, 15, 9],
    [21, 40, 25, 13, 14, 8],
    [9, 18, 8, 6, 11, 12],
    [31, 3, 7, 9, 17, 23],
    [20, 12, 3, 11, 19, 30]
])

# Noyau 3x3 (ex: détecteur de contours verticaux)
filtre = np.array([
    [1, 0, -1],
    [2, 0, -2],
    [1, 0, -1]
])

resultat = convolution_2d(entree, filtre)

print("Matrice de sortie (4x4) :")
print(resultat)