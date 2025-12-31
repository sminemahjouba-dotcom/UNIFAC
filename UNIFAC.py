import numpy as np
import matplotlib.pyplot as plt


# 2. Classe MoleculeUNIFAC
class MoleculeUNIFAC:
    """Classe pour définir une molécule en groupes UNIFAC"""

    def __init__(self, name, groups):
        """
        Paramètres :
        -----------
        name : str
            Nom de la molécule
        groups : dict
            Dictionnaire { nom_groupe : nombre d'occurrences }
        """
        self.name = name
        self.groups = groups

        # Paramètres de groupes UNIFAC (valeurs exemples)
        self.R = { 'CH3': 0.9011, 'CH2': 0.6744, 'CH': 0.4469,
                   'OH': 1.0000, 'H2O': 0.9200, 'CH3CO': 1.6724 }

        self.Q = { 'CH3': 0.848, 'CH2': 0.540, 'CH': 0.228,
                   'OH': 1.200, 'H2O': 1.400, 'CH3CO': 1.488 }

        # Calcul des paramètres moléculaires r et q
        self.r = sum(n * self.R[grp] for grp, n in groups.items())
        self.q = sum(n * self.Q[grp] for grp, n in groups.items())

    def __repr__(self):
        return (f"Molecule({self.name}): r={self.r:.4f}, q={self.q:.4f}, "
                f"groupes={self.groups})")

# 3. Fonction UNIFAC combinatoire
def unifac_combinatorial(x1, mol1, mol2):
    """
    Calcul de la partie combinatoire UNIFAC

    Paramètres :
    -----------
    x1 : float ou array
        Fraction molaire du constituant 1
    mol1, mol2 : MoleculeUNIFAC
        Objets molécules

    Retourne :
    ---------
    ln_gamma1_comb, ln_gamma2_comb : float ou array
        Coefficients d'activité combinatoire
    """
    x2 = 1 - x1          # Fraction molaire du constituant 2
    z = 10               # Nombre de coordination (typique UNIFAC)

    # Paramètres moléculaires
    r1, r2 = mol1.r, mol2.r
    q1, q2 = mol1.q, mol2.q

    # Fractions volumique et surfacique
    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)
    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)

    # Paramètres l
    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    # Partie combinatoire UNIFAC
    ln_gamma1_comb = (np.log(phi1 / x1) + (z / 2) * q1 * np.log(theta1 / phi1)
                      + l1 - (phi1 / x1) * (x1 * l1 + x2 * l2))
    ln_gamma2_comb = (np.log(phi2 / x2) + (z / 2) * q2 * np.log(theta2 / phi2)
                      + l2 - (phi2 / x2) * (x1 * l1 + x2 * l2))

    return ln_gamma1_comb, ln_gamma2_comb

# 4. Définition des molécules
ethanol = MoleculeUNIFAC('Ethanol', {'CH3': 1, 'CH2': 1, 'OH': 1})
eau = MoleculeUNIFAC('Eau', {'H2O': 1})
acetone = MoleculeUNIFAC('Acetone', {'CH3': 2, 'CH3CO': 1})

print("Paramètres moléculaires UNIFAC :")
print("="*50)
print(ethanol)
print(eau)
print(acetone)
print()

# 5. Calcul combinatoire Ethanol - Eau
x1_range = np.linspace(0.01, 0.99, 99)  # Fraction molaire d'éthanol
ln_gamma1_comb, ln_gamma2_comb = unifac_combinatorial(x1_range, ethanol, eau)
gamma1_comb = np.exp(ln_gamma1_comb)
gamma2_comb = np.exp(ln_gamma2_comb)

# 6. Affichage des résultats
print("Contribution combinatoire UNIFAC - Ethanol (1) / Eau (2) :")
print("="*60)
print(f"{'x_ethanol':<12} {'gamma1_comb':<15} {'gamma2_comb':<15}")
print("-"*60)
for i in [0, 24, 49, 74, 98]:
    print(f"{x1_range[i]:<12.3f} {gamma1_comb[i]:<15.4f} {gamma2_comb[i]:<15.4f}")

# 7. Graphique
plt.figure(figsize=(10, 6))
plt.plot(x1_range, gamma1_comb, 'b-', linewidth=2, label='Ethanol - comb.')
plt.plot(x1_range, gamma2_comb, 'r-', linewidth=2, label='Eau - comb.')
plt.axhline(y=1, color='k', linestyle='--', alpha=0.3)
plt.xlabel('Fraction molaire Ethanol, x1', fontsize=12)
plt.ylabel('Coefficient d\'activité (partie comb.)', fontsize=12)
plt.title('UNIFAC - Contribution combinatoire Ethanol - Eau',
          fontsize=13, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.tight_layout()
plt.savefig('unifac_combinatorial.png', dpi=300, bbox_inches='tight')
plt.show()

# Note sur UNIFAC complet
print("\nNote : La partie résiduelle nécessite les paramètres d’interaction")
print("entre groupes (disponibles dans les tables UNIFAC DECHEMA).")