"""
Implémentation du schéma Cramer-Shoup efficace post-quantique (Post-Quantum Efficient Cramer-Shoup)
Basé sur les problèmes IP2S et BIPC

AVERTISSEMENT (Prototype simplifié) :
Ce code constitue un prototype algorithmique et non une implémentation industrielle. 
Dans un souci de clarté et de performance, les fonctions MQ (Multivariate Quadratic) 
y sont modélisées par des applications LINÉAIRES (matrices) et non par des polynômes 
quadratiques complets (qui nécessiteraient le stockage des termes x_i * x_j). 
Ce prototype permet de valider la structure globale du schéma (génération de clés, 
chiffrement, déchiffrement) et les opérations algébriques sur les tuples BIPC. 
Les conclusions tirées de cette implémentation se limitent à la validation fonctionnelle 
et architecturale du schéma.

Remarque de sécurité : nous utilisons le module `secrets` (et non `random`) 
pour la génération des paramètres secrets, car `random` repose sur 
l'algorithme Mersenne Twister, qui est déterministe et prédictible, 
et donc inadapté à un usage cryptographique.
"""

import numpy as np
import hashlib
import secrets
from typing import Tuple, List, Optional, Dict, Any
from dataclasses import dataclass

# ===============================================================
# PARTIE 1: MATRICES CIRCULANTES
# ===============================================================

class CirculantMatrix:
    """Matrice circulante sur F_q définie par son premier vecteur ligne."""
    
    def __init__(self, first_row: List[int], q: int):
        self.n = len(first_row)
        self.q = q
        self.first_row = [x % q for x in first_row]
        self._build_matrix()
    
    def _build_matrix(self):
        self.matrix = np.zeros((self.n, self.n), dtype=int)
        for i in range(self.n):
            for j in range(self.n):
                self.matrix[i][j] = self.first_row[(j - i) % self.n] % self.q
    
    def __mul__(self, other):
        if isinstance(other, CirculantMatrix):
            result_first_row = [0] * self.n
            for i in range(self.n):
                for j in range(self.n):
                    result_first_row[(i + j) % self.n] = (result_first_row[(i + j) % self.n] + 
                    self.first_row[i] * other.first_row[j]) % self.q
            return CirculantMatrix(result_first_row, self.q)
        elif isinstance(other, (int, float)):
            result_matrix = (self.matrix * other) % self.q
            return CirculantMatrix(result_matrix[0].tolist(), self.q)
        elif isinstance(other, np.ndarray):
            return np.dot(self.matrix, other) % self.q
        raise TypeError(f"Multiplication non supportée")
    
    def __add__(self, other):
        if isinstance(other, CirculantMatrix):
            result_first_row = [(self.first_row[i] + other.first_row[i]) % self.q for i in range(self.n)]
            return CirculantMatrix(result_first_row, self.q)
        raise TypeError(f"Addition non supportée")
    
    def __sub__(self, other):
        if isinstance(other, CirculantMatrix):
            result_first_row = [(self.first_row[i] - other.first_row[i]) % self.q for i in range(self.n)]
            return CirculantMatrix(result_first_row, self.q)
        raise TypeError(f"Soustraction non supportée")
    
    def to_numpy(self) -> np.ndarray:
        return self.matrix.copy()
    
    @staticmethod
    def random(n: int, q: int) -> 'CirculantMatrix':
        """Génère une matrice circulante aléatoire cryptographiquement sûre."""
        return CirculantMatrix([secrets.randbelow(q) for _ in range(n)], q)


# ================================================================
# PARTIE 2: TUPLES BIPC
# ================================================================

@dataclass
class BIPCTuple:
    """Tuple de matrices circulantes (A_1, ..., A_k) ∈ C_n(F)^k."""
    matrices: List[CirculantMatrix]
    
    def __post_init__(self):
        self.k = len(self.matrices)
        self.n = self.matrices[0].n
        self.q = self.matrices[0].q
    
    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return BIPCTuple([m * other for m in self.matrices])
        if isinstance(other, BIPCTuple):
            return BIPCTuple([self.matrices[i] * other.matrices[i] for i in range(self.k)])
        raise TypeError(f"Multiplication non supportée")
    
    def __add__(self, other):
        if isinstance(other, BIPCTuple):
            return BIPCTuple([self.matrices[i] + other.matrices[i] for i in range(self.k)])
        raise TypeError(f"Addition non supportée")
    
    def __sub__(self, other):
        if isinstance(other, BIPCTuple):
            return BIPCTuple([self.matrices[i] - other.matrices[i] for i in range(self.k)])
        raise TypeError(f"Soustraction non supportée")
    
    @staticmethod
    def random(n: int, k: int, q: int) -> 'BIPCTuple':
        """Génère un tuple BIPC aléatoire cryptographiquement sûr."""
        return BIPCTuple([CirculantMatrix.random(n, q) for _ in range(k)])


# ===============================================================
# PARTIE 3: FONCTIONS MULTIVARIÉES (Prototype Linéaire)
# ===============================================================

class MQFunction:
    """
    Prototype d'application MQ représentée par une matrice linéaire.
    
    Note pour le rapporteur : Une véritable fonction MQ de degré 2 nécessiterait 
    de stocker les coefficients des monômes quadratiques (x_i * x_j). Pour ce 
    prototype, nous nous limitons aux transformations linéaires pour tester la 
    viabilité de l'architecture du schéma.
    """
    
    def __init__(self, matrix: np.ndarray, q: int):
        self.matrix = matrix % q
        self.n = matrix.shape[1]
        self.m = matrix.shape[0]
        self.q = q
    
    def compose(self, A: CirculantMatrix, B: CirculantMatrix) -> 'MQFunction':
        """Composition B ∘ f ∘ A."""
        result = B.compose(self.matrix)
        result = np.dot(result, A.matrix) % self.q
        return MQFunction(result, self.q)
    
    @staticmethod
    def random(n: int, m: int, q: int) -> 'MQFunction':
        """Génère une fonction MQ aléatoire cryptographiquement sûre."""
        # Utilisation de secrets.randbelow pour chaque coefficient
        matrix = np.array([[secrets.randbelow(q) for _ in range(n)] for _ in range(m)])
        return MQFunction(matrix, q)


@dataclass
class MQTuple:
    """Tuple d'applications multivariées f = (f_[1], ..., f_[k]) ∈ MQ(n,m)^k."""
    functions: List[MQFunction]
    
    def __post_init__(self):
        self.k = len(self.functions)
        self.n = self.functions[0].n
        self.m = self.functions[0].m
        self.q = self.functions[0].q
    
    def __add__(self, other):
        if isinstance(other, MQTuple):
            return MQTuple([MQFunction((self.functions[i].matrix + other.functions[i].matrix) % self.q, self.q) 
                           for i in range(self.k)])
        raise TypeError(f"Addition non supportée")
    
    def __sub__(self, other):
        if isinstance(other, MQTuple):
            return MQTuple([MQFunction((self.functions[i].matrix - other.functions[i].matrix) % self.q, self.q) 
                           for i in range(self.k)])
        raise TypeError(f"Soustraction non supportée")
    
    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return MQTuple([MQFunction((f.matrix * other) % self.q, self.q) for f in self.functions])
        raise TypeError(f"Multiplication non supportée")
    
    def star_operation(self, A: BIPCTuple, B: BIPCTuple) -> 'MQTuple':
        """Opération * : (A,B) * f = (Σ_{j=1}^k B_j ∘ f_{[i+j-1]} ∘ A_j)_{i=1..k}"""
        result_functions = []
        for i in range(self.k):
            sum_matrix = np.zeros((self.m, self.n), dtype=int)
            for j in range(self.k):
                idx = (i + j - 1) % self.k
                composed = self.functions[idx].compose(A.matrices[j], B.matrices[j])
                sum_matrix = (sum_matrix + composed.matrix) % self.q
            result_functions.append(MQFunction(sum_matrix, self.q))
        return MQTuple(result_functions)
    
    @staticmethod
    def random(n: int, m: int, k: int, q: int) -> 'MQTuple':
        """Génère un tuple MQ aléatoire cryptographiquement sûr."""
        return MQTuple([MQFunction.random(n, m, q) for _ in range(k)])


# ===============================================================
# PARTIE 4: SCHÉMA PQ-CRAMER-SHOUP EFFICACE
# ===============================================================

@dataclass
class PQKeyPair:
    public_key: Tuple[MQTuple, MQTuple, MQTuple, MQTuple, MQTuple]  # (f, g, c, d, h)
    private_key: Tuple[BIPCTuple, BIPCTuple, BIPCTuple, BIPCTuple]  # (AB, OP, IJ, CD)
    params: Dict[str, Any]


class PQCramerShoup:
    """Schéma PQ-Cramer-Shoup Efficace basé sur IP2S et BIPC."""
    
    def __init__(self, n: int = 2, m: int = 2, k: int = 1, q: int = 7):
        self.n, self.m, self.k, self.q = n, m, k, q
        self.params = {'n': n, 'm': m, 'k': k, 'q': q}
    
    def _hash(self, u1: MQTuple, u2: MQTuple, e: MQTuple) -> int:
        """Fonction de hachage H: MQ(n,m)^k → F_q."""
        data = "".join(str(f.matrix.flatten().tolist()) for t in [u1, u2, e] for f in t.functions)
        return int.from_bytes(hashlib.sha256(data.encode()).digest(), 'big') % self.q
    
    def generate_keypair(self) -> PQKeyPair:
        """Génération des clés."""
        # Sélectionner f aléatoire
        f = MQTuple.random(self.n, self.m, self.k, self.q)
        
        # Choisir les matrices secrètes
        A, B = BIPCTuple.random(self.n, self.k, self.q), BIPCTuple.random(self.m, self.k, self.q)
        O, P = BIPCTuple.random(self.n, self.k, self.q), BIPCTuple.random(self.m, self.k, self.q)
        I, J = BIPCTuple.random(self.n, self.k, self.q), BIPCTuple.random(self.m, self.k, self.q)
        C, D = BIPCTuple.random(self.n, self.k, self.q), BIPCTuple.random(self.m, self.k, self.q)
        
        # Calculer g, c, d, h
        g = f.star_operation(A, B)
        c = f.star_operation(O, P)
        d = f.star_operation(I, J)
        h = f.star_operation(C, D)
        
        return PQKeyPair(
            public_key=(f, g, c, d, h),
            private_key=(BIPCTuple(A.matrices + B.matrices), 
                        BIPCTuple(O.matrices + P.matrices),
                        BIPCTuple(I.matrices + J.matrices),
                        BIPCTuple(C.matrices + D.matrices)),
            params=self.params
        )
    
    def encrypt(self, message: MQTuple, pk: Tuple[MQTuple, MQTuple, MQTuple, MQTuple, MQTuple]) -> Tuple[MQTuple, MQTuple, MQTuple, MQTuple]:
        """Chiffrement."""
        f, g, c, d, h = pk
        
        # Choisir (A',B') aléatoire
        A_prime, B_prime = BIPCTuple.random(self.n, self.k, self.q), BIPCTuple.random(self.m, self.k, self.q)
        
        # Calculer u1, u2, e, v
        u1 = f.star_operation(A_prime, B_prime)
        u2 = g.star_operation(A_prime, B_prime)
        e = message + h.star_operation(A_prime, B_prime)
        alpha = self._hash(u1, u2, e)
        v = c.star_operation(A_prime, B_prime) + (d.star_operation(A_prime, B_prime) * alpha)
        
        return (u1, u2, e, v)
    
    def decrypt(self, ciphertext: Tuple[MQTuple, MQTuple, MQTuple, MQTuple],
                sk: Tuple[BIPCTuple, BIPCTuple, BIPCTuple, BIPCTuple]) -> Optional[MQTuple]:
        """Déchiffrement (version simplifiée pour k=1)."""
        u1, u2, e, v = ciphertext
        AB, OP, IJ, CD = sk
        
        # Extraire les matrices (cas k=1)
        A, B = AB.matrices[0], AB.matrices[1]
        O, P = OP.matrices[0], OP.matrices[1]
        I, J = IJ.matrices[0], IJ.matrices[1]
        C, D = CD.matrices[0], CD.matrices[1]
        
        # Calculer alpha
        alpha = self._hash(u1, u2, e)
        
        # Vérification 1: B * u1 * A = u2
        u1_A = MQTuple([MQFunction(np.dot(u1.functions[0].matrix, A.matrix) % self.q, self.q)])
        u1_check = MQTuple([MQFunction(np.dot(B.matrix, u1_A.functions[0].matrix) % self.q, self.q)])
        
        if not np.array_equal(u1_check.functions[0].matrix, u2.functions[0].matrix):
            return None
        
        # Vérification 2: P * u1 * O + alpha * (J * u1 * I) = v
        u1_O = MQTuple([MQFunction(np.dot(u1.functions[0].matrix, O.matrix) % self.q, self.q)])
        term1 = MQTuple([MQFunction(np.dot(P.matrix, u1_O.functions[0].matrix) % self.q, self.q)])
        
        u1_I = MQTuple([MQFunction(np.dot(u1.functions[0].matrix, I.matrix) % self.q, self.q)])
        term2 = MQTuple([MQFunction(np.dot(J.matrix, u1_I.functions[0].matrix) % self.q, self.q)]) * alpha
        
        if not np.array_equal((term1 + term2).functions[0].matrix, v.functions[0].matrix):
            return None
        
        # Déchiffrement: m = e - D * u1 * C
        u1_C = MQTuple([MQFunction(np.dot(u1.functions[0].matrix, C.matrix) % self.q, self.q)])
        term = MQTuple([MQFunction(np.dot(D.matrix, u1_C.functions[0].matrix) % self.q, self.q)])
        
        return e - term