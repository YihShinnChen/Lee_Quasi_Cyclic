import numpy as np

param_sets = {
    (128, 'w'): {
        'n': 18127, 't': 57, 'q': 7,
        'pdf': np.array([
            0.996860432336072,
            0.001567315742390,
            2.464215206724092e-06,
            3.874367123876266e-09,
            3.874367123876266e-09,
            2.464215206724092e-06,
            0.001567315742390
        ])
    },

    (128, 'wr'): {
        'n': 18127, 't': 63, 'q': 7,
        'pdf': np.array([
            0.996530519162978,
            0.001731725873795,
            3.009315263609977e-06,
            5.229452589947925e-09,
            5.229452589947925e-09,
            3.009315263609977e-06,
            0.001731725873795
        ])
    },

    (192, 'w'): {
        'n': 42797, 't': 90, 'q': 7,
        'pdf': np.array([
            0.997899250791858,
            0.001049270158397,
            1.103285591636484e-06,
            1.160081688181912e-09,
            1.160081688181912e-09,
            1.103285591636484e-06,
            0.001049270158397
        ])
    },

    (192, 'wr'): {
        'n': 42797, 't': 101, 'q': 7,
        'pdf': np.array([
            0.997642793152361,
            0.001177212680584,
            1.389104101026578e-06,
            1.639134742017688e-09,
            1.639134742017688e-09,
            1.389104101026578e-06,
            0.001177212680584
        ])
    },

    (256, 'w'): {
        'n': 70079, 't': 122, 'q': 7,
        'pdf': np.array([
            0.998260617670539,
            8.689341442066923e-04,
            7.563621499264723e-07,
            6.583740616657303e-10,
            6.583740616657303e-10,
            7.563621499264723e-07,
            8.689341442066923e-04
        ])
    },

    (256, 'wr'): {
        'n': 70079, 't': 138, 'q': 7,
        'pdf': np.array([
            0.998032725093097,
            9.826689591004123e-04,
            9.675417036945476e-07,
            9.526473180196284e-10,
            9.526473180196284e-10,
            9.675417036945476e-07,
            9.826689591004123e-04
        ])
    },
}



def wtL(a: int, q: int) -> int:
    """
    Compute the Lee weight for element a on Zq.

    Parameters:
        a (int): element in the range [0, q-1].
        q (int): the ring modulus.

    Return:
        int: Lee weight = min(a, q - a)

    Exception:
        ValueError: Thrown when a is not in the range [0, q-1].
    """
    if not (0 <= a < q):
        raise ValueError(f'Element {a} is not in the range [0, {q-1}].')
    return min(a, q - a)

def sample_uniform_random(n: int, q: int) -> np.ndarray:
    """
    Sample a sequence of length n uniformly randomly from {0, 1, ... , q-1}.

    Parameters:
        n (int): vector length.
        q (int): the ring modulus.

    Return:
        np.ndarray: uniformly random vector in Zq^n
    """
    return np.random.choice(range(q), n)


def sample_fixed_wtL(n: int, t: int, q: int, pdf: np.ndarray, max_trials: int = 5000) -> np.ndarray:
    """
    Based on the given probability distribution pdf, sample x in Zq^n of Lee weight exactly t. 
    Using "rejection sampling".
    
    Parameters:
        n (int): vector length.
        t (int): desired Lee weight.
        q (int): the ring modulus.
        pdf (np.ndarray): given probability distribution. 
        max_trials (int): maximum number of trials, default 5000.

    Return:
        np.ndarray: desired vector x in Zq^n.

    Exception:
        RuntimeError: thrown when max_trials is exceeded but no vector satisfying the condition.
    """
    symbols = np.arange(q)
    pdf = pdf / pdf.sum() # Ensure it is a pdf.

    for trial in range(1, max_trials + 1):
        x = np.random.choice(symbols, size=n, replace=True, p=pdf)
        wt = sum(wtL(int(xi), q) for xi in x)
        if wt == t:
            return x

    raise RuntimeError(f"After {max_trials} trials, the vector with wtL={t} could not be sampled.")

def circular_convolution(a: np.ndarray, b: np.ndarray, q: int):
    """
    Compute c = a ⊛ b over Zq.

    Parameters: 
        a (np.ndarray): a vector of length n.
        b (np.ndarray): a vector of length n.
        q (int): the ring modulus.

    Return:
        np.ndarray: the convolution result of length n, c.
    """

    n = a.shape[0]
    c = np.zeros(n, dtype=int)
    # For each indicate k, compute c[k] = sum_{i=0}^{n-1} a[i] * b[(k-i) mod n] (mod q)
    for k in range(n):
        acc = 0
        for i in range(n):
            acc += a[i] * b[(k - i) % n]
        c[k] = acc % q

    return c



def example_sample_fixed_wtL():
    q = 7
    n = 1000
    t = 1750
    pdf = np.ones(q) / q

    try:
        sample = sample_fixed_wtL(n, t, q, pdf)
        print("x = ", sample)
        print("wtL = ", sum(wtL(int(xi), q) for xi in sample))
    except Exception as e:
        print("error: ", e)


# Example
if __name__ == "__main__":

    lambda_ = 256
    params = param_sets[(lambda_,'wr')]
    sample = sample_fixed_wtL(**params)
    print("wtL = ", sum(wtL(int(xi), 7) for xi in sample))


