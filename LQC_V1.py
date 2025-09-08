import Code_All as code
import Lee_Metric as LM
import numpy as np
import time # for test

params_for_code = {
    # n, k1_full, s, m, l
    128: (18127, 250, 219, 3, 46),
    192: (42797, 82, 51, 3, 20),
    256: (70079, 87, 56, 5, 9),
}

params_for_encrypt = {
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

class LQC:
    def __init__(self, lambda_: int):
        # Setup(1^lambda)
        if lambda_ in params_for_code:
            self.lambda_ = lambda_
            self.n, self.k1_full, self.s, self.m, self.l = params_for_code[lambda_]
        else:
            raise ValueError(f"Unsupported lambda_: {lambda_}")
        
        # Parameters for coding 
        #n1, k1 = 342-self.s, self.k1_full-self.s
        #print("n1 = ", n1, ", k1 = ", k1)
        SRS = code.ShortenedRS(k_full=self.k1_full)
        DRM = code.DuplicatedRM(m = self.m)
        self.CC = code.ConcentratedCode(SRS, DRM)
        
    def KeyGen(self) -> np.ndarray:
        h = LM.sample_uniform_random(self.n, 7)
        params = params_for_encrypt[(self.lambda_,'w')]
        x = LM.sample_fixed_wtL(**params)
        y = LM.sample_fixed_wtL(**params)

        s = ( x + LM.circular_convolution(h,y,7) ) % 7 # s = x + h ⊛ y
        #print("The public key is ", (h,s))

        return (x,y), (h,s)
        

    def Encrypt(self, pk: np.ndarray, msg: np.ndarray) -> np.ndarray:
        h, s = pk
        params = params_for_encrypt[(self.lambda_,'wr')]
        e = LM.sample_fixed_wtL(**params)
        r1 = LM.sample_fixed_wtL(**params)
        r2 = LM.sample_fixed_wtL(**params)

        u = ( r1 + LM.circular_convolution(h,r2,7) ) % 7 # u = r1 + h ⊛ r2
        v = ( e + LM.circular_convolution(s,r2,7) ) % 7 # e + s ⊛ r2
        v = v[:-self.l] # Truncate
        cw = self.CC.encode(msg, s=self.s) # mG, not codeword for Decrypt().
        v = (v + cw) % 7
        
        return u,v

    def Decrypt(self, sk: np.ndarray, c: np.ndarray) -> np.ndarray :    
        
        u, v = c
        y = sk[1] 
        uy = LM.circular_convolution(u,y,7) # u ⊛ y
        uy = uy[:-self.l] # Truncate
        cw = (v - uy) % 7
        return self.CC.decode(cw, s=self.s)


def LQC_instance():

    lambda_ = 128
    msg = LM.sample_uniform_random(31,7**3)

    t0 = time.perf_counter() 
    LQC_128 = LQC(lambda_=lambda_) 
    t1 = time.perf_counter() 
    print(f"Setup took {t1 - t0:.3f} seconds")

    sk, pk = LQC_128.KeyGen() 
    t2 = time.perf_counter()
    print(f"KeyGen took {t2 - t1:.1f} seconds")

    c = LQC_128.Encrypt(pk, msg)
    t3 = time.perf_counter()
    print(f"Encrypt took {t3 - t2:.1f} seconds")

    msg2 = LQC_128.Decrypt(sk,c)
    t4 = time.perf_counter()
    print(f"Decrypt took {t4 - t3:.1f} seconds")

    print("Same ?", np.array_equal(msg, msg2))


if __name__ == "__main__":
    LQC_instance()
