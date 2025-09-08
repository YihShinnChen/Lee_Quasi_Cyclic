#
import numpy as np
import galois

class ShortenedRS:
    def __init__(self, k_full: int):
        
        self.GF     = galois.GF(7**3, irreducible_poly="x^3 + x + 1")
        self.n_full = self.GF.order - 1
        self.k_full = k_full
        self.RS     = galois.ReedSolomon(self.n_full, k_full, field=self.GF)

    def encode(self, message_short: np.ndarray, s: int) -> np.ndarray:
        
        msg_full = np.concatenate([self.GF.Zeros(s), message_short])
        cw_full  = self.RS.encode(msg_full)
        return cw_full[s:]
    
    def decode(self, received_short: np.ndarray, s: int) -> np.ndarray:
        
        rec_full = np.concatenate([self.GF.Zeros(s), received_short])
        dec_full = self.RS.decode(rec_full)
        return dec_full[s:]


class BasicRM:
    def __init__(self):
        # Define the field F_7
        self.GF = galois.GF(7)
        # All evaluation points (x,y) in F_7^2, flattened to a (49,2) array
        x = np.arange(7)
        y = np.arange(7)
        X, Y = np.meshgrid(x, y)
        self.points = np.column_stack((X.flatten(), Y.flatten()))

        # Pre-generate all message vectors and corresponding code words
        # msgs: array of integers of size (343,3); 
        # codebook: array of F_7 elements of size (343,49)
        self.msgs = np.array([[a0,a1,a2] 
                              for a0 in range(7) 
                              for a1 in range(7) 
                              for a2 in range(7)], dtype=int)
        # Lift msgs to F_7, then encode
        msgs_gf = self.GF(self.msgs)    # shape (343,3)
        x_pts = self.points[:,0]        # (49,)
        y_pts = self.points[:,1]        # (49,)
        # codebook[i,j] = msgs_gf[i,0] + msgs_gf[i,1]*x_pts[j] + msgs_gf[i,2]*y_pts[j]
        self.codebook = (msgs_gf[:,[0]] 
                         + msgs_gf[:,[1]] * x_pts 
                         + msgs_gf[:,[2]] * y_pts)  # shape (343,49)
        # For fast table lookup, convert msgs to tuple->index mapping
        self._msg2idx = {tuple(m): i for i, m in enumerate(self.msgs)}

        # Code parameters
        self.n = 49     # 49
        self.k = 3      # dimension of RM(1,2)

    def encode(self, message: np.ndarray) -> np.ndarray:
        """
        Encode a message of length 3 over F_7 into an RM(1,2) codeword of length 49.
        message should be a 1D array of 3 integers in [0,6].
        """
        # # Promote to field elements
        # a0, a1, a2 = self.GF(message)
        # x = self.points[:, 0]
        # y = self.points[:, 1]
        # # f(x,y) = a0 + a1*x + a2*y  mod 7
        # cw = a0 + a1 * x + a2 * y
        # return cw
        key = tuple(int(v) for v in message)
        idx = self._msg2idx[key]
        return self.codebook[idx]

    def decode(self, received: np.ndarray) -> np.ndarray:
        """
        Nearest-neighbor decoding: searches over all 7^3=343 messages.
        Returns the decoded message (length-3 F_7 array).
        """
        rec = self.GF(received)
        # "codebook != rec" will be broadcast as a Boolean matrix of (343,49).
        # Then summing by row gives the distance to each candidate code word.
        distances = np.count_nonzero(self.codebook != rec, axis=1)
        idx = np.argmin(distances)
        # Returns the corresponding message vector
        return self.GF(self.msgs[idx])


class DuplicatedRM:
    def __init__(self, m: int):
        # Based on BasicRM()
        self.base = BasicRM()
        self.m = m                # Number of repetitions
        self.n = self.base.n * m  # Code length after duplication
        self.k = self.base.k      # Same dimension

    def encode(self, message: np.ndarray) -> np.ndarray:
        """
        First encoding using RM(1,2), then repeated m times for each symbol.
        """
        cw = self.base.encode(message)
        return np.repeat(cw, self.m) # Repeat each symbol m times

    def decode(self, received: np.ndarray) -> np.ndarray:
        """
        First do a majority vote by block to restore the vector of length n*m to 
        length n, then use RM(1,2) decoding.
        """
        # Convert input from (n*m,) to (n,m)
        blocks = received.reshape(self.base.n, self.m)
        # Using majority vote
        voted = []
        for block in blocks:
            # Convert elements in F_7 into int
            arr = block.astype(np.int8)
            # Then we can use np.unique
            vals, counts = np.unique(arr, return_counts=True)
            majority = vals[np.argmax(counts)]
            voted.append(majority)
        voted = self.base.GF(voted)
        # Finally, decoding RM(1,2)
        return self.base.decode(voted)


class ConcentratedCode:
    def __init__(self, SRS_: ShortenedRS, DRM_: DuplicatedRM):
        """
        SRS_: ShortenedRS instance (external code)
        DRM_: DuplicatedRM instance (internal code)
        """
        self.SRS = SRS_
        self.DRM = DRM_

    def encode(self, message_short: np.ndarray, s: int) -> np.ndarray:
        """
        Concatenated encoding.

        Parameters:
            message_short (np.ndarray): array with length = k_full - s (over GF(7^3)).
            s (int): shortened length (for ShortenedRS).

        Return: 
            np.ndarray: the codeword of length = m * n_i * n_e.
        """
        # 1. Encode external code over GF(7^3) using SRS.
        cw_e = self.SRS.encode(message_short, s)  # Size = (n_e, ), dtype=GF(7^3)
        
        # 2. For each element in GF(7^3), encode it using DRM.
        inner_codewords = []
        for sym in cw_e:
            # Convert one element in GF(7^3) into 3 elements in GF(7).
            coeffs = np.array(sym.vector(), dtype=int)  # Size = (3,)
            cw_i = self.DRM.encode(coeffs)          # Size = (n_e,)
            inner_codewords.append(cw_i) 
        
        # 3. Concatenate all internal code words.
        codeword = np.concatenate(inner_codewords)
        return np.array(codeword, dtype=np.int8) # In the type of int

    def decode(self, received: np.ndarray, s: int) -> np.ndarray:
        """
        Decode concatenated code.

        Parameters:
            received (np.ndarray): the array of length = m * n_i * n_e.
            s (int): shortened length (for ShortenedRS).

        Return: 
            np.ndarray: the message over GF(7^3) of length = k_full - s.
        """
        # 1. Slice (n_e *n_i,) into (n_e, n_i)
        n_e = len(received) // self.DRM.n
        blocks = received.reshape(n_e, self.DRM.n) # (n_e, n_i)
        
        # 2. Each block is decoded using DRM
        decoded_vectors = []
        for block in blocks:
            vec = self.DRM.decode(block) # Size = (3,), dtype=GF(7)
            decoded_vectors.append(vec)

        # 3. Reconstruct each GF(7) vector into a GF(7^3) element
        cw_outer = self.SRS.GF.Vector(decoded_vectors)  # Size = (n_outer,)

        # 4. Decode using SRS
        return self.SRS.decode(cw_outer, s)


if __name__ == "__main__":
    
    SRS = ShortenedRS(k_full=10)
    DRM = DuplicatedRM(m=3)
    CC = ConcentratedCode(SRS, DRM)

    msg = np.array([1,2,3,4,5], dtype=int)  
    cw = CC.encode(msg, s=5)
    
    # Assume no error

    rec = cw.copy()
    msg_2 = CC.decode(rec, s=5)
    print("Decoded messages: ", msg_2)


