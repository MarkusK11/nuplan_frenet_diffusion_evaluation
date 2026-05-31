import numpy as np

class QuinticPolynomial:
    """
    Represents a quintic polynomial of the form:
    p(t) = a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
    """

    def __init__(self, x0, v0, a0, x1, v1, a1, T):
        """
        Initializes the quintic polynomial with the given boundary conditions.
        :param x0: Initial position s
        :param v0: Initial velocity s
        :param a0: Initial acceleration s
        :param x1: Final position d
        :param v1: Final velocity d
        :param a1: Final acceleration d
        :param T: Time horizon
        """
        # first 3 coefficients are determined by initial conditions:
        # p(0) = x0  → a0 = x0
        # p'(0) = v0 → a1 = v0
        # p''(0) = a0 → a2 = a0/2

        self.a0 = x0
        self.a1 = v0
        self.a2 = a0 / 2.0

        # last 3 coefficients are determined by final conditions:
        #p(T)   = x1  →  a3·T³  + a4·T⁴  + a5·T⁵  = x1 - a0 - a1·T - a2·T²
        #p'(T)  = v1  →  3a3·T² + 4a4·T³ + 5a5·T⁴ = v1 - a1 - 2·a2·T
        #p''(T) = a1  →  6a3·T  + 12a4·T²+ 20a5·T³ = a1 - 2·a2
        
        T2, T3, T4, T5 = T**2, T**3, T**4, T**5

        A = np.array([[T3, T4, T5],
                      [3*T2, 4*T3, 5*T4],
                      [6*T, 12*T2, 20*T3]])

        B = np.array([x1 - (self.a0 + self.a1*T + self.a2*T2),
                      v1 - (self.a1 + 2*self.a2*T),
                      a1 - (2*self.a2)])

        X = np.linalg.solve(A, B)

        self.a3 = X[0]
        self.a4 = X[1]
        self.a5 = X[2]

    def calc_position(self, t):
        return (self.a0 + self.a1*t + self.a2*t**2 +
            self.a3*t**3 + self.a4*t**4 + self.a5*t**5)

    def calc_velocity(self, t):
        return (self.a1 + 2*self.a2*t + 3*self.a3*t**2 +
                4*self.a4*t**3 + 5*self.a5*t**4)

    def calc_acceleration(self, t):
        return (2*self.a2 + 6*self.a3*t +
                12*self.a4*t**2 + 20*self.a5*t**3)

    def calc_jerk(self, t):
        return (6*self.a3 + 24*self.a4*t + 60*self.a5*t**2)

class QuarticPolynomial:
    """
    Quartic polynomial for LONGITUDINAL movement (s).
    Used for: velocity keeping, following
    """
    def __init__(self, x0, v0, a0, v1, a1, T):
        """
        :param x0, v0, a0: start position, velocity, acceleration
        :param v1, a1:     end velocity, acceleration (Endposition frei!)
        :param T: time horizon
        """
        self.a0 = x0
        self.a1 = v0
        self.a2 = a0 / 2.0

        T2, T3, T4 = T**2, T**3, T**4

        A = np.array([[3*T2, 4*T3],
                      [6*T, 12*T2]])

        B = np.array([v1 - (self.a1 + 2*self.a2*T),
                      a1 - (2*self.a2)])

        X = np.linalg.solve(A, B)

        self.a3 = X[0]
        self.a4 = X[1]
    def calc_position(self, T):
        return (self.a0 + self.a1*T + self.a2*T**2 +
            self.a3*T**3 + self.a4*T**4)

    def calc_velocity(self, T):
        return (self.a1 + 2*self.a2*T + 3*self.a3*T**2 +
                4*self.a4*T**3)

    def calc_acceleration(self, T):
        return (2*self.a2 + 6*self.a3*T + 12*self.a4*T**2)

    def calc_jerk(self, T):
        return (6*self.a3 + 24*self.a4*T)